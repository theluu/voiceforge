import re
import threading
import time
import uuid
import wave
from pathlib import Path

from voiceforge.config import settings
from voiceforge.vi_text import VERSION as TEXT_VERSION
from voiceforge.vi_text import split_phrases, to_spoken

_asr = None
_tts = None
_asr_loading = threading.Lock()  # a request and a background job must not load it twice


METRIC_NORMALIZATION = f"v3: both sides converted to spoken form ({TEXT_VERSION}), punctuation removed; ASR input padded"
VIENEU_REVISION = "58743fbdfbc6675cfdbe7b6f6d75489660cb16d9"
PIPER_REVISION = "3d92898cf942406c23330da466a831d3d923c2a2"
ZIPFORMER_REVISION = "ad6f873b5f5b"
MAX_CHUNK_SEC = 25
TAIL_PAD_SEC = 0.3  # without silence at the end the transducer often drops the last word


def normalize_vi(text: str) -> str:
    """Comparable form for WER/CER: "12" equals "mười hai", "Facebook" equals "phây búc"."""
    return " ".join(re.sub(r"[^0-9a-zà-ỹđ\s]", " ", to_spoken(text)).split())


def edit_distance(reference: list[str], hypothesis: list[str]) -> int:
    previous = list(range(len(hypothesis) + 1))
    for i, left in enumerate(reference, 1):
        current = [i]
        for j, right in enumerate(hypothesis, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (left != right)))
        previous = current
    return previous[-1]


def error_rates(reference: str, hypothesis: str) -> dict[str, float]:
    ref = normalize_vi(reference)
    hyp = normalize_vi(hypothesis)
    ref_words, hyp_words = ref.split(), hyp.split()
    wer = edit_distance(ref_words, hyp_words) / max(1, len(ref_words))
    cer = edit_distance(list(ref), list(hyp)) / max(1, len(ref))
    return {"wer": round(wer, 4), "cer": round(cer, 4)}


def uses_zipformer() -> bool:
    return "zipformer" in settings.asr_model.lower()


def asr_name() -> str:
    return settings.asr_model if uses_zipformer() else f"faster-whisper/{settings.asr_model}"


def _load_asr():
    if not uses_zipformer():
        from faster_whisper import WhisperModel

        return WhisperModel(
            settings.asr_model,
            device="cpu",
            compute_type="int8",
            cpu_threads=settings.cpu_threads,
            download_root=str(settings.model_cache / "whisper"),
        )
    import sherpa_onnx
    from huggingface_hub import snapshot_download

    folder = Path(
        snapshot_download(
            settings.asr_model,
            revision=ZIPFORMER_REVISION,
            cache_dir=settings.model_cache,
            allow_patterns=["*.int8.onnx", "config.json"],
        )
    )
    return sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(next(folder.glob("encoder*.int8.onnx"))),
        decoder=str(next(folder.glob("decoder*.int8.onnx"))),
        joiner=str(next(folder.glob("joiner*.int8.onnx"))),
        tokens=str(folder / "config.json"),  # this repository stores the token table under this name
        num_threads=settings.cpu_threads,
        decoding_method="modified_beam_search",
    )


def _run_zipformer(path: Path) -> str:
    import numpy as np
    from faster_whisper.audio import decode_audio
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    samples = decode_audio(str(path), sampling_rate=16_000)
    chunks = [samples]
    if len(samples) > MAX_CHUNK_SEC * 16_000:  # memory grows with length, so cut at silences
        options = VadOptions(max_speech_duration_s=MAX_CHUNK_SEC)
        chunks = [samples[t["start"] : t["end"]] for t in get_speech_timestamps(samples, options)]
    texts = []
    for chunk in chunks:
        stream = _asr.create_stream()
        stream.accept_waveform(16_000, np.pad(chunk, (0, int(TAIL_PAD_SEC * 16_000))))
        _asr.decode_stream(stream)
        texts.append(stream.result.text.strip().lower())
    return " ".join(t for t in texts if t)


def transcribe(path: Path, reference_text: str | None = None) -> dict:
    global _asr
    load_started = time.perf_counter()
    with _asr_loading:
        if _asr is None:
            _asr = _load_asr()
    load_sec = time.perf_counter() - load_started
    started = time.perf_counter()
    if uses_zipformer():
        text = _run_zipformer(path)
    else:
        segments, _ = _asr.transcribe(str(path), language="vi", beam_size=5, vad_filter=True)
        text = " ".join(segment.text.strip() for segment in segments).strip()
    result = {
        "text": text,
        "inference_sec": round(time.perf_counter() - started, 4),
        "model_load_sec": round(load_sec, 4),
        "model": asr_name(),
    }
    if reference_text:
        result.update(error_rates(reference_text, text))
    return result


def uses_piper() -> bool:
    return "piper" in settings.tts_model.lower()


def uses_vieneu() -> bool:
    return "vieneu" in settings.tts_model.lower()


def tts_license() -> str:
    if uses_vieneu():
        return "Apache 2.0"
    return "CC BY 4.0 (VAIS-1000 voice data)" if uses_piper() else "CC BY-NC 4.0"


def _load_tts():
    """Return a function (text, seed) -> (float samples, sample rate)."""
    import numpy as np

    if uses_vieneu():
        from huggingface_hub import snapshot_download
        from vieneu import Vieneu

        folder = snapshot_download(
            settings.tts_model,
            revision=VIENEU_REVISION,
            cache_dir=settings.model_cache,
            # only voice cloning needs these graphs
            ignore_patterns=["codec_encoder*", "reference_encoder*", "speaker_encoder*", "denoiser*"],
        )
        engine = Vieneu(mode="v3nano", onnx_dir=folder, threads=settings.cpu_threads)
        voices = [name for _, name in engine.list_preset_voices()]
        if settings.tts_voice not in voices:
            raise ValueError(f"Unknown voice {settings.tts_voice!r}; available: {', '.join(voices)}")

        def run_vieneu(text: str, seed: int | None):
            audio = engine.infer(text, voice=settings.tts_voice, seed=seed)
            return np.asarray(audio, dtype="float32").reshape(-1), engine.sample_rate

        return run_vieneu

    if uses_piper():
        import sherpa_onnx
        from huggingface_hub import snapshot_download

        folder = Path(
            snapshot_download(settings.tts_model, revision=PIPER_REVISION, cache_dir=settings.model_cache)
        )
        vits = sherpa_onnx.OfflineTtsVitsModelConfig(
            model=str(next(folder.glob("*.onnx"))),
            tokens=str(folder / "tokens.txt"),
            data_dir=str(folder / "espeak-ng-data"),
        )
        engine = sherpa_onnx.OfflineTts(
            sherpa_onnx.OfflineTtsConfig(
                model=sherpa_onnx.OfflineTtsModelConfig(vits=vits, num_threads=settings.cpu_threads)
            )
        )

        def run_piper(spoken: str, seed: int | None):
            audio = engine.generate(spoken, sid=0, speed=1.0)  # reads punctuation; has no seed option
            return np.asarray(audio.samples, dtype="float32"), audio.sample_rate

        return run_piper

    import torch
    from transformers import AutoTokenizer, VitsModel

    torch.set_num_threads(settings.cpu_threads)
    tokenizer = AutoTokenizer.from_pretrained(settings.tts_model, cache_dir=settings.model_cache)
    model = VitsModel.from_pretrained(settings.tts_model, cache_dir=settings.model_cache).eval()
    rate = int(model.config.sampling_rate)

    def run_mms(spoken: str, seed: int | None):
        if seed is not None:
            torch.manual_seed(seed)
        pieces = []
        with torch.no_grad():
            for phrase, pause in split_phrases(spoken):
                inputs = tokenizer(phrase, return_tensors="pt")
                pieces += [model(**inputs).waveform[0].float().numpy(), np.zeros(int(pause * rate), "float32")]
        return np.concatenate(pieces), rate

    return run_mms


def synthesize(text: str, seed: int | None = None) -> dict:
    global _tts
    spoken = to_spoken(text)
    if not split_phrases(spoken):
        raise ValueError("Văn bản không có nội dung đọc được")
    if uses_vieneu():
        spoken = text.strip()  # it has its own reading rules and handles English words
    import numpy as np

    load_started = time.perf_counter()
    if _tts is None:
        _tts = _load_tts()
    load_sec = time.perf_counter() - load_started
    started = time.perf_counter()
    waveform, sample_rate = _tts(spoken, seed)
    if not len(waveform):
        raise RuntimeError(f"{settings.tts_model} returned no audio")
    peak = max(1.0, float(np.abs(waveform).max()))
    pcm = (waveform / peak * 32767).astype("<i2").tobytes()
    identifier = str(uuid.uuid4())
    output = settings.data_root / "generated" / f"{identifier}.wav"
    with wave.open(str(output), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm)
    inference_sec = time.perf_counter() - started
    duration = len(pcm) / 2 / sample_rate
    return {
        "id": identifier,
        "audio_path": str(output),
        "audio_url": f"/v1/tts/audio/{identifier}",
        "text": text,
        "spoken_text": spoken,
        "sample_rate_hz": sample_rate,
        "duration_sec": round(duration, 4),
        "inference_sec": round(inference_sec, 4),
        "model_load_sec": round(load_sec, 4),
        "rtf": round(inference_sec / max(duration, 0.001), 4),
        "model": settings.tts_model,
        "license": tts_license(),
    }
