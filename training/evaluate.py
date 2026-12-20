"""Compare human audio, the pretrained baseline and the fine-tuned model on the same sentences.

Run on the training machine (see the Kaggle notebook). Human recordings show how many errors come
from the ASR itself, so TTS scores must be read relative to that row.
"""

import argparse
import csv
import json
import random
import shutil
import time
from pathlib import Path

from text_metrics import edit_distance, normalize_vi
from vi_text import to_spoken


def corpus_rates(rows: list[dict]) -> dict:
    """Corpus-level WER/CER: total errors over total reference length."""
    return {
        "wer": round(sum(r["word_errors"] for r in rows) / sum(r["words"] for r in rows), 4),
        "cer": round(sum(r["char_errors"] for r in rows) / sum(r["chars"] for r in rows), 4),
    }


def score(reference: str, hypothesis: str) -> dict:
    ref, hyp = normalize_vi(reference), normalize_vi(hypothesis)
    return {
        "asr_text": hypothesis,
        "word_errors": edit_distance(ref.split(), hyp.split()),
        "words": len(ref.split()),
        "char_errors": edit_distance(list(ref), list(hyp)),
        "chars": len(ref),
    }


def paired_bootstrap(base: list[dict], tuned: list[dict], rounds: int = 2000, seed: int = 0) -> dict:
    """95% interval for WER(tuned) - WER(base), resampling sentences."""
    rng, deltas, size = random.Random(seed), [], len(base)
    for _ in range(rounds):
        picks = [rng.randrange(size) for _ in range(size)]
        deltas.append(
            corpus_rates([tuned[i] for i in picks])["wer"] - corpus_rates([base[i] for i in picks])["wer"]
        )
    deltas.sort()
    low, high = deltas[int(rounds * 0.025)], deltas[int(rounds * 0.975) - 1]
    return {"low": round(low, 4), "high": round(high, 4), "significant": high < 0 or low > 0}


def synthesize_all(model_path: str, sentences: list[dict], folder: Path, seed: int = 0) -> list[dict]:
    import numpy as np
    import onnxruntime
    import soundfile as sf
    from piper_tts import PiperVoice

    onnxruntime.set_seed(seed)  # VITS sampling is stochastic; must be set before the model is loaded
    voice = PiperVoice.load(model_path)
    folder.mkdir(parents=True, exist_ok=True)
    list(voice.synthesize("khởi động"))  # warm-up, not timed
    rows = []
    for index, sentence in enumerate(sentences):
        started = time.perf_counter()
        chunks = list(voice.synthesize(to_spoken(sentence["text"])))
        audio = np.concatenate([c.audio_float_array for c in chunks])
        elapsed = time.perf_counter() - started
        rate = chunks[0].sample_rate
        path = folder / f"{index:03d}.wav"
        sf.write(path, audio / max(1.0, abs(audio).max()), rate, subtype="PCM_16")
        rows.append({**sentence, "audio": str(path), "rtf": elapsed / (len(audio) / rate)})
    return rows


def speaker_similarity(model_path: str, reference: list[str], systems: dict[str, list[dict]]) -> dict:
    """Mean cosine similarity to the target voice. Human test clips show the achievable ceiling."""
    import numpy as np
    import sherpa_onnx
    import soundfile as sf

    extractor = sherpa_onnx.SpeakerEmbeddingExtractor(
        sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=model_path, num_threads=2)
    )

    def embed(path: str):
        samples, rate = sf.read(path, dtype="float32")
        stream = extractor.create_stream()
        stream.accept_waveform(rate, samples)
        stream.input_finished()
        vector = np.array(extractor.compute(stream))
        return vector / np.linalg.norm(vector)

    target = np.mean([embed(p) for p in reference], axis=0)
    target /= np.linalg.norm(target)
    return {
        name: round(float(np.mean([embed(r["audio"]) @ target for r in rows])), 4)
        for name, rows in systems.items()
    }


def write_ab_test(base: list[dict], tuned: list[dict], folder: Path, seed: int = 0) -> None:
    """Blind listening pairs. key.json holds the answers: do not open it before listening."""
    rng, key = random.Random(seed), {}
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "answers.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["pair", "text", "preferred (A/B/tie)", "mos_A (1-5)", "mos_B (1-5)"])
        for index in rng.sample(range(len(base)), min(20, len(base))):
            pair = {"baseline": base[index]["audio"], "finetuned": tuned[index]["audio"]}
            order = rng.sample(list(pair), 2)
            for letter, system in zip("AB", order, strict=True):
                shutil.copyfile(pair[system], folder / f"{index:03d}_{letter}.wav")
            key[f"{index:03d}"] = dict(zip("AB", order, strict=True))
            writer.writerow([f"{index:03d}", base[index]["text"], "", "", ""])
    (folder / "key.json").write_text(json.dumps(key, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--finetuned", required=True, help="Piper .onnx with its .onnx.json next to it")
    parser.add_argument("--baseline", required=True, help="Piper .onnx with its .onnx.json next to it")
    parser.add_argument("--speaker-model", required=True, help="speaker embedding model (.onnx)")
    parser.add_argument("--limit", type=int, help="sentences per set, for a quick check of this script")
    parser.add_argument("--asr", default="large-v3")
    parser.add_argument("--output", type=Path, default=Path("evaluation"))
    args = parser.parse_args()

    from ctranslate2 import get_cuda_device_count
    from faster_whisper import WhisperModel

    with (args.dataset / "test" / "metadata.csv").open(encoding="utf-8") as stream:
        test = [
            {"set": "fosd_test", "text": r["text"], "audio": str(args.dataset / "test" / r["file_name"])}
            for r in csv.DictReader(stream)
        ]
    extra = [{"set": "benchmark", **s} for s in json.loads(args.benchmark.read_text(encoding="utf-8"))]
    test, extra = test[: args.limit], extra[: args.limit]
    prompts = [{k: v for k, v in s.items() if k != "audio"} for s in test + extra]
    systems = {
        "human": test,
        "baseline": synthesize_all(args.baseline, prompts, args.output / "baseline"),
        "finetuned": synthesize_all(args.finetuned, prompts, args.output / "finetuned"),
    }
    cuda = get_cuda_device_count() > 0
    asr = WhisperModel(
        args.asr, device="cuda" if cuda else "cpu", compute_type="float16" if cuda else "int8"
    )
    report = {"asr": args.asr, "device": "cuda" if cuda else "cpu", "systems": {}}
    for name, rows in systems.items():
        for row in rows:
            segments, _ = asr.transcribe(row["audio"], language="vi", beam_size=5, vad_filter=True)
            row.update(score(row["text"], " ".join(s.text.strip() for s in segments)))
        result = {
            group: {"n": len(subset), **corpus_rates(subset)}
            for group in ("fosd_test", "benchmark")
            if (subset := [r for r in rows if r["set"] == group])
        }
        if "rtf" in rows[0]:
            result["rtf_median"] = round(sorted(r["rtf"] for r in rows)[len(rows) // 2], 4)
        report["systems"][name] = result
    report["wer_change_95ci"] = paired_bootstrap(systems["baseline"], systems["finetuned"])
    reference = [str(p) for p in sorted((args.dataset / "train").glob("*.wav"))[:100]]
    similarity = speaker_similarity(args.speaker_model, reference, systems)
    for name, value in similarity.items():
        report["systems"][name]["similarity_to_target_voice"] = value
    report["items"] = systems
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_ab_test(systems["baseline"], systems["finetuned"], args.output / "ab_test")
    print(json.dumps({k: v for k, v in report.items() if k != "items"}, indent=2))


if __name__ == "__main__":
    main()
