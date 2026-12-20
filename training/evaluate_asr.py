"""Compare the original Whisper, the fine-tuned Whisper and the app's Zipformer on held-out audio.

Whisper runs exactly as in voiceforge/speech.py. The Zipformer authors list FPT and FLEURS data in
their training set, so its scores here may be optimistic.
"""

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

from evaluate_tts import corpus_rates, paired_bootstrap, score

COUNTS = ("word_errors", "words", "char_errors", "chars")


def by_sentence(rows: list[dict]) -> list[dict]:
    """Add up readings of one sentence: they are not independent, so they are resampled together."""
    groups = defaultdict(lambda: dict.fromkeys(COUNTS, 0))
    for row in rows:
        for key in COUNTS:
            groups[row["text"]][key] += row[key]
    return [groups[text] for text in sorted(groups)]


def load_whisper(model: str):
    from ctranslate2 import get_cuda_device_count
    from faster_whisper import WhisperModel

    cuda = get_cuda_device_count() > 0
    engine = WhisperModel(
        model, device="cuda" if cuda else "cpu", compute_type="float16" if cuda else "int8"
    )

    def run(path: str) -> str:
        segments, _ = engine.transcribe(path, language="vi", beam_size=5, vad_filter=True)
        return " ".join(s.text.strip() for s in segments)

    return run


def load_zipformer(repo: str, revision: str):
    import sherpa_onnx
    import soundfile as sf
    from huggingface_hub import snapshot_download

    folder = Path(
        snapshot_download(repo, revision=revision, allow_patterns=["*.int8.onnx", "config.json"])
    )
    engine = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(next(folder.glob("encoder*.int8.onnx"))),
        decoder=str(next(folder.glob("decoder*.int8.onnx"))),
        joiner=str(next(folder.glob("joiner*.int8.onnx"))),
        tokens=str(folder / "config.json"),
        num_threads=4,
        decoding_method="modified_beam_search",
    )

    def run(path: str) -> str:
        samples, rate = sf.read(path, dtype="float32")
        stream = engine.create_stream()
        stream.accept_waveform(rate, samples)
        engine.decode_stream(stream)
        return stream.result.text.strip().lower()

    return run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--finetuned", required=True, help="CTranslate2 folder")
    parser.add_argument("--baseline", default="small")
    parser.add_argument("--zipformer", default="hynt/Zipformer-30M-RNNT-6000h")
    parser.add_argument("--zipformer-revision", default="ad6f873b5f5b")
    parser.add_argument("--limit", type=int, help="clips per test set, for a quick check of this script")
    parser.add_argument("--output", type=Path, default=Path("evaluation_asr"))
    args = parser.parse_args()

    tests = {}
    for name in ("fosd_test", "fleurs_test"):
        with (args.data / f"{name}.csv").open(encoding="utf-8") as stream:
            tests[name] = list(csv.DictReader(stream))[: args.limit]
    loaders = {
        "whisper_small": lambda: load_whisper(args.baseline),
        "finetuned": lambda: load_whisper(args.finetuned),
        "zipformer_30m": lambda: load_zipformer(args.zipformer, args.zipformer_revision),
    }
    report, items = {"systems": {}, "wer_change_95ci": {}}, {}
    for system, load in loaders.items():
        run = load()
        items[system], report["systems"][system] = {}, {}
        for name, rows in tests.items():
            started = time.perf_counter()
            scored = [{**row, **score(row["text"], run(row["audio"]))} for row in rows]
            elapsed = time.perf_counter() - started
            result = {"n": len(scored), **corpus_rates(scored)}
            result["rtf"] = round(elapsed / sum(float(r["seconds"]) for r in rows), 4)
            voices = sorted({r["voice"] for r in scored} - {""})
            if voices:
                result["wer_by_voice"] = {
                    v: corpus_rates([r for r in scored if r["voice"] == v])["wer"] for v in voices
                }
            items[system][name], report["systems"][system][name] = scored, result
        print(system, json.dumps(report["systems"][system]), flush=True)
    for other in ("whisper_small", "zipformer_30m"):
        report["wer_change_95ci"][f"finetuned_minus_{other}"] = {
            name: paired_bootstrap(by_sentence(items[other][name]), by_sentence(items["finetuned"][name]))
            for name in tests
        }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (args.output / "transcripts.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["set", "audio", "reference", *loaders])
        for name, rows in tests.items():
            for i, row in enumerate(rows):
                texts = [items[s][name][i]["asr_text"] for s in loaders]
                writer.writerow([name, Path(row["audio"]).name, row["text"], *texts])
    print(json.dumps(report["wer_change_95ci"], indent=2))


if __name__ == "__main__":
    main()
