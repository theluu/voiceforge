"""Evaluation metrics: dataset quality, ASR agreement and TTS benchmarks.

Every number here is computed from stored data or from a real model run.
Nothing is estimated or mocked.
"""

import json
import statistics
import time
import uuid
from collections import Counter
from pathlib import Path

from voiceforge.config import settings
from voiceforge.db import Utterance
from voiceforge.pipeline import stable_split
from voiceforge.speech import METRIC_NORMALIZATION, asr_name, normalize_vi, synthesize, transcribe

HIGH_WER = 0.3
DURATION_BUCKETS = [(0, 2, "<2s"), (2, 5, "2-5s"), (5, 10, "5-10s"), (10, 15, "10-15s"), (15, 30, "15-30s"), (30, 1e9, ">30s")]

BENCHMARK_SET = json.loads((Path(__file__).parent / "benchmark_vi.json").read_text(encoding="utf-8"))


def _stats(values: list[float]) -> dict | None:
    if not values:
        return None
    ordered = sorted(values)
    return {
        "mean": round(statistics.fmean(ordered), 4),
        "median": round(statistics.median(ordered), 4),
        "min": round(ordered[0], 4),
        "max": round(ordered[-1], 4),
        "p95": round(ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))], 4),
    }


def _rate(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def dataset_metrics(rows: list[Utterance]) -> dict:
    processed = [r for r in rows if r.duration_sec is not None]
    reviewed = [r for r in rows if r.status in ("passed", "rejected")]
    passed = [r for r in rows if r.status == "passed"]
    clean = [r for r in processed if not (r.qc or {}).get("warnings")]
    warnings = Counter(w for r in processed for w in (r.qc or {}).get("warnings", []))
    durations = [r.duration_sec for r in processed]
    histogram = [
        {"label": label, "count": sum(low <= d < high for d in durations)}
        for low, high, label in DURATION_BUCKETS
    ]
    speakers: dict[str, dict] = {}
    for r in passed:
        s = speakers.setdefault(r.speaker_id, {"speaker_id": r.speaker_id, "utterances": 0, "hours": 0.0})
        s["utterances"] += 1
        s["hours"] += (r.duration_sec or 0) / 3600
    for s in speakers.values():
        s["hours"] = round(s["hours"], 4)
    rates = []
    for r in processed:
        text = normalize_vi(r.approved_text or r.reference_text or "")
        if text and r.duration_sec:
            rates.append(len(text.replace(" ", "")) / r.duration_sec)
    with_text = [r for r in rows if (r.approved_text or r.reference_text)]
    asr_rows = [r for r in rows if r.asr_wer is not None]
    split_hours: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    for r in passed:
        split = stable_split(r.session_id, 0.8, 0.1)
        split_counts[split] += 1
        split_hours[split] += (r.duration_sec or 0) / 3600
    return {
        "totals": {
            "utterances": len(rows),
            "processed": len(processed),
            "reviewed": len(reviewed),
            "passed": len(passed),
            "speakers": len({r.speaker_id for r in rows}),
            "sessions": len({r.session_id for r in rows}),
            "passed_hours": round(sum((r.duration_sec or 0) for r in passed) / 3600, 4),
        },
        "rates": {
            "qc_clean_rate": _rate(len(clean), len(processed)),
            "review_progress": _rate(len(reviewed), len(rows)),
            "acceptance_rate": _rate(len(passed), len(reviewed)),
            "transcript_coverage": _rate(len(with_text), len(rows)),
        },
        "qc_warnings": [{"code": k, "count": v} for k, v in warnings.most_common()],
        "duration_sec": _stats(durations),
        "duration_histogram": histogram,
        "speech_rate_chars_per_sec": _stats(rates),
        "speech_rate_outliers": sum(not (6 <= v <= 25) for v in rates),
        "asr_agreement": {
            "evaluated": len(asr_rows),
            "wer": _stats([r.asr_wer for r in asr_rows]),
            "cer": _stats([r.asr_cer for r in asr_rows if r.asr_cer is not None]),
            "high_disagreement": sum(r.asr_wer > HIGH_WER for r in asr_rows),
            "threshold": HIGH_WER,
        },
        "speakers": sorted(speakers.values(), key=lambda s: -s["hours"]),
        "split_preview": {
            "ratios": {"train": 0.8, "validation": 0.1, "test": 0.1},
            "counts": dict(split_counts),
            "hours": {k: round(v, 4) for k, v in split_hours.items()},
        },
    }


# ---------------------------------------------------------------- TTS evaluation


def evaluate_sentence(text: str) -> dict:
    """Synthesize, transcribe the result with ASR, and score it against the input text."""
    tts = synthesize(text, seed=0)  # Piper ignores the seed and varies slightly between runs
    asr = transcribe(Path(tts["audio_path"]), text)
    return {
        "text": text,
        "spoken_text": tts["spoken_text"],
        "audio_url": tts["audio_url"],
        "audio_id": tts["id"],
        "duration_sec": tts["duration_sec"],
        "inference_sec": tts["inference_sec"],
        "rtf": tts["rtf"],
        "asr_text": asr["text"],
        "wer": asr.get("wer"),
        "cer": asr.get("cer"),
    }


def summarize_run(items: list[dict]) -> dict:
    by_category: dict[str, list[dict]] = {}
    for item in items:
        by_category.setdefault(item.get("category") or "Khác", []).append(item)
    ratings = [i["mos"] for i in items if i.get("mos")]
    return {
        "count": len(items),
        "wer": _stats([i["wer"] for i in items if i.get("wer") is not None]),
        "cer": _stats([i["cer"] for i in items if i.get("cer") is not None]),
        "rtf": _stats([i["rtf"] for i in items]),
        "audio_sec_total": round(sum(i["duration_sec"] for i in items), 3),
        "by_category": [
            {
                "category": name,
                "count": len(group),
                "wer": round(statistics.fmean(g["wer"] for g in group), 4),
                "cer": round(statistics.fmean(g["cer"] for g in group), 4),
                "rtf": round(statistics.fmean(g["rtf"] for g in group), 4),
            }
            for name, group in by_category.items()
        ],
        "mos": {"rated": len(ratings), "mean": round(statistics.fmean(ratings), 2)} if ratings else None,
    }


def _eval_dir() -> Path:
    path = settings.data_root / "evaluations"
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_run(run: dict) -> None:
    (_eval_dir() / f"{run['id']}.json").write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")


def load_run(run_id: str) -> dict | None:
    path = _eval_dir() / f"{run_id}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def list_runs() -> list[dict]:
    runs = []
    for path in sorted(_eval_dir().glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            run = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        runs.append({k: run[k] for k in ("id", "name", "created_at", "tts_model", "asr_model", "summary")})
    return runs


def run_benchmark(name: str, sentences: list[dict]) -> dict:
    started = time.time()
    items = []
    for entry in sentences:
        result = evaluate_sentence(entry["text"])
        result["category"] = entry.get("category") or "Tùy chọn"
        items.append(result)
    run = {
        "id": str(uuid.uuid4()),
        "name": name,
        "created_at": started,
        "wall_sec": round(time.time() - started, 2),
        "tts_model": settings.tts_model,
        "asr_model": asr_name(),
        "device": "cpu",
        "normalization": METRIC_NORMALIZATION,
        "items": items,
    }
    run["summary"] = summarize_run(items)
    save_run(run)
    return run


def rate_run(run_id: str, ratings: dict[int, int]) -> dict | None:
    run = load_run(run_id)
    if run is None:
        return None
    for index, score in ratings.items():
        if 0 <= index < len(run["items"]):
            if score == 0:
                run["items"][index].pop("mos", None)
            else:
                run["items"][index]["mos"] = score
    run["summary"] = summarize_run(run["items"])
    save_run(run)
    return run


