"""Build ASR train/validation/test sets from the whole FPT Open Speech Dataset, plus FLEURS for testing.

FOSD ships no speaker labels, and Set001 mixes many voices throughout, so a random split would put
the same voice on both sides. Set002 is recorded voice by voice. The held-out voices below are
blocks of Set002 found with speaker embeddings; see training/README.md for the measurements.
"""

import csv
import hashlib
import io
import json
import re
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path

MIRROR, REVISION = "doof-ferb/fpt_fosd", "e6ff950456eeaef7a257e79bf7f4597bb39c264c"
SHARDS = {
    "data/train-00000-of-00002.parquet": "9f59b39da7980878e07e02887f207556e59f411512bcaca31d3c3b9bed32fa9f",
    "data/train-00001-of-00002.parquet": "6291cfc09f54efe20439dedc3a4eff38c0f9991a345078ac0ea42000dbe4c1d9",
}
FLEURS, FLEURS_REVISION = "google/fleurs", "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
FLEURS_FILES = {
    "validation": "parquet-data/vi_vn/validation-00000-of-00001.parquet",
    "test": "parquet-data/vi_vn/test-00000-of-00001.parquet",
}
SAMPLE_RATE = 16_000
# (first, last, voice, split) in Set002. Clips within GUARD of a block are dropped: the exact clip
# where one voice ends and the next begins is uncertain.
HELD_OUT = [
    (3772, 3980, "B", "test"),
    (6415, 6648, "C", "test"),
    (10317, 10516, "D", "test"),
    (10769, 10968, "A", "test"),
    (10969, 11799, "A", "unused"),  # same voice as test voice A: must not be trained on
    (9108, 9307, "V", "validation"),
]
GUARD = 20
NAME = re.compile(r"(Set00[12])_V0\.1_(\d{6})\.mp3$")
# Reading of digits and symbols is unknown, so those transcripts cannot be used as labels.
UNREADABLE = re.compile(r"[0-9%@+/*:]")


def label_text(text: str) -> str:
    """Lower case without punctuation: FOSD mixes both styles, and one consistent target is easier."""
    text = unicodedata.normalize("NFC", text).lower()
    return " ".join(re.sub(r"[^a-zà-ỹđ\s]", " ", text).split())


def place(name: str) -> tuple[str, str] | None:
    """(split, voice) for a clip, or None when it must not be used."""
    match = NAME.search(name)
    if not match:
        return None
    if match[1] == "Set002":
        index = int(match[2])
        for first, last, voice, split in HELD_OUT:
            if first <= index <= last:
                return None if split == "unused" else (split, voice)
        if any(first - GUARD <= index <= last + GUARD for first, last, _, _ in HELD_OUT):
            return None
    return "train", match[1]


def audio_problem(samples, sample_rate: int, words: int) -> str | None:
    """Reject audio that cannot match its transcript. 444 FOSD clips are silent but have text."""
    import numpy as np

    seconds, hop = len(samples) / sample_rate, sample_rate // 50
    if not 0.5 <= seconds <= 30:
        return "duration"
    frames = samples[: len(samples) // hop * hop].reshape(-1, hop)
    level = 10 * np.log10((frames**2).mean(1) + 1e-10)
    loud = np.percentile(level, 95)
    if loud < -50:
        return "silent"
    speech = float((level > max(loud - 35, -60)).mean()) * seconds
    return "too_many_words" if words / max(speech, 0.1) > 8 else None


def _convert(job: tuple) -> dict:
    import soundfile as sf
    import soxr

    data, target, text, extra = job
    samples, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    samples = samples.mean(1)
    if rate != SAMPLE_RATE:
        samples = soxr.resample(samples, rate, SAMPLE_RATE)
    problem = audio_problem(samples, SAMPLE_RATE, len(text.split())) if extra["set"] == "fosd" else None
    if not problem:
        sf.write(target, samples, SAMPLE_RATE, subtype="PCM_16")
    seconds = round(len(samples) / SAMPLE_RATE, 3)
    return {**extra, "audio": target, "text": text, "seconds": seconds, "problem": problem}


def _run(jobs, workers: int) -> list[dict]:
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        while batch := list(islice(jobs, 1000)):  # bounded memory: the shards hold about 800 MB of audio
            rows += pool.map(_convert, batch, chunksize=25)
    return rows


def _records(path: Path):
    import pyarrow.parquet as pq

    for batch in pq.ParquetFile(path).iter_batches(200):
        yield from batch.to_pylist()


def check_sha256(path: Path, expected: str) -> None:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 20):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"Unexpected checksum for {path}; refusing to build the dataset")


def build(shards: list[Path], fleurs: dict[str, Path], output: Path, workers: int = 4) -> dict:
    for path, expected in zip(shards, SHARDS.values(), strict=True):
        check_sha256(path, expected)
    audio = output / "audio"
    audio.mkdir(parents=True, exist_ok=False)
    skipped = {"held_out_guard": 0, "unreadable_text": 0}

    def fleurs_jobs():
        for split, path in fleurs.items():
            for number, row in enumerate(_records(path)):
                extra = {"set": "fleurs", "split": split, "voice": ""}
                target = str(audio / f"fleurs_{split}_{number:04d}.wav")
                yield row["audio"]["bytes"], target, row["raw_transcription"], extra

    def fosd_jobs():
        for path in shards:
            for row in _records(path):
                name, text = row["audio"]["path"], row["transcription"]
                if not (where := place(name)):
                    skipped["held_out_guard"] += 1
                    continue
                if UNREADABLE.search(text) or not label_text(text):
                    skipped["unreadable_text"] += 1
                    continue
                extra = {"set": "fosd", "split": where[0], "voice": where[1]}
                yield row["audio"]["bytes"], str(audio / f"{Path(name).stem}.wav"), label_text(text), extra

    rows = _run(fleurs_jobs(), workers) + _run(fosd_jobs(), workers)
    for problem in ("duration", "silent", "too_many_words"):
        skipped[problem] = sum(r["problem"] == problem for r in rows)
    rows = [r for r in rows if not r["problem"]]
    # FOSD repeats sentences. A sentence that is evaluated anywhere must not be trained on.
    evaluated = {label_text(r["text"]) for r in rows if r["split"] != "train"}
    clean = [r for r in rows if r["split"] != "train" or r["text"] not in evaluated]
    skipped["text_in_evaluation"] = len(rows) - len(clean)

    summary = {"skipped": skipped, "splits": {}}
    fields = ["audio", "text", "seconds", "voice"]
    for group in sorted({(r["set"], r["split"]) for r in clean}):
        subset = [r for r in clean if (r["set"], r["split"]) == group]
        with (output / f"{group[0]}_{group[1]}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(subset)
        summary["splits"]["_".join(group)] = {
            "clips": len(subset),
            "hours": round(sum(r["seconds"] for r in subset) / 3600, 2),
        }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
