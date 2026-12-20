"""Build a single-voice TTS dataset from the FPT Open Speech Dataset (FOSD).

FOSD ships no speaker labels. Speaker embeddings (WeSpeaker ResNet34-LM) showed that Set002 is
recorded in contiguous blocks of about 1,000 clips per voice. This module uses the block with the
most consistent voice; see training/README.md for the measurements.

Source: https://data.mendeley.com/datasets/k9sxg2twv4/4 (Copyright 2018 FPT Corporation, FPT Public
License), read through the Hugging Face mirror pinned below.
"""

import argparse
import csv
import hashlib
import io
import json
import re
import unicodedata
from pathlib import Path

MIRROR = "doof-ferb/fpt_fosd"
SHARD = "data/train-00001-of-00002.parquet"
SHARD_SHA256 = "6291cfc09f54efe20439dedc3a4eff38c0f9991a345078ac0ea42000dbe4c1d9"
FIRST, LAST = 10769, 11799
# Cosine similarity to the block centroid below 0.6: another voice, or nearly empty audio.
EXCLUDED = {11069, 11449, 11501, 11545}
SAMPLE_RATE = 22_050  # Piper "medium" voices; every clip of this voice is 48 kHz at source
MIN_SEC, MAX_SEC = 1.5, 12.0
TEST_SIZE, VALIDATION_SIZE = 60, 40
NAME = re.compile(r"Set002_V0\.1_(\d{6})\.mp3$")
# Digits have no spoken form here, and f/j/w/z mark foreign words whose reading in the audio is unknown.
UNSUPPORTED = re.compile(r"[0-9fjwz%@+/:]")


def clean_text(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def clip_index(name: str) -> int | None:
    """Index of a clip that belongs to the selected voice, otherwise None."""
    match = NAME.search(name)
    if not match:
        return None
    index = int(match[1])
    return index if FIRST <= index <= LAST and index not in EXCLUDED else None


def assign_splits(names: list[str]) -> dict[str, str]:
    """Fixed-size splits ordered by hash: stable across runs and independent of file order."""
    ranked = sorted(names, key=lambda n: hashlib.sha256(n.encode()).hexdigest())
    held_out = TEST_SIZE + VALIDATION_SIZE
    return {
        n: "test" if i < TEST_SIZE else "validation" if i < held_out else "train"
        for i, n in enumerate(ranked)
    }


def trim_silence(samples, sample_rate: int, keep_sec: float = 0.1):
    """Trim edge silence (35 dB below the loud parts) and leave a short margin."""
    import numpy as np

    hop = sample_rate // 100
    count = len(samples) // hop
    if count < 10:
        return samples
    energy = (samples[: count * hop].reshape(count, hop) ** 2).mean(1)
    level = 10 * np.log10(energy + 1e-10)
    active = np.flatnonzero(level > np.percentile(level, 95) - 35)
    margin = int(keep_sec * sample_rate)
    return samples[max(0, active[0] * hop - margin) : (active[-1] + 1) * hop + margin]


def build(parquet: Path, output: Path) -> dict:
    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf
    import soxr

    digest = hashlib.sha256()
    with parquet.open("rb") as stream:
        while chunk := stream.read(1 << 20):
            digest.update(chunk)
    if digest.hexdigest() != SHARD_SHA256:
        raise ValueError(f"Unexpected checksum for {parquet}; refusing to build the dataset")

    clips, skipped = {}, {"unsupported_text": 0, "duration": 0, "clipping": 0}
    for batch in pq.ParquetFile(parquet).iter_batches(200):
        for row in batch.to_pylist():
            name = row["audio"]["path"]
            if clip_index(name) is None:
                continue
            text = clean_text(row["transcription"])
            if not text or UNSUPPORTED.search(text.lower()):
                skipped["unsupported_text"] += 1
                continue
            audio, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32", always_2d=True)
            audio = audio.mean(1)
            if np.mean(np.abs(audio) > 0.999) > 0.001:
                skipped["clipping"] += 1
                continue
            audio = trim_silence(soxr.resample(audio, rate, SAMPLE_RATE), SAMPLE_RATE)
            if not MIN_SEC <= len(audio) / SAMPLE_RATE <= MAX_SEC:
                skipped["duration"] += 1
                continue
            clips[Path(name).stem] = (text, audio)

    splits = assign_splits(list(clips))
    summary = {"source": MIRROR, "shard_sha256": SHARD_SHA256, "skipped": skipped, "splits": {}}
    for split in ("train", "validation", "test"):
        folder = output / split
        folder.mkdir(parents=True, exist_ok=False)
        seconds = 0.0
        names = sorted(n for n, s in splits.items() if s == split)
        with (folder / "metadata.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["file_name", "text"])
            for name in names:
                text, audio = clips[name]
                sf.write(folder / f"{name}.wav", audio, SAMPLE_RATE, subtype="PCM_16")
                writer.writerow([f"{name}.wav", text])
                seconds += len(audio) / SAMPLE_RATE
        summary["splits"][split] = {"clips": len(names), "minutes": round(seconds / 60, 2)}
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.parquet, args.output), indent=2))
