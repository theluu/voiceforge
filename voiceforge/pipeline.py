import hashlib
import json
import shutil
import subprocess
import uuid
import wave
from collections import Counter
from pathlib import Path
from typing import BinaryIO

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from voiceforge.config import settings
from voiceforge.db import Recording, Utterance

AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".oga", ".opus"}


class TooLarge(ValueError):
    pass


class DuplicateAudio(ValueError):
    pass


def ingest(
    db: Session,
    model: type[Utterance] | type[Recording],
    stream: BinaryIO,
    filename: str,
    limit_mb: int,
    **fields,
) -> Utterance | Recording:
    """Store an audio file unchanged and register it; the checksum keeps duplicates out."""
    identifier = str(uuid.uuid4())
    destination = settings.data_root / "raw" / f"{identifier}{Path(filename).suffix.lower()}"
    digest, size = hashlib.sha256(), 0
    try:
        with destination.open("wb") as output:
            while chunk := stream.read(1024 * 1024):
                size += len(chunk)
                if size > limit_mb * 1024 * 1024:
                    raise TooLarge("Upload exceeds configured limit")
                digest.update(chunk)
                output.write(chunk)
        row = model(
            id=identifier,
            audio_path=str(destination),
            original_filename=Path(filename).name,
            sha256=digest.hexdigest(),
            **fields,
        )
        db.add(row)
        try:
            db.commit()
        except IntegrityError as exc:
            db.rollback()
            raise DuplicateAudio("Audio with this checksum already exists") from exc
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    db.refresh(row)
    return row


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_wav(path: Path) -> dict:
    """Inspect PCM WAV using the stdlib; never mutates the source file."""
    with wave.open(str(path), "rb") as audio:
        channels = audio.getnchannels()
        sample_width = audio.getsampwidth()
        sample_rate = audio.getframerate()
        frames = audio.getnframes()
        compression = audio.getcomptype()
        raw = audio.readframes(frames)

    duration = frames / sample_rate if sample_rate else 0.0
    peak_ratio = 0.0
    clipping_ratio = 0.0
    if sample_width == 2 and raw:
        import array

        samples = array.array("h")
        samples.frombytes(raw)
        if samples:
            max_value = 32767
            peak_ratio = max(abs(value) for value in samples) / max_value
            clipping_ratio = sum(abs(value) >= int(max_value * 0.999) for value in samples) / len(samples)

    warnings = []
    if duration < settings.min_duration_sec:
        warnings.append("too_short")
    if duration > settings.max_duration_sec:
        warnings.append("too_long")
    if channels != 1:
        warnings.append("not_mono")
    if sample_rate != settings.target_sample_rate:
        warnings.append("sample_rate_mismatch")
    if compression != "NONE":
        warnings.append("compressed_wav")
    if peak_ratio < 0.005:
        warnings.append("near_silence")
    if clipping_ratio > 0.001:
        warnings.append("clipping")

    return {
        "duration_sec": round(duration, 4),
        "sample_rate_hz": sample_rate,
        "channels": channels,
        "sample_width_bytes": sample_width,
        "peak_ratio": round(peak_ratio, 6),
        "clipping_ratio": round(clipping_ratio, 6),
        "warnings": warnings,
    }


def normalize_audio(path: Path, identifier: str) -> Path:
    """Create a deterministic training WAV while preserving the immutable raw upload."""
    output = settings.data_root / "processed" / f"{identifier}.wav"
    if path.suffix.lower() == ".wav":
        try:
            source = inspect_wav(path)
            if (
                source["sample_rate_hz"] == settings.target_sample_rate
                and source["channels"] == 1
                and source["sample_width_bytes"] == 2
            ):
                shutil.copyfile(path, output)
                return output
        except (wave.Error, EOFError, OSError):
            pass
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(settings.target_sample_rate),
        "-c:a",
        "pcm_s16le",
        str(output),
    ]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True, timeout=120)
    except FileNotFoundError as exc:
        raise RuntimeError("FFmpeg is required to decode and normalize audio") from exc
    except subprocess.CalledProcessError as exc:
        output.unlink(missing_ok=True)
        detail = exc.stderr.strip()[-500:] or "unsupported or corrupt audio"
        raise RuntimeError(f"FFmpeg could not decode audio: {detail}") from exc
    return output


def process_utterance(db: Session, utterance: Utterance) -> Utterance:
    utterance.status = "preprocessing"
    segment = (utterance.qc or {}).get("segment")  # measured on the long recording, not repeatable here
    db.commit()
    try:
        normalized = normalize_audio(Path(utterance.audio_path), utterance.id)
        qc = inspect_wav(normalized)
        qc["raw_audio_path"] = utterance.audio_path
        qc["processed_audio_path"] = str(normalized)
        if segment:
            qc["segment"] = segment
            qc["warnings"] += segment["warnings"]
        utterance.duration_sec = qc["duration_sec"]
        utterance.sample_rate_hz = qc["sample_rate_hz"]
        utterance.channels = qc["channels"]
        utterance.qc = qc
        utterance.status = "needs_review" if qc["warnings"] else "qc_pending"
    except (wave.Error, EOFError, OSError, RuntimeError) as exc:
        utterance.qc = {"warnings": ["unreadable_audio"], "error": str(exc)}
        utterance.status = "rejected"
        utterance.review_reason = "Audio is not a readable PCM WAV file"
    db.commit()
    return utterance


def stable_split(session_id: str, train_ratio: float, validation_ratio: float) -> str:
    value = int(hashlib.sha256(session_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    if value < train_ratio:
        return "train"
    if value < train_ratio + validation_ratio:
        return "validation"
    return "test"


def export_dataset(db: Session, version: str, train_ratio: float, validation_ratio: float) -> dict:
    rows = db.scalars(
        select(Utterance).where(Utterance.status == "passed").order_by(Utterance.id)
    ).all()
    export_dir = settings.data_root / "exports" / version
    export_dir.mkdir(parents=True, exist_ok=False)
    manifest_path = export_dir / "manifest.jsonl"
    counts: Counter[str] = Counter()
    total_seconds = 0.0
    with manifest_path.open("w", encoding="utf-8") as output:
        for row in rows:
            split = stable_split(row.session_id, train_ratio, validation_ratio)
            counts[split] += 1
            total_seconds += row.duration_sec or 0.0
            record = {
                "utterance_id": row.id,
                "audio_path": row.qc.get("processed_audio_path", row.audio_path),
                "text": row.approved_text or row.reference_text,
                "speaker_id": row.speaker_id,
                "session_id": row.session_id,
                "locale": row.locale,
                "duration_sec": row.duration_sec,
                "sha256": row.sha256,
                "split": split,
                "dataset_version": version,
                "source_ref": row.source_ref,
                "license": row.license_name,
                "recording_id": row.recording_id,
                "start_sec": row.start_sec,
                "end_sec": row.end_sec,
            }
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
    summary = {
        "version": version,
        "manifest_path": str(manifest_path),
        "utterance_count": len(rows),
        "duration_hours": round(total_seconds / 3600, 4),
        "split_counts": dict(counts),
    }
    (export_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary
