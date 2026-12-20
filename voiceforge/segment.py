"""Cut long recordings into sentence-sized clips with a draft transcript.

Silero VAD finds speech, cuts are placed in pauses, and ASR writes a draft that a person must approve.
"""

import hashlib
import threading
import uuid
import wave
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from voiceforge.config import settings
from voiceforge.db import Recording, Utterance
from voiceforge.pipeline import normalize_audio, process_utterance
from voiceforge.speech import transcribe

VAD_RATE = 16_000
MIN_PAUSE_SEC = 0.25  # shorter silences are stops inside words
SENTENCE_PAUSE_SEC = 0.5  # a pause this long ends a clip that is already long enough
MERGE_PAUSE_SEC = 1.5  # never join speech across a longer pause
PAD_SEC = 0.15
LOW_SNR_DB = 15.0
LOUD_EDGE_DB = 25.0  # an edge within this range of the loud parts may have lost part of a word

_job = threading.Lock()  # one recording at a time: VAD and ASR already use several cores


@dataclass(frozen=True)
class Clip:
    start: float
    end: float
    forced: bool = False  # cut inside continuous speech because no pause was available


def plan_clips(
    speech: list[tuple[float, float]],
    total: float,
    quietest: Callable[[float, float], float],
    min_sec: float,
    max_sec: float,
) -> list[Clip]:
    """Turn speech spans into clips. `quietest(a, b)` returns the quietest moment between a and b."""
    limit = max_sec - 2 * PAD_SEC  # padding must not push a clip over the limit
    spans: list[Clip] = []
    for start, end in speech:
        forced = False
        while end - start > limit:
            # keep both sides at least min_sec long
            cut = quietest(start + min_sec, min(start + limit, end - min_sec))
            spans.append(Clip(start, cut, True))
            start, forced = cut, True
        spans.append(Clip(start, end, forced))

    # Join across the shortest pauses first. Going left to right instead would attach the start of a
    # sentence to the previous one and leave its end alone.
    merged = spans
    while True:
        joins = []
        for i in range(len(merged) - 1):
            left, right = merged[i], merged[i + 1]
            pause = right.start - left.end
            short = min(left.end - left.start, right.end - right.start) < min_sec
            allowed = pause < SENTENCE_PAUSE_SEC or (short and pause <= MERGE_PAUSE_SEC)
            if pause > 0 and allowed and right.end - left.start <= limit:
                joins.append((pause, i))
        if not joins:
            break
        _, i = min(joins)
        joined = Clip(merged[i].start, merged[i + 1].end, merged[i].forced or merged[i + 1].forced)
        merged = [*merged[:i], joined, *merged[i + 2 :]]

    clips = []
    for i, clip in enumerate(merged):
        before = merged[i - 1].end if i else 0.0
        after = merged[i + 1].start if i + 1 < len(merged) else total
        clips.append(
            replace(
                clip,
                start=clip.start - min(PAD_SEC, (clip.start - before) / 2),
                end=clip.end + min(PAD_SEC, (after - clip.end) / 2),
            )
        )
    return clips


def _levels(samples):
    """Level in dB of every 20 ms frame."""
    import numpy as np

    hop = VAD_RATE // 50
    frames = samples[: len(samples) // hop * hop].reshape(-1, hop)
    return 10 * np.log10((frames**2).mean(1) + 1e-10)


def analyse(samples) -> tuple[list[Clip], list[dict]]:
    """Clips and the quality of each (estimated SNR in dB, warnings), from 16 kHz float samples."""
    import numpy as np
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    options = VadOptions(
        min_silence_duration_ms=int(MIN_PAUSE_SEC * 1000), min_speech_duration_ms=250, speech_pad_ms=30
    )
    speech = [
        (t["start"] / VAD_RATE, t["end"] / VAD_RATE) for t in get_speech_timestamps(samples, options)
    ]
    levels, rate = _levels(samples), 50

    def quietest(a: float, b: float) -> float:
        first, last = int(a * rate), max(int(a * rate) + 1, int(b * rate))
        window = np.convolve(levels, np.ones(5) / 5, mode="same")[first:last]  # 100 ms average
        return (first + int(window.argmin()) + 0.5) / rate

    clips = plan_clips(
        speech,
        len(samples) / VAD_RATE,
        quietest,
        settings.clip_min_sec,
        settings.clip_max_sec,
    )
    is_speech = np.zeros(len(levels), bool)
    for start, end in speech:
        is_speech[int(start * rate) : int(end * rate) + 1] = True

    def snr(clip: Clip) -> float | None:
        inside = slice(int(clip.start * rate), int(clip.end * rate))
        near = slice(max(0, inside.start - 2 * rate), inside.stop + 2 * rate)
        voice, noise = levels[inside][is_speech[inside]], levels[near][~is_speech[near]]
        if len(voice) < 5 or len(noise) < 5:
            return None  # no pause nearby: the noise level is unknown
        return round(min(60.0, float(np.median(voice) - np.median(noise))), 1)

    loud = np.percentile(levels, 95) if len(levels) else 0.0

    def cut_in_speech(clip: Clip) -> bool:
        edges = [int(clip.start * rate), min(len(levels) - 1, int(clip.end * rate))]
        return clip.forced or any(levels[max(0, e - 1) : e + 2].min() > loud - LOUD_EDGE_DB for e in edges)

    quality = []
    for clip in clips:
        ratio = snr(clip)
        warnings = ["cut_in_speech"] if cut_in_speech(clip) else []
        if ratio is not None and ratio < LOW_SNR_DB:
            warnings.append("low_snr")
        quality.append({"snr_db": ratio, "warnings": warnings})
    return clips, quality


def _cut(source: Path, clip: Clip, target: Path) -> None:
    with wave.open(str(source), "rb") as audio:
        rate = audio.getframerate()
        audio.setpos(int(clip.start * rate))
        data = audio.readframes(int(clip.end * rate) - int(clip.start * rate))
        with wave.open(str(target), "wb") as output:
            output.setparams((audio.getnchannels(), audio.getsampwidth(), rate, 0, "NONE", ""))
            output.writeframes(data)


def _create_clips(db: Session, recording: Recording) -> None:
    from faster_whisper.audio import decode_audio

    normalized = normalize_audio(Path(recording.audio_path), recording.id)
    written: list[Path] = []
    try:
        samples = decode_audio(str(normalized), sampling_rate=VAD_RATE)
        recording.duration_sec = round(len(samples) / VAD_RATE, 3)
        if recording.duration_sec > settings.max_recording_hours * 3600:
            raise ValueError(f"Recording is longer than {settings.max_recording_hours} hours")
        clips, quality = analyse(samples)
        if not clips:
            raise ValueError("No speech found in this recording")
        seen: set[str] = set()
        for number, (clip, measured) in enumerate(zip(clips, quality, strict=True), 1):
            identifier = str(uuid.uuid4())
            path = settings.data_root / "raw" / f"{identifier}.wav"
            written.append(path)
            _cut(normalized, clip, path)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in seen or db.scalar(select(Utterance.id).where(Utterance.sha256 == digest)):
                path.unlink()
                continue
            seen.add(digest)
            db.add(
                Utterance(
                    id=identifier,
                    audio_path=str(path),
                    original_filename=f"{Path(recording.original_filename).stem}_{number:04d}.wav",
                    sha256=digest,
                    speaker_id=recording.speaker_id,
                    session_id=recording.session_id,
                    locale=recording.locale,
                    source_type=recording.source_type,
                    source_ref=recording.source_ref,
                    license_name=recording.license_name,
                    recording_id=recording.id,
                    start_sec=round(clip.start, 3),
                    end_sec=round(clip.end, 3),
                    qc={"segment": measured},
                )
            )
        recording.clip_count = len(seen)
        recording.status = "transcribing"
        db.commit()
    except Exception:
        db.rollback()
        for path in written:
            path.unlink(missing_ok=True)
        raise
    finally:
        normalized.unlink(missing_ok=True)  # only the raw file and the clips are kept


def segment_recording(db: Session, recording: Recording) -> Recording:
    """Cut, check and transcribe. Safe to call again after a failure: finished work is kept."""
    with _job:
        try:
            recording.error = None
            clips = select(Utterance).where(Utterance.recording_id == recording.id)
            if not db.scalars(clips).first():
                recording.status = "segmenting"
                db.commit()
                _create_clips(db, recording)
            recording.status = "transcribing"
            db.commit()
            for row in db.scalars(clips.order_by(Utterance.start_sec)).all():
                if row.status in ("uploaded", "preprocessing"):
                    process_utterance(db, row)
                if row.asr_hypothesis is None and row.status != "rejected":
                    text = transcribe(Path(row.audio_path))["text"]
                    row.asr_hypothesis = text
                    if not text.strip():
                        row.qc = {**row.qc, "warnings": [*row.qc["warnings"], "no_words"]}
                        row.status = "needs_review"
                    db.commit()
            recording.status = "done"
        except Exception as exc:  # noqa: BLE001 - a background job reports its failure in the row
            db.rollback()
            recording.status, recording.error = "failed", f"{type(exc).__name__}: {exc}"[:500]
        db.commit()
    return recording
