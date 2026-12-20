from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class UtteranceView(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    original_filename: str
    sha256: str
    speaker_id: str
    session_id: str
    locale: str
    source_type: str
    source_ref: str
    license_name: str
    reference_text: str | None
    asr_hypothesis: str | None
    approved_text: str | None
    asr_wer: float | None
    asr_cer: float | None
    status: str
    review_reason: str | None
    duration_sec: float | None
    sample_rate_hz: int | None
    channels: int | None
    qc: dict
    recording_id: str | None
    start_sec: float | None
    end_sec: float | None
    created_at: datetime
    updated_at: datetime


class RecordingView(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    original_filename: str
    speaker_id: str
    session_id: str
    source_ref: str
    license_name: str
    status: str
    error: str | None
    duration_sec: float | None
    clip_count: int
    drafted: int = 0  # clips that already have an ASR draft
    created_at: datetime


class ReviewRequest(BaseModel):
    decision: Literal["passed", "rejected", "needs_review"]
    approved_text: str | None = None
    reason: str | None = None


class ExportRequest(BaseModel):
    version: str = Field(pattern=r"^[A-Za-z0-9._-]+$")
    train_ratio: float = Field(default=0.8, gt=0, lt=1)
    validation_ratio: float = Field(default=0.1, gt=0, lt=1)


class ExportView(BaseModel):
    version: str
    manifest_path: str
    utterance_count: int
    duration_hours: float
    split_counts: dict[str, int]


class SynthesisRequest(BaseModel):
    text: str = Field(min_length=1, max_length=500)



class BenchmarkRequest(BaseModel):
    name: str = Field(default="Benchmark mặc định", max_length=100)
    sentences: list[str] | None = Field(default=None, max_length=20)


class RatingsRequest(BaseModel):
    ratings: dict[int, int]
