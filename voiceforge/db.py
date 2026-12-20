from datetime import UTC, datetime

from sqlalchemy import JSON, DateTime, Float, Integer, String, Text, create_engine, inspect, text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from voiceforge.config import settings


class Base(DeclarativeBase):
    pass


class Utterance(Base):
    __tablename__ = "utterances"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    audio_path: Mapped[str] = mapped_column(Text)
    original_filename: Mapped[str] = mapped_column(Text)
    sha256: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    speaker_id: Mapped[str] = mapped_column(String(100), index=True)
    session_id: Mapped[str] = mapped_column(String(100), index=True)
    locale: Mapped[str] = mapped_column(String(20), default="vi-VN")
    source_type: Mapped[str] = mapped_column(String(30))
    source_ref: Mapped[str] = mapped_column(Text)
    license_name: Mapped[str] = mapped_column(String(200))
    reference_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    asr_hypothesis: Mapped[str | None] = mapped_column(Text, nullable=True)
    approved_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    asr_wer: Mapped[float | None] = mapped_column(Float, nullable=True)
    asr_cer: Mapped[float | None] = mapped_column(Float, nullable=True)
    status: Mapped[str] = mapped_column(String(30), default="uploaded", index=True)
    review_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    duration_sec: Mapped[float | None] = mapped_column(Float, nullable=True)
    sample_rate_hz: Mapped[int | None] = mapped_column(Integer, nullable=True)
    channels: Mapped[int | None] = mapped_column(Integer, nullable=True)
    qc: Mapped[dict] = mapped_column(JSON, default=dict)
    # Set when the utterance was cut from a long recording
    recording_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    start_sec: Mapped[float | None] = mapped_column(Float, nullable=True)
    end_sec: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )


class Recording(Base):
    """A long recording that is cut into utterances."""

    __tablename__ = "recordings"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    audio_path: Mapped[str] = mapped_column(Text)
    original_filename: Mapped[str] = mapped_column(Text)
    sha256: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    speaker_id: Mapped[str] = mapped_column(String(100))
    session_id: Mapped[str] = mapped_column(String(100))
    locale: Mapped[str] = mapped_column(String(20), default="vi-VN")
    source_type: Mapped[str] = mapped_column(String(30))
    source_ref: Mapped[str] = mapped_column(Text)
    license_name: Mapped[str] = mapped_column(String(200))
    status: Mapped[str] = mapped_column(String(30), default="queued", index=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    duration_sec: Mapped[float | None] = mapped_column(Float, nullable=True)
    clip_count: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )


engine = create_engine(
    settings.database_url,
    connect_args={"check_same_thread": False} if settings.database_url.startswith("sqlite") else {},
)
SessionLocal = sessionmaker(engine, expire_on_commit=False)


def init_db() -> None:
    Base.metadata.create_all(engine)
    # Lightweight forward migration for databases created before these columns existed.
    existing = {column["name"] for column in inspect(engine).get_columns("utterances")}
    with engine.begin() as connection:
        for name in ("asr_wer", "asr_cer", "start_sec", "end_sec"):
            if name not in existing:
                connection.execute(text(f"ALTER TABLE utterances ADD COLUMN {name} FLOAT"))
        if "recording_id" not in existing:
            connection.execute(text("ALTER TABLE utterances ADD COLUMN recording_id VARCHAR(36)"))
            connection.execute(text("CREATE INDEX ix_utterances_recording_id ON utterances (recording_id)"))


def get_db():
    with SessionLocal() as db:
        yield db

