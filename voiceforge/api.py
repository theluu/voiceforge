import json
import re
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Query,
    Response,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from voiceforge.collect import list_collections
from voiceforge.config import settings
from voiceforge.db import Recording, SessionLocal, Utterance, get_db, init_db
from voiceforge.metrics import (
    BENCHMARK_SET,
    dataset_metrics,
    evaluate_sentence,
    list_runs,
    load_run,
    rate_run,
    run_benchmark,
)
from voiceforge.pipeline import (
    AUDIO_EXTENSIONS,
    DuplicateAudio,
    TooLarge,
    export_dataset,
    ingest,
    process_utterance,
)
from voiceforge.schemas import (
    BenchmarkRequest,
    ExportRequest,
    ExportView,
    RatingsRequest,
    RecordingView,
    ReviewRequest,
    SynthesisRequest,
    UtteranceView,
)
from voiceforge.segment import segment_recording
from voiceforge.speech import asr_name, synthesize, transcribe, tts_license


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings.create_directories()
    init_db()
    with SessionLocal() as db:  # jobs run in this process, so a restart stops them
        for row in db.scalars(select(Recording).where(Recording.status.not_in(("done", "failed")))):
            row.status, row.error = "failed", "Interrupted by a restart; run it again to continue"
        db.commit()
    yield


app = FastAPI(title="VoiceForge", version="0.1.0", lifespan=lifespan)


@app.get("/", include_in_schema=False)
def reviewer_ui() -> FileResponse:
    return FileResponse(Path(__file__).parent / "static" / "index.html")


def authorize(x_api_key: str | None = Header(default=None)) -> None:
    if settings.api_key and x_api_key != settings.api_key:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid API key")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/v1/models", dependencies=[Depends(authorize)])
def models() -> dict:
    return {
        "asr": {"model": asr_name(), "device": "cpu"},
        "tts": {"model": settings.tts_model, "device": "cpu", "license": tts_license()},
        "fine_tuned": False,
    }


def store_upload(db: Session, model, audio: UploadFile, limit_mb: int, **fields):
    if Path(audio.filename or "").suffix.lower() not in AUDIO_EXTENSIONS:
        formats = ", ".join(sorted(AUDIO_EXTENSIONS))
        raise HTTPException(status_code=415, detail=f"Supported audio formats: {formats}")
    try:
        return ingest(db, model, audio.file, audio.filename, limit_mb, **fields)
    except TooLarge as exc:
        raise HTTPException(status_code=413, detail=str(exc))
    except DuplicateAudio as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@app.post(
    "/v1/utterances",
    response_model=UtteranceView,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(authorize)],
)
def create_utterance(
    audio: UploadFile = File(),
    speaker_id: str = Form(min_length=1, max_length=100),
    session_id: str = Form(min_length=1, max_length=100),
    source_type: str = Form(pattern="^(recorded|licensed_online)$"),
    source_ref: str = Form(min_length=1),
    license_name: str = Form(min_length=1),
    reference_text: str | None = Form(default=None),
    locale: str = Form(default="vi-VN"),
    db: Session = Depends(get_db),
) -> Utterance:
    return store_upload(
        db,
        Utterance,
        audio,
        settings.max_upload_mb,
        speaker_id=speaker_id,
        session_id=session_id,
        locale=locale,
        source_type=source_type,
        source_ref=source_ref,
        license_name=license_name,
        reference_text=reference_text,
    )


def find_utterance(db: Session, identifier: str) -> Utterance:
    row = db.get(Utterance, identifier)
    if row is None:
        raise HTTPException(status_code=404, detail="Utterance not found")
    return row


@app.get("/v1/utterances/{identifier}", response_model=UtteranceView, dependencies=[Depends(authorize)])
def get_utterance(identifier: str, db: Session = Depends(get_db)) -> Utterance:
    return find_utterance(db, identifier)


@app.get("/v1/utterances", response_model=list[UtteranceView], dependencies=[Depends(authorize)])
def list_utterances(
    status_filter: str | None = None,
    q: str | None = None,
    recording_id: str | None = None,
    limit: int = Query(default=200, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
):
    statement = select(Utterance).order_by(Utterance.created_at.desc()).limit(limit).offset(offset)
    if recording_id:
        statement = (
            statement.where(Utterance.recording_id == recording_id).order_by(None).order_by(Utterance.start_sec)
        )
    if status_filter:
        statement = statement.where(Utterance.status == status_filter)
    if q and q.strip():
        like = f"%{q.strip()}%"
        statement = statement.where(
            or_(
                Utterance.original_filename.ilike(like),
                Utterance.speaker_id.ilike(like),
                Utterance.session_id.ilike(like),
                Utterance.reference_text.ilike(like),
                Utterance.approved_text.ilike(like),
            )
        )
    return db.scalars(statement).all()


@app.get("/v1/stats", dependencies=[Depends(authorize)])
def stats(db: Session = Depends(get_db)) -> dict:
    by_status = dict(db.execute(select(Utterance.status, func.count()).group_by(Utterance.status)).all())
    total_seconds = db.scalar(select(func.coalesce(func.sum(Utterance.duration_sec), 0.0))) or 0.0
    passed_seconds = (
        db.scalar(
            select(func.coalesce(func.sum(Utterance.duration_sec), 0.0)).where(Utterance.status == "passed")
        )
        or 0.0
    )
    return {
        "total": sum(by_status.values()),
        "by_status": by_status,
        "speakers": db.scalar(select(func.count(func.distinct(Utterance.speaker_id)))) or 0,
        "sessions": db.scalar(select(func.count(func.distinct(Utterance.session_id)))) or 0,
        "total_hours": round(total_seconds / 3600, 4),
        "passed_hours": round(passed_seconds / 3600, 4),
    }


@app.get("/v1/utterances/{identifier}/audio", dependencies=[Depends(authorize)])
def utterance_audio(identifier: str, db: Session = Depends(get_db)) -> FileResponse:
    row = find_utterance(db, identifier)
    processed = row.qc.get("processed_audio_path") if row.qc else None
    path = Path(processed) if processed and Path(processed).exists() else Path(row.audio_path)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Audio file is missing from storage")
    return FileResponse(path)


def stored_files(row: Utterance) -> set[Path]:
    paths = {Path(row.audio_path)}
    if row.qc and row.qc.get("processed_audio_path"):
        paths.add(Path(row.qc["processed_audio_path"]))
    return paths


@app.delete(
    "/v1/utterances/{identifier}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(authorize)],
)
def delete_utterance(identifier: str, db: Session = Depends(get_db)) -> Response:
    """Withdraw consent: remove the record and every stored audio artifact."""
    row = find_utterance(db, identifier)
    paths = stored_files(row)
    db.delete(row)
    db.commit()
    for path in paths:
        path.unlink(missing_ok=True)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@app.post("/v1/utterances/{identifier}/process", response_model=UtteranceView, dependencies=[Depends(authorize)])
def process(identifier: str, db: Session = Depends(get_db)) -> Utterance:
    return process_utterance(db, find_utterance(db, identifier))


@app.post("/v1/utterances/{identifier}/asr", dependencies=[Depends(authorize)])
def run_asr(identifier: str, db: Session = Depends(get_db)) -> dict:
    row = find_utterance(db, identifier)
    try:
        result = transcribe(Path(row.audio_path), row.approved_text or row.reference_text)
    except ImportError as exc:
        raise HTTPException(status_code=503, detail=f"Speech dependencies unavailable: {exc}")
    row.asr_hypothesis = result["text"]
    row.asr_wer = result.get("wer")
    row.asr_cer = result.get("cer")
    db.commit()
    return result


@app.patch("/v1/utterances/{identifier}/review", response_model=UtteranceView, dependencies=[Depends(authorize)])
def review(identifier: str, request: ReviewRequest, db: Session = Depends(get_db)) -> Utterance:
    row = find_utterance(db, identifier)
    if request.decision == "passed" and not (request.approved_text or row.reference_text):
        raise HTTPException(status_code=422, detail="Passed audio requires approved or reference text")
    row.status = request.decision
    row.approved_text = request.approved_text or row.reference_text
    row.review_reason = request.reason
    db.commit()
    return row


def find_recording(db: Session, identifier: str) -> Recording:
    row = db.get(Recording, identifier)
    if row is None:
        raise HTTPException(status_code=404, detail="Recording not found")
    return row


def segment_job(identifier: str) -> None:
    with SessionLocal() as db:  # the request's session is closed by now
        if row := db.get(Recording, identifier):
            segment_recording(db, row)


@app.post(
    "/v1/recordings",
    response_model=RecordingView,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(authorize)],
)
def create_recording(
    tasks: BackgroundTasks,
    audio: UploadFile = File(),
    speaker_id: str = Form(min_length=1, max_length=100),
    session_id: str = Form(min_length=1, max_length=100),
    source_type: str = Form(pattern="^(recorded|licensed_online)$"),
    source_ref: str = Form(min_length=1),
    license_name: str = Form(min_length=1, max_length=200),
    locale: str = Form(default="vi-VN"),
    db: Session = Depends(get_db),
) -> Recording:
    """Upload a long recording; it is cut into clips in the background."""
    row = store_upload(
        db,
        Recording,
        audio,
        settings.max_recording_mb,
        speaker_id=speaker_id,
        session_id=session_id,
        locale=locale,
        source_type=source_type,
        source_ref=source_ref,
        license_name=license_name,
    )
    tasks.add_task(segment_job, row.id)
    return row


@app.get("/v1/recordings", response_model=list[RecordingView], dependencies=[Depends(authorize)])
def list_recordings(db: Session = Depends(get_db)) -> list[RecordingView]:
    drafted = dict(
        db.execute(
            select(Utterance.recording_id, func.count())
            .where(Utterance.recording_id.is_not(None), Utterance.asr_hypothesis.is_not(None))
            .group_by(Utterance.recording_id)
        ).all()
    )
    rows = db.scalars(select(Recording).order_by(Recording.created_at.desc()).limit(50)).all()
    return [RecordingView.model_validate(r).model_copy(update={"drafted": drafted.get(r.id, 0)}) for r in rows]


@app.post(
    "/v1/recordings/{identifier}/segment",
    response_model=RecordingView,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(authorize)],
)
def retry_recording(identifier: str, tasks: BackgroundTasks, db: Session = Depends(get_db)) -> Recording:
    row = find_recording(db, identifier)
    if row.status != "failed":
        raise HTTPException(status_code=409, detail="Only a failed recording can be run again")
    row.status, row.error = "queued", None
    db.commit()
    tasks.add_task(segment_job, row.id)
    return row


@app.delete(
    "/v1/recordings/{identifier}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(authorize)],
)
def delete_recording(identifier: str, db: Session = Depends(get_db)) -> Response:
    """Withdraw consent: remove the recording and every clip cut from it."""
    row = find_recording(db, identifier)
    if row.status not in ("done", "failed"):
        raise HTTPException(status_code=409, detail="Wait until processing has finished")
    paths = {Path(row.audio_path)}
    for clip in db.scalars(select(Utterance).where(Utterance.recording_id == identifier)).all():
        paths |= stored_files(clip)
        db.delete(clip)
    db.delete(row)
    db.commit()
    for path in paths:
        path.unlink(missing_ok=True)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@app.get("/v1/collections", dependencies=[Depends(authorize)])
def collections() -> list[dict]:
    """Results of the latest `voiceforge collect` runs."""
    return list_collections()


@app.post("/v1/datasets/exports", response_model=ExportView, dependencies=[Depends(authorize)])
def create_export(request: ExportRequest, db: Session = Depends(get_db)) -> dict:
    if request.train_ratio + request.validation_ratio >= 1:
        raise HTTPException(status_code=422, detail="Ratios must leave room for the test split")
    try:
        return export_dataset(db, request.version, request.train_ratio, request.validation_ratio)
    except FileExistsError:
        raise HTTPException(status_code=409, detail="Dataset version already exists")


@app.get("/v1/datasets/exports", dependencies=[Depends(authorize)])
def list_exports() -> list[dict]:
    root = settings.data_root / "exports"
    summaries = []
    for summary in sorted(root.glob("*/summary.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            data = json.loads(summary.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        data["created_at"] = summary.stat().st_mtime
        summaries.append(data)
    return summaries


@app.get("/v1/datasets/exports/{version}/manifest", dependencies=[Depends(authorize)])
def download_manifest(version: str) -> FileResponse:
    if not re.fullmatch(r"[A-Za-z0-9._-]+", version) or version in {".", ".."}:
        raise HTTPException(status_code=404, detail="Dataset version not found")
    path = settings.data_root / "exports" / version / "manifest.jsonl"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Dataset version not found")
    return FileResponse(path, media_type="application/x-ndjson", filename=f"{version}-manifest.jsonl")


@app.post("/v1/tts/synthesize", dependencies=[Depends(authorize)])
def run_tts(request: SynthesisRequest) -> dict:
    try:
        return synthesize(request.text)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except ImportError as exc:
        raise HTTPException(status_code=503, detail=f"Speech dependencies unavailable: {exc}")


@app.get("/v1/tts/audio/{identifier}", dependencies=[Depends(authorize)])
def generated_audio(identifier: str) -> FileResponse:
    if not re.fullmatch(r"[0-9a-f-]{36}", identifier):
        raise HTTPException(status_code=404, detail="Audio not found")
    path = settings.data_root / "generated" / f"{identifier}.wav"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Audio not found")
    return FileResponse(path, media_type="audio/wav", filename=f"{identifier}.wav")



@app.get("/v1/metrics", dependencies=[Depends(authorize)])
def metrics(db: Session = Depends(get_db)) -> dict:
    return dataset_metrics(list(db.scalars(select(Utterance)).all()))


def _guard_run_id(run_id: str) -> None:
    if not re.fullmatch(r"[0-9a-f-]{36}", run_id):
        raise HTTPException(status_code=404, detail="Benchmark not found")


@app.get("/v1/tts/benchmark-set", dependencies=[Depends(authorize)])
def benchmark_set() -> list[dict]:
    return BENCHMARK_SET


@app.post("/v1/tts/evaluate", dependencies=[Depends(authorize)])
def tts_evaluate(request: SynthesisRequest) -> dict:
    try:
        return evaluate_sentence(request.text)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except ImportError as exc:
        raise HTTPException(status_code=503, detail=f"Speech dependencies unavailable: {exc}")


@app.post("/v1/tts/benchmarks", dependencies=[Depends(authorize)])
def create_benchmark(request: BenchmarkRequest) -> dict:
    sentences = (
        [{"category": "Tùy chọn", "text": t.strip()} for t in request.sentences if t.strip()]
        if request.sentences
        else BENCHMARK_SET
    )
    if not sentences or any(len(s["text"]) > 500 for s in sentences):
        raise HTTPException(status_code=422, detail="Provide 1-20 sentences of at most 500 characters")
    try:
        return run_benchmark(request.name, sentences)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except ImportError as exc:
        raise HTTPException(status_code=503, detail=f"Speech dependencies unavailable: {exc}")


@app.get("/v1/tts/benchmarks", dependencies=[Depends(authorize)])
def benchmarks() -> list[dict]:
    return list_runs()


@app.get("/v1/tts/benchmarks/{run_id}", dependencies=[Depends(authorize)])
def get_benchmark(run_id: str) -> dict:
    _guard_run_id(run_id)
    run = load_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Benchmark not found")
    return run


@app.patch("/v1/tts/benchmarks/{run_id}/ratings", dependencies=[Depends(authorize)])
def rate_benchmark(run_id: str, request: RatingsRequest) -> dict:
    _guard_run_id(run_id)
    if any(not 0 <= score <= 5 for score in request.ratings.values()):
        raise HTTPException(status_code=422, detail="Ratings must be 1-5 (0 clears a rating)")
    run = rate_run(run_id, request.ratings)
    if run is None:
        raise HTTPException(status_code=404, detail="Benchmark not found")
    return run
