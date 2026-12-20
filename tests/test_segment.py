from itertools import pairwise

import pytest
from sqlalchemy import select
from test_api import wav_bytes

from voiceforge import segment
from voiceforge.db import Recording, SessionLocal, Utterance
from voiceforge.segment import Clip, plan_clips

META = {
    "speaker_id": "speaker-01",
    "session_id": "session-01",
    "source_type": "recorded",
    "source_ref": "consent-v1",
    "license_name": "private-consent",
}


def middle(a, b):
    return (a + b) / 2


def plan(speech, total=60.0):
    return plan_clips(speech, total, middle, 2.0, 12.0)


def test_long_pause_separates_sentences_and_short_pause_does_not():
    clips = plan([(1, 4), (4.3, 7), (8, 11)])
    assert [(round(c.start, 2), round(c.end, 2)) for c in clips] == [(0.85, 7.15), (7.85, 11.15)]


def test_short_speech_joins_its_neighbour_unless_the_pause_is_long():
    assert len(plan([(1, 2), (3, 6)])) == 1
    assert len(plan([(1, 2), (5, 8)])) == 2


def test_sentence_start_stays_with_its_own_sentence():
    # A 0.7 s opening, a short breath, then the rest. Joining left to right put the opening in the
    # previous clip.
    clips = plan([(0, 8), (9, 9.7), (10, 13)])
    assert [(round(c.start, 2), round(c.end, 2)) for c in clips] == [(0, 8.15), (8.85, 13.15)]


def test_continuous_speech_is_cut_within_limits_and_flagged():
    clips = plan([(0, 30)], total=30.0)
    assert all(c.forced and 2 <= c.end - c.start <= 12 for c in clips)
    assert clips[0].start == 0 and clips[-1].end == 30
    assert all(a.end == b.start for a, b in pairwise(clips))


def test_padding_never_overlaps_or_leaves_the_recording():
    clips = plan([(0.05, 6), (6.2, 16), (16.1, 20)], total=20.02)
    assert clips[0].start >= 0 and clips[-1].end <= 20.02
    assert all(a.end <= b.start + 1e-9 for a, b in pairwise(clips))
    assert all(c.end - c.start <= 12 for c in clips)


@pytest.fixture
def fake_speech(monkeypatch):
    """Two clips without the VAD and ASR models, which the test environment does not have."""

    def create(db, recording):
        for number, start in enumerate((0.0, 2.0), 1):
            path = segment.settings.data_root / "raw" / f"{recording.id}-{number}.wav"
            path.write_bytes(wav_bytes(1.0 + number / 10))
            db.add(
                Utterance(
                    id=f"{recording.id[:30]}-{number}",
                    audio_path=str(path),
                    original_filename=f"long_{number:04d}.wav",
                    sha256=f"{recording.id}{number}",
                    recording_id=recording.id,
                    start_sec=start,
                    end_sec=start + 1,
                    qc={"segment": {"snr_db": 9.0, "warnings": ["low_snr"]}},
                    **META,
                )
            )
        recording.clip_count = 2
        db.commit()

    monkeypatch.setattr(segment, "_create_clips", create)
    monkeypatch.setattr(segment, "transcribe", lambda path: {"text": "xin chào"})


def upload(client):
    files = {"audio": ("long.wav", wav_bytes(3.0), "audio/wav")}
    return client.post("/v1/recordings", files=files, data=META)


def test_recording_becomes_clips_waiting_for_review(client, fake_speech):
    response = upload(client)
    assert response.status_code == 202
    row = client.get("/v1/recordings").json()[0]
    assert (row["status"], row["clip_count"], row["drafted"]) == ("done", 2, 2)
    clips = client.get("/v1/utterances", params={"recording_id": row["id"]}).json()
    assert [c["start_sec"] for c in clips] == [0.0, 2.0]
    assert all(c["asr_hypothesis"] == "xin chào" and c["approved_text"] is None for c in clips)
    assert all("low_snr" in c["qc"]["warnings"] and c["status"] == "needs_review" for c in clips)
    # the warning measured on the long recording survives another quality check
    again = client.post(f"/v1/utterances/{clips[0]['id']}/process").json()
    assert again["qc"]["warnings"].count("low_snr") == 1
    assert upload(client).status_code == 409


def test_failed_transcription_resumes_without_cutting_again(client, fake_speech, monkeypatch):
    calls = []

    def flaky(path):
        calls.append(path)
        if len(calls) == 2:
            raise RuntimeError("model unavailable")
        return {"text": "xin chào"}

    monkeypatch.setattr(segment, "transcribe", flaky)
    identifier = upload(client).json()["id"]
    row = client.get("/v1/recordings").json()[0]
    assert row["status"] == "failed" and "model unavailable" in row["error"] and row["drafted"] == 1
    assert client.post(f"/v1/recordings/{identifier}/segment").status_code == 202
    row = client.get("/v1/recordings").json()[0]
    assert (row["status"], row["drafted"], len(calls)) == ("done", 2, 3)
    assert client.post(f"/v1/recordings/{identifier}/segment").status_code == 409


def test_deleting_a_recording_removes_every_clip_and_file(client, fake_speech):
    identifier = upload(client).json()["id"]
    assert client.delete(f"/v1/recordings/{identifier}").status_code == 204
    assert client.get("/v1/utterances").json() == []
    root = segment.settings.data_root
    assert not list((root / "raw").iterdir()) and not list((root / "processed").iterdir())


def test_unreadable_recording_reports_the_reason(client):
    pytest.importorskip("faster_whisper")
    files = {"audio": ("bad.mp3", b"not audio", "audio/mpeg")}
    client.post("/v1/recordings", files=files, data=META)
    row = client.get("/v1/recordings").json()[0]
    assert row["status"] == "failed" and "could not decode" in row["error"]


def test_analyse_cuts_silence_and_measures_noise():
    np = pytest.importorskip("numpy")
    pytest.importorskip("faster_whisper")
    clips, quality = segment.analyse(np.zeros(16_000 * 3, "float32"))
    assert clips == [] and quality == []


def test_cut_writes_the_requested_range(tmp_path):
    source, target = tmp_path / "a.wav", tmp_path / "b.wav"
    source.write_bytes(wav_bytes(3.0))
    segment._cut(source, Clip(0.5, 2.0), target)
    from voiceforge.pipeline import inspect_wav

    assert inspect_wav(target)["duration_sec"] == 1.5


def test_restart_marks_running_jobs_as_failed():
    from fastapi.testclient import TestClient

    from voiceforge.api import app

    with SessionLocal() as db:
        db.add(
            Recording(
                id="r1", audio_path="x", original_filename="x.wav", sha256="x", status="segmenting", **META
            )
        )
        db.commit()
    with TestClient(app):
        pass
    with SessionLocal() as db:
        assert db.scalar(select(Recording.status)) == "failed"


def test_old_database_gets_the_new_columns():
    from sqlalchemy import inspect, text

    from voiceforge.db import engine, init_db

    with engine.begin() as connection:
        connection.execute(text("DROP INDEX ix_utterances_recording_id"))
        for column in ("recording_id", "start_sec", "end_sec"):
            connection.execute(text(f"ALTER TABLE utterances DROP COLUMN {column}"))
    init_db()
    names = {c["name"] for c in inspect(engine).get_columns("utterances")}
    assert {"recording_id", "start_sec", "end_sec"} <= names
