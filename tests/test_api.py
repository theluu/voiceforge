import io
import wave


def wav_bytes(seconds: float = 1.0, sample_rate: int = 22050) -> bytes:
    target = io.BytesIO()
    with wave.open(target, "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        output.writeframes((b"\x01\x01") * int(seconds * sample_rate))
    return target.getvalue()


def test_ingest_process_review_export(client):
    response = client.post(
        "/v1/utterances",
        files={"audio": ("sample.wav", wav_bytes(), "audio/wav")},
        data={
            "speaker_id": "speaker-01",
            "session_id": "session-01",
            "source_type": "recorded",
            "source_ref": "consent-v1",
            "license_name": "private-consent",
            "reference_text": "Xin chào Việt Nam",
        },
    )
    assert response.status_code == 201
    identifier = response.json()["id"]
    processed = client.post(f"/v1/utterances/{identifier}/process")
    assert processed.status_code == 200
    assert processed.json()["duration_sec"] == 1.0

    reviewed = client.patch(
        f"/v1/utterances/{identifier}/review",
        json={"decision": "passed", "approved_text": "Xin chào Việt Nam"},
    )
    assert reviewed.status_code == 200
    exported = client.post("/v1/datasets/exports", json={"version": "test-v1"})
    assert exported.status_code == 200
    assert exported.json()["utterance_count"] == 1


def test_rejects_duplicate_audio(client):
    payload = {
        "speaker_id": "s",
        "session_id": "one",
        "source_type": "recorded",
        "source_ref": "consent",
        "license_name": "private",
    }
    first = client.post(
        "/v1/utterances", files={"audio": ("a.wav", wav_bytes(), "audio/wav")}, data=payload
    )
    second = client.post(
        "/v1/utterances", files={"audio": ("b.wav", wav_bytes(), "audio/wav")}, data=payload
    )
    assert first.status_code == 201
    assert second.status_code == 409


def test_reviewer_ui_is_available(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Trạm kiểm duyệt dữ liệu giọng nói" in response.text


def test_mp3_upload_is_accepted_then_invalid_content_is_rejected(client):
    response = client.post(
        "/v1/utterances",
        files={"audio": ("sample.mp3", b"not-a-real-mp3", "audio/mpeg")},
        data={
            "speaker_id": "speaker-mp3",
            "session_id": "session-mp3",
            "source_type": "recorded",
            "source_ref": "consent-v1",
            "license_name": "private-consent",
        },
    )
    assert response.status_code == 201
    processed = client.post(f"/v1/utterances/{response.json()['id']}/process")
    assert processed.status_code == 200
    assert processed.json()["status"] == "rejected"
    assert "unreadable_audio" in processed.json()["qc"]["warnings"]


def _upload(client, name="a.wav", text="Xin chào"):
    return client.post(
        "/v1/utterances",
        files={"audio": (name, wav_bytes(), "audio/wav")},
        data={
            "speaker_id": "s1",
            "session_id": "ss1",
            "source_type": "recorded",
            "source_ref": "consent-v1",
            "license_name": "private-consent",
            "reference_text": text,
        },
    )


def test_stats_search_audio_delete(client, tmp_path):
    identifier = _upload(client).json()["id"]
    client.post(f"/v1/utterances/{identifier}/process")
    stats = client.get("/v1/stats").json()
    assert stats["total"] == 1 and stats["speakers"] == 1
    assert len(client.get("/v1/utterances", params={"q": "xin"}).json()) == 1
    assert client.get("/v1/utterances", params={"q": "zzz"}).json() == []
    assert client.get(f"/v1/utterances/{identifier}/audio").status_code == 200
    assert client.delete(f"/v1/utterances/{identifier}").status_code == 204
    assert client.get(f"/v1/utterances/{identifier}").status_code == 404
    assert client.get("/v1/stats").json()["total"] == 0


def test_export_listing_and_manifest(client):
    identifier = _upload(client).json()["id"]
    client.post(f"/v1/utterances/{identifier}/process")
    client.patch(f"/v1/utterances/{identifier}/review", json={"decision": "passed"})
    client.post("/v1/datasets/exports", json={"version": "v1"})
    assert client.get("/v1/datasets/exports").json()[0]["version"] == "v1"
    assert client.get("/v1/datasets/exports/v1/manifest").status_code == 200
    assert client.get("/v1/datasets/exports/nope/manifest").status_code == 404
