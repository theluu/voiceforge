from voiceforge.speech import error_rates, normalize_vi


def test_vietnamese_normalization_and_error_rates():
    assert normalize_vi("  XIN CHÀO, Việt Nam! ") == "xin chào việt nam"
    assert error_rates("xin chào việt nam", "xin chào việt nam") == {"wer": 0.0, "cer": 0.0}
    rates = error_rates("xin chào việt nam", "xin chào nam")
    assert rates["wer"] == 0.25
    assert rates["cer"] > 0


def test_model_status_is_explicit(client):
    response = client.get("/v1/models")
    assert response.status_code == 200
    assert response.json()["asr"]["model"] == "hynt/Zipformer-30M-RNNT-6000h"
    assert response.json()["fine_tuned"] is False
    assert response.json()["tts"] == {
        "model": "pnnbao-ump/VieNeu-TTS-v3-Nano", "device": "cpu", "license": "Apache 2.0"
    }


def test_dataset_metrics_and_benchmark(client, monkeypatch):
    import io
    import wave

    from voiceforge import metrics

    def wav():
        t = io.BytesIO()
        with wave.open(t, "wb") as w:
            w.setnchannels(1), w.setsampwidth(2), w.setframerate(22050)
            w.writeframes(b"\x01\x01" * 22050)
        return t.getvalue()

    r = client.post(
        "/v1/utterances",
        files={"audio": ("a.wav", wav(), "audio/wav")},
        data={"speaker_id": "s", "session_id": "x", "source_type": "recorded",
              "source_ref": "c", "license_name": "l", "reference_text": "xin chào việt nam"},
    )
    uid = r.json()["id"]
    client.post(f"/v1/utterances/{uid}/process")
    client.patch(f"/v1/utterances/{uid}/review", json={"decision": "passed"})
    m = client.get("/v1/metrics").json()
    assert m["totals"]["passed"] == 1 and m["rates"]["acceptance_rate"] == 1.0
    assert m["rates"]["transcript_coverage"] == 1.0
    assert m["asr_agreement"]["evaluated"] == 0

    def fake_eval(text):
        return {"text": text, "audio_url": "/x", "audio_id": "i", "duration_sec": 2.0,
                "inference_sec": 1.0, "rtf": 0.5, "asr_text": text, "wer": 0.1, "cer": 0.05}

    monkeypatch.setattr(metrics, "evaluate_sentence", fake_eval)
    run = client.post("/v1/tts/benchmarks", json={"sentences": ["một", "hai"]}).json()
    assert run["summary"]["wer"]["mean"] == 0.1 and run["summary"]["rtf"]["mean"] == 0.5
    rated = client.patch(f"/v1/tts/benchmarks/{run['id']}/ratings", json={"ratings": {"0": 4, "1": 5}}).json()
    assert rated["summary"]["mos"]["mean"] == 4.5
    assert client.get("/v1/tts/benchmarks").json()[0]["id"] == run["id"]
    assert client.patch(f"/v1/tts/benchmarks/{run['id']}/ratings", json={"ratings": {"0": 9}}).status_code == 422
    assert client.get("/v1/tts/benchmarks/not-valid").status_code == 404


def test_vieneu_gets_the_original_text_and_other_voices_the_spoken_form(tmp_path, monkeypatch):
    import numpy as np

    from voiceforge import speech

    (tmp_path / "generated").mkdir()
    monkeypatch.setattr(speech.settings, "data_root", tmp_path)
    heard = []
    monkeypatch.setattr(speech, "_tts", lambda text, seed: (heard.append(text), (np.ones(2400, "float32"), 24_000))[1])
    for model in ("pnnbao-ump/VieNeu-TTS-v3-Nano", "csukuangfj/vits-piper-vi_VN-vais1000-medium"):
        monkeypatch.setattr(speech.settings, "tts_model", model)
        assert speech.synthesize("Lớp tôi có 35 học sinh.")["spoken_text"] == heard[-1]
    assert "35" in heard[0] and "ba mươi lăm" in heard[1]
