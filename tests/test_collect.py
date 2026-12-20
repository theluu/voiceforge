import hashlib
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from sqlalchemy import select
from test_api import wav_bytes

from voiceforge import collect as module
from voiceforge.collect import Client, collect, license_problem, load_sources
from voiceforge.config import settings
from voiceforge.db import SessionLocal, Utterance

AUDIO = wav_bytes(1.0)


@pytest.mark.parametrize(
    ("name", "url", "problem"),
    [
        ("CC0", "http://creativecommons.org/publicdomain/zero/1.0/deed.en", None),
        ("CC BY-SA 4.0", "", None),
        ("", "https%3A%2F%2Fcreativecommons.org%2Flicenses%2Fby%2F4.0%2F", None),
        ("Public domain", "", None),
        ("CC BY-ND 4.0", "", "license_forbids_derivatives"),
        ("", "https://creativecommons.org/licenses/by-nc-nd/4.0/", "license_forbids_derivatives"),
        ("CC BY-NC 4.0", "", "license_noncommercial"),
        ("All rights reserved", "", "license_unknown"),
        ("", "", "license_unknown"),
    ],
)
def test_license_policy(name, url, problem):
    assert license_problem(name, url) == problem


def test_noncommercial_needs_an_explicit_choice():
    assert license_problem("CC BY-NC 4.0", "", allow_noncommercial=True) is None
    assert license_problem("CC BY-NC-ND 4.0", "", allow_noncommercial=True)


class Handler(BaseHTTPRequestHandler):
    seen: list

    def do_GET(self):
        self.seen.append((self.path, self.headers.get("Range")))
        count = sum(path == self.path for path, _ in self.seen)
        if self.path == "/robots.txt":
            return self.reply(b"User-agent: *\nDisallow: /private/")
        if self.path == "/busy.wav" and count == 1:
            return self.reply(b"", 503)
        if self.path == "/limited.wav":
            return self.reply(b"", 429, retry_after="600")
        if self.path == "/page.wav":
            return self.reply(b"<html>", kind="text/html")
        if self.path == "/cut.wav" and count == 1:  # announce everything, send half, hang up
            return self.reply(AUDIO[: len(AUDIO) // 2], length=len(AUDIO))
        if self.path == "/cut.wav":
            start = int(self.headers["Range"].removeprefix("bytes=").rstrip("-"))
            return self.reply(AUDIO[start:], 206)
        if self.path == "/missing.wav":
            return self.reply(b"", 404)
        self.reply(AUDIO + self.path.encode())

    def reply(self, body, code=200, kind="audio/wav", length=None, retry_after=None):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(length or len(body)))
        self.send_header("ETag", '"v1"')
        if retry_after:
            self.send_header("Retry-After", retry_after)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_):
        pass


@pytest.fixture
def site():
    Handler.seen = []
    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def source(*urls, **extra):
    return {
        "name": "test",
        "kind": "urls",
        "urls": list(urls),
        "license": "CC BY 4.0",
        "license_evidence": "https://example.org/licence",
        "speaker_id": "reader",
        **extra,
    }


def run(sources, **options):
    settings.create_directories()
    with SessionLocal() as db:
        return collect(db, sources, client=Client(delay=0), **options)


def test_collect_records_provenance_and_does_not_repeat(site):
    first = run([source(f"{site}/a.wav")])
    assert first["results"] == {"collected": 1}
    with SessionLocal() as db:
        row = db.scalar(select(Utterance))
    assert row.source_ref == f"{site}/a.wav" and row.source_type == "licensed_online"
    assert row.license_name == "CC BY 4.0 https://example.org/licence"
    assert row.status == "qc_pending" and row.approved_text is None
    before = len(Handler.seen)
    assert run([source(f"{site}/a.wav")])["reasons"] == {"already_collected": 1}
    assert len(Handler.seen) == before
    assert [r["results"] for r in module.list_collections()] == [{"skipped": 1}, {"collected": 1}]


def test_one_bad_item_does_not_stop_the_run(site):
    names = ("missing.wav", "page.wav", "private/x.wav", "notes.txt", "busy.wav")
    report = run([source(*[f"{site}/{n}" for n in names])])
    assert [i["result"] for i in report["items"]] == ["failed", "failed", "rejected", "rejected", "collected"]
    assert report["reasons"] == {"robots_txt": 1, "unsupported_format": 1}
    assert not list((settings.data_root / "raw").glob("*.txt"))


def test_long_rate_limit_stops_the_source_at_once(site):
    report = run([source(f"{site}/a.wav", f"{site}/limited.wav", f"{site}/b.wav")])
    assert report["results"] == {"collected": 1, "source_failed": 1}
    assert "600" in report["items"][-1]["reason"]
    paths = [path for path, _ in Handler.seen]
    assert paths.count("/limited.wav") == 1 and "/b.wav" not in paths


def test_refused_licence_is_never_downloaded(site):
    report = run([source(f"{site}/a.wav", license="CC BY-ND 4.0")])
    assert report["reasons"] == {"license_forbids_derivatives": 1} and Handler.seen == []


def test_limit_and_dry_run(site):
    urls = [f"{site}/{n}.wav" for n in "abc"]
    assert run([source(*urls)], dry_run=True)["results"] == {"would_collect": 3}
    assert not (settings.data_root / "collections").exists()
    assert run([source(*urls, limit=2)])["results"] == {"collected": 2}


def test_interrupted_download_resumes(site, tmp_path):
    path = Client(delay=0).download(f"{site}/cut.wav", tmp_path, 10**7)
    assert path.read_bytes() == AUDIO
    assert [r for p, r in Handler.seen if p == "/cut.wav"] == [None, f"bytes={len(AUDIO) // 2}-"]


def test_oversized_download_is_rejected(site, monkeypatch):
    monkeypatch.setattr(settings, "max_upload_mb", 0)
    assert run([source(f"{site}/a.wav")])["items"][0]["reason"] == "too_large"


class FakeCommons:
    """Two pages of API results, served without the network."""

    def __init__(self, sha1):
        self.sha1 = sha1

    def json(self, url, params):
        name = "b" if "gcmcontinue" in params else "a"
        info = {
            "url": f"https://upload.example/{name}.wav",
            "descriptionurl": f"https://commons.example/{name}",
            "sha1": self.sha1,
            "extmetadata": {
                "LicenseShortName": {"value": "CC0"},
                "LicenseUrl": {"value": "http://creativecommons.org/publicdomain/zero/1.0/"},
                "Artist": {"value": "<b>Someone</b>"},
            },
        }
        title = f"File:LL-Q9199 (vie)-Jessica Nguyen (Pamputt)-anh {name}.wav"
        page = {"query": {"pages": {name: {"pageid": 1, "title": title, "imageinfo": [info]}}}}
        return page if name == "b" else {**page, "continue": {"gcmcontinue": "x"}}

    def download(self, url, folder, max_bytes):
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "x.part"
        path.write_bytes(AUDIO + url.encode())
        return path


def commons(sha1):
    entry = {"name": "ll", "kind": "commons_category", "category": "Category:X"}
    settings.create_directories()
    with SessionLocal() as db:
        report = collect(db, [entry], client=FakeCommons(sha1))
        return report, db.scalars(select(Utterance).order_by(Utterance.source_ref)).all()


def test_commons_gives_text_speaker_and_licence():
    report, rows = commons(None)
    assert report["results"] == {"collected": 2}
    assert [r.reference_text for r in rows] == ["anh a", "anh b"]
    assert {r.speaker_id for r in rows} == {"Jessica Nguyen (Pamputt)"}
    assert len({r.session_id for r in rows}) == 1  # one voice stays in one split


def test_corrupted_download_is_not_stored():
    report, rows = commons(hashlib.sha1(b"other").hexdigest())
    assert report["results"] == {"failed": 2} and rows == []


@pytest.mark.parametrize(
    "text",
    [
        "",
        '[[source]]\nname="x"\nkind="ftp"',
        '[[source]]\nname="x"\nkind="urls"\nurls=["http://a/b.wav"]\nspeaker_id="s"\nlicense="CC0"',
        '[[source]]\nname="x"\nkind="commons_category"\ncategory="Category:X"\nmode="full"',
    ],
)
def test_invalid_source_files_are_refused(text):
    with pytest.raises(ValueError):
        load_sources(text)


def test_example_source_file_is_valid():
    with open("sources.example.toml", encoding="utf-8") as stream:
        assert load_sources(stream.read())
