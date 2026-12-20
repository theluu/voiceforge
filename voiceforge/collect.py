"""Collect openly licensed speech from the sources listed in a TOML file.

Every item needs a licence that allows cutting and reuse. Items without one are refused and logged,
never downloaded. See sources.example.toml.
"""

import hashlib
import html
import http.client
import json
import re
import time
import tomllib
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
from collections import Counter
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from voiceforge.config import settings
from voiceforge.db import Recording, Utterance
from voiceforge.pipeline import (
    AUDIO_EXTENSIONS,
    DuplicateAudio,
    TooLarge,
    ingest,
    process_utterance,
)
from voiceforge.segment import segment_recording

AGENT = "VoiceForge/0.1 (speech dataset collector)"
COMMONS_API = "https://commons.wikimedia.org/w/api.php"
RETRY_STATUS = {408, 429, 500, 502, 503, 504}
ATTEMPTS = 4
MAX_WAIT_SEC = 60
# "LL-Q9199 (vie)-Speaker name-spoken words.wav"
LINGUA_LIBRE = re.compile(r"^LL-Q\d+ \(\w+\)-(?P<speaker>.+?)-(?P<text>.+)\.\w+$")


class RateLimited(Exception):
    """The server asked for a longer break than this run is willing to wait."""


@dataclass
class Item:
    url: str
    page: str  # where the licence can be checked; also the key that prevents collecting twice
    filename: str
    license_name: str
    license_url: str
    speaker: str
    text: str | None = None
    sha1: str | None = None


def license_problem(name: str, url: str, allow_noncommercial: bool = False) -> str | None:
    """Reason to refuse a licence, or None. Unknown licences are refused."""
    words = set(re.split(r"[^a-z0-9]+", urllib.parse.unquote(f"{name} {url}").lower()))
    if words & {"nd", "noderivs", "noderivatives"}:
        return "license_forbids_derivatives"  # cutting a recording makes a derivative
    if words & {"nc", "noncommercial"} and not allow_noncommercial:
        return "license_noncommercial"
    creative_commons = words & {"cc", "creativecommons"} and words & {"by", "zero"}
    if creative_commons or "cc0" in words or "publicdomain" in words or {"public", "domain"} <= words:
        return None
    return "license_unknown"


class Client:
    """HTTP with a pause between requests, retries, and resumable downloads."""

    def __init__(self, delay: float = 1.0, contact: str = ""):
        self.delay, self._last, self._robots = delay, 0.0, {}
        self.agent = f"{AGENT[:-1]}; {contact})" if contact else AGENT

    def _open(self, url: str, headers: dict | None = None):
        if urllib.parse.urlsplit(url).scheme not in ("http", "https"):
            raise ValueError("Only http and https sources are supported")
        for attempt in range(1, ATTEMPTS + 1):
            time.sleep(max(0.0, self._last + self.delay - time.monotonic()))
            self._last = time.monotonic()
            wait = self.delay * 2**attempt
            try:
                request = urllib.request.Request(url, headers={"User-Agent": self.agent, **(headers or {})})
                return urllib.request.urlopen(request, timeout=30)
            except urllib.error.HTTPError as exc:
                after = exc.headers.get("Retry-After", "")
                asked = int(after) if after.isdigit() else 0
                if exc.code == 429 and (asked > MAX_WAIT_SEC or attempt == ATTEMPTS):
                    raise RateLimited(f"rate_limited, retry after {asked} s") from exc
                if exc.code not in RETRY_STATUS or attempt == ATTEMPTS or asked > MAX_WAIT_SEC:
                    raise
                wait = max(wait, asked)
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                if attempt == ATTEMPTS:
                    raise
            time.sleep(min(wait, MAX_WAIT_SEC))

    def json(self, url: str, params: dict) -> dict:
        with self._open(f"{url}?{urllib.parse.urlencode(params)}") as response:
            return json.load(response)

    def allowed(self, url: str) -> bool:
        """Does the site's robots.txt allow this URL?"""
        parts = urllib.parse.urlsplit(url)
        root = f"{parts.scheme}://{parts.netloc}"
        if root not in self._robots:
            parser = urllib.robotparser.RobotFileParser()
            try:
                with self._open(f"{root}/robots.txt") as response:
                    parser.parse(response.read(512_000).decode("utf-8", "replace").splitlines())
            except urllib.error.HTTPError as exc:
                # 4xx means there are no rules; a server error leaves them unknown, so stay out
                parser.allow_all, parser.disallow_all = exc.code < 500, exc.code >= 500
            self._robots[root] = parser
        return self._robots[root].can_fetch(AGENT, url)

    def download(self, url: str, folder: Path, max_bytes: int) -> Path:
        """Download to folder, continuing a partial file when the server confirms it is unchanged."""
        folder.mkdir(parents=True, exist_ok=True)
        part = folder / f"{hashlib.sha256(url.encode()).hexdigest()}.part"
        tag = part.with_suffix(".etag")
        for attempt in range(1, ATTEMPTS + 1):
            headers = {}
            if part.exists() and tag.exists():
                headers = {"Range": f"bytes={part.stat().st_size}-", "If-Range": tag.read_text()}
            try:
                with self._open(url, headers) as response:
                    if response.headers.get_content_maintype() == "text":
                        raise ValueError("The server returned a web page instead of audio")
                    resumed = response.status == 206
                    size = part.stat().st_size if resumed else 0
                    expected = size + int(response.headers.get("Content-Length") or 0)
                    if expected > max_bytes:
                        raise TooLarge(f"{expected} bytes")
                    etag = response.headers.get("ETag", "")
                    if etag and not etag.startswith("W/"):
                        tag.write_text(etag)
                    else:
                        tag.unlink(missing_ok=True)
                    with part.open("ab" if resumed else "wb") as output:
                        while chunk := response.read(1 << 16):
                            size += len(chunk)
                            if size > max_bytes:
                                raise TooLarge(f"more than {max_bytes} bytes")
                            output.write(chunk)
                if size >= expected:  # the connection can close early without an error
                    tag.unlink(missing_ok=True)
                    return part
            except urllib.error.HTTPError as exc:
                if exc.code != 416:  # 416: the partial file does not match, start again
                    raise
                part.unlink(missing_ok=True)
            except (TimeoutError, ConnectionError, http.client.IncompleteRead):
                if attempt == ATTEMPTS:
                    raise
        raise ConnectionError("The download kept stopping early")


def _plain(markup: str) -> str:
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", markup)).split())


def commons_items(client: Client, source: dict) -> Iterator[Item]:
    """Audio files of a Wikimedia Commons category, with the licence stated on each file page."""
    params = {
        "action": "query",
        "format": "json",
        "generator": "categorymembers",
        "gcmtype": "file",
        "gcmlimit": 50,
        "gcmtitle": source["category"],
        "prop": "imageinfo",
        "iiprop": "url|sha1|mime|extmetadata",
        "iiextmetadatafilter": "LicenseShortName|LicenseUrl|Artist",
    }
    position: dict = {}
    while True:
        page = client.json(COMMONS_API, {**params, **position})
        for entry in page.get("query", {}).get("pages", {}).values():
            if not entry.get("imageinfo"):
                continue
            info = entry["imageinfo"][0]
            meta = {k: _plain(str(v.get("value", ""))) for k, v in info.get("extmetadata", {}).items()}
            filename = entry["title"].removeprefix("File:")
            spoken = LINGUA_LIBRE.match(filename)
            yield Item(
                url=info["url"],
                page=info["descriptionurl"],
                filename=filename,
                license_name=meta.get("LicenseShortName", ""),
                license_url=meta.get("LicenseUrl", ""),
                speaker=spoken["speaker"] if spoken else meta.get("Artist") or f"unknown-{entry['pageid']}",
                text=spoken["text"] if spoken else None,
                sha1=info.get("sha1"),
            )
        if "continue" not in page:
            return
        position = page["continue"]


def url_items(_: Client, source: dict) -> Iterator[Item]:
    """Direct links. The operator states the licence and the page that proves it."""
    for url in source["urls"]:
        yield Item(
            url=url,
            page=url,
            filename=urllib.parse.unquote(Path(urllib.parse.urlsplit(url).path).name),
            license_name=source["license"],
            license_url=source["license_evidence"],
            speaker=source["speaker_id"],
        )


KINDS = {
    "commons_category": (commons_items, {"category"}),
    "urls": (url_items, {"urls", "license", "license_evidence", "speaker_id"}),
}


def load_sources(text: str) -> list[dict]:
    sources = tomllib.loads(text).get("source", [])
    if not sources:
        raise ValueError("No [[source]] entries found")
    for source in sources:
        if source.get("kind") not in KINDS:
            raise ValueError(f"Unknown kind {source.get('kind')!r}; use one of: {', '.join(KINDS)}")
        missing = ({"name"} | KINDS[source["kind"]][1]) - {k for k, v in source.items() if v}
        if missing:
            raise ValueError(f"Source {source.get('name', '?')!r} is missing: {', '.join(sorted(missing))}")
        if source.get("mode", "clip") not in ("clip", "long"):
            raise ValueError("mode must be 'clip' (one sentence per file) or 'long' (cut automatically)")
    return sources


def _take(db: Session, client: Client, source: dict, item: Item, dry_run: bool) -> tuple[str, str]:
    """Handle one item and return (result, reason)."""
    if any(db.scalar(select(m.id).where(m.source_ref == item.page)) for m in (Utterance, Recording)):
        return "skipped", "already_collected"
    if Path(item.filename).suffix.lower() not in AUDIO_EXTENSIONS:
        return "rejected", "unsupported_format"
    problem = license_problem(
        item.license_name, item.license_url, source.get("allow_noncommercial", False)
    )
    if problem:
        return "rejected", problem
    if source["kind"] == "urls" and not client.allowed(item.url):
        return "rejected", "robots_txt"
    if dry_run:
        return "would_collect", ""

    long = source.get("mode", "clip") == "long"
    limit = settings.max_recording_mb if long else settings.max_upload_mb
    path = client.download(item.url, settings.data_root / "downloads", limit * 1024 * 1024)
    try:
        if item.sha1 and hashlib.sha1(path.read_bytes()).hexdigest() != item.sha1:
            return "failed", "checksum_mismatch"
        speaker = item.speaker[:100]
        fields = {
            "speaker_id": speaker,
            # one session per speaker and source keeps a voice inside a single split
            "session_id": f"{source['name'][:60]}-{hashlib.sha256(speaker.encode()).hexdigest()[:10]}",
            "locale": source.get("locale", "vi-VN"),
            "source_type": "licensed_online",
            "source_ref": item.page,
            "license_name": f"{item.license_name} {item.license_url}".strip()[:200],
        }
        if not long:
            fields["reference_text"] = item.text
        with path.open("rb") as stream:
            row = ingest(db, Recording if long else Utterance, stream, item.filename, limit, **fields)
    except DuplicateAudio:
        return "skipped", "duplicate_audio"
    finally:
        path.unlink(missing_ok=True)
    if not long:
        process_utterance(db, row)
        return "collected", ", ".join(row.qc.get("warnings", []))
    segment_recording(db, row)
    return "collected", row.error or f"{row.clip_count} clips"


def collect(db: Session, sources: list[dict], dry_run: bool = False, client: Client | None = None) -> dict:
    """Collect up to `limit` new items from each source and save a report of every decision."""
    started, log = datetime.now(UTC), []
    for source in sources:
        web = client or Client(float(source.get("delay_sec", 1.0)), source.get("contact", ""))
        wanted = int(source.get("limit", 50))
        try:
            for item in KINDS[source["kind"]][0](web, source):
                if wanted <= 0:
                    break
                try:
                    result, reason = _take(db, web, source, item, dry_run)
                except TooLarge:
                    result, reason = "rejected", "too_large"
                except (OSError, ValueError, http.client.HTTPException) as exc:  # one bad item must not stop the run
                    result, reason = "failed", f"{type(exc).__name__}: {exc}"[:200]
                wanted -= result in ("collected", "would_collect")
                log.append({"source": source["name"], "result": result, "reason": reason, **asdict(item)})
        except (RateLimited, OSError, ValueError, http.client.HTTPException) as exc:
            log.append({"source": source["name"], "result": "source_failed", "reason": str(exc)[:200]})
    report = {
        "started_at": started.isoformat(),
        "finished_at": datetime.now(UTC).isoformat(),
        "dry_run": dry_run,
        "results": dict(Counter(e["result"] for e in log)),
        "reasons": dict(Counter(e["reason"] for e in log if e["result"] in ("rejected", "skipped"))),
        "items": log,
    }
    if not dry_run:
        folder = settings.data_root / "collections"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{started:%Y%m%dT%H%M%S%f}.json"
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def list_collections(count: int = 10) -> list[dict]:
    """Latest reports without their item lists."""
    reports = []
    for path in sorted((settings.data_root / "collections").glob("*.json"), reverse=True)[:count]:
        report = json.loads(path.read_text(encoding="utf-8"))
        report.pop("items")
        reports.append({"id": path.stem, **report})
    return reports
