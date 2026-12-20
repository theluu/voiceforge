import json
import sys
from pathlib import Path

import typer

from voiceforge.config import settings
from voiceforge.db import Recording, SessionLocal, Utterance, init_db
from voiceforge.pipeline import export_dataset, process_utterance

app = typer.Typer(help="VoiceForge data-pipeline CLI")


@app.command()
def init() -> None:
    settings.create_directories()
    init_db()
    typer.echo("VoiceForge storage and database initialized")


@app.command()
def process(identifier: str) -> None:
    with SessionLocal() as db:
        row = db.get(Utterance, identifier)
        if not row:
            raise typer.BadParameter("Unknown utterance ID")
        typer.echo(json.dumps(process_utterance(db, row).qc, indent=2))


@app.command("export")
def export_command(
    version: str,
    train_ratio: float = 0.8,
    validation_ratio: float = 0.1,
) -> None:
    with SessionLocal() as db:
        result = export_dataset(db, version, train_ratio, validation_ratio)
        typer.echo(json.dumps(result, indent=2))


@app.command()
def segment(identifier: str) -> None:
    """Cut a long recording into clips, or continue after a failure."""
    from voiceforge.segment import segment_recording

    with SessionLocal() as db:
        row = db.get(Recording, identifier)
        if not row:
            raise typer.BadParameter("Unknown recording ID")
        segment_recording(db, row)
        typer.echo(json.dumps({"status": row.status, "clips": row.clip_count, "error": row.error}))
        if row.status == "failed":
            raise typer.Exit(1)


@app.command()
def collect(sources: str, dry_run: bool = typer.Option(False, help="List decisions; download nothing")) -> None:
    """Collect openly licensed audio listed in a TOML file ("-" reads it from standard input)."""
    from voiceforge.collect import collect as run
    from voiceforge.collect import load_sources

    try:
        entries = load_sources(sys.stdin.read() if sources == "-" else Path(sources).read_text("utf-8"))
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc))
    settings.create_directories()
    init_db()
    with SessionLocal() as db:
        report = run(db, entries, dry_run)
    for item in report["items"]:
        typer.echo(f"{item['result']:14} {item.get('filename', item['source'])}  {item['reason']}")
    typer.echo(json.dumps(report["results"], ensure_ascii=False))
    if report["results"].get("source_failed"):
        raise typer.Exit(1)


if __name__ == "__main__":
    app()

