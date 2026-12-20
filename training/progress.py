"""Progress lines for notebooks that run in the background, where only the log is visible."""

import os
import subprocess
import time

NOISE = ("sherpa-onnx/csrc/features.cc", "in_sample_rate:", "output_sample_rate:")


def run(command: str, **env: str) -> None:
    """Run a shell command, show its output line by line and stop the notebook if it fails.

    The output must go through print(): old ipykernel versions read a child's output in blocks of
    1,000 bytes and stop showing anything once a block ends inside a multi-byte character.
    """
    print("$", command, flush=True)
    with subprocess.Popen(
        ["bash", "-o", "pipefail", "-c", command],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env={**os.environ, **env},
    ) as process:
        for raw in process.stdout:
            line = raw.decode("utf-8", "replace").rstrip()
            if line and not any(text in line for text in NOISE):
                print(line, flush=True)
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, command)


def step(number: int, total: int, title: str) -> None:
    print(f"\n━━━ [{number}/{total}] {title} ━━━ {time.strftime('%H:%M:%S')}", flush=True)


def bar(done: int, total: int, started: float, note: str = "", width: int = 20) -> None:
    """One line: filled bar, percentage, count and the time left at the average speed so far."""
    filled = width * done // total
    left = (time.time() - started) / max(done, 1) * (total - done) / 60
    remaining = f"{left / 60:.1f} giờ" if left >= 90 else f"{left:.0f} phút"
    line = f"{'█' * filled}{'░' * (width - filled)} {done * 100 // total:3d}% ({done}/{total}) còn {remaining}"
    print(f"{line} | {note}" if note else line, flush=True)
