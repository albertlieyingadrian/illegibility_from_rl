"""Read runs off the volume from the client: list them, tail their logs.

Training writes verl's console to `runs/<name>/train.log` precisely so it can
be read from outside while the run is going, without attaching to the container
or keeping a client alive.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass

VOLUME_NAME = "illegibility"

# Written by train.py at the start of every attempt, so a relaunch's output is
# distinguishable from the stale traceback above it in an appended log.
RUN_BANNER = "===== RUN START "


def _volume():
    import modal
    return modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def _ls(vol, path: str) -> list[str]:
    try:
        return [e.path for e in vol.listdir(path)]
    except Exception:
        return []


def _read(vol, path: str) -> bytes:
    try:
        return b"".join(vol.read_file(path))
    except Exception:
        return b""


@dataclass
class RunInfo:
    name: str
    steps: list[int]
    log_lines: int
    has_config: bool

    @property
    def last_step(self) -> int | None:
        return max(self.steps) if self.steps else None


def list_runs() -> list[RunInfo]:
    vol = _volume()
    out = []
    for path in sorted(_ls(vol, "runs")):
        name = path.rsplit("/", 1)[-1]
        entries = _ls(vol, f"runs/{name}")
        steps = sorted(
            int(e.rsplit("_", 1)[1]) for e in entries
            if "/global_step_" in e and e.rsplit("_", 1)[1].isdigit())
        log = _read(vol, f"runs/{name}/train.log")
        out.append(RunInfo(name=name, steps=steps,
                           log_lines=log.count(b"\n"),
                           has_config=any(e.endswith("config.yaml") for e in entries)))
    return out


def log_text(run_name: str, current_attempt: bool = True) -> str:
    """The run's log. By default only the most recent attempt, since the file is
    appended across container restarts and relaunches."""
    text = _read(_volume(), f"runs/{run_name}/train.log").decode(errors="replace")
    if current_attempt and RUN_BANNER in text:
        return RUN_BANNER + text.rsplit(RUN_BANNER, 1)[1]
    return text


def follow(run_name: str, tail: int = 40, interval: float = 20.0,
           current_attempt: bool = True) -> None:
    """Print the tail, then new lines as they land. Ctrl-C to stop; the run is
    unaffected -- this only reads the volume."""
    text = log_text(run_name, current_attempt)
    lines = text.splitlines()
    for line in lines[-tail:]:
        print(line)
    seen = len(lines)
    try:
        while True:
            time.sleep(interval)
            lines = log_text(run_name, current_attempt).splitlines()
            for line in lines[seen:]:
                print(line)
            seen = max(seen, len(lines))
    except KeyboardInterrupt:
        print("\n[follow] stopped (the run keeps going)")


def summary(run_name: str) -> dict:
    vol = _volume()
    meta = _read(vol, f"runs/{run_name}/meta.json")
    return json.loads(meta) if meta else {}
