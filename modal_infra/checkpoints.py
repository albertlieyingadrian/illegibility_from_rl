"""Resolve a model reference to something vLLM can load.

A ModelRef is one of:

    s26-lam0:1600      a saved checkpoint of a run on the volume
    s26-lam0:latest    its highest saved step
    Qwen/Qwen3-1.7B    a HuggingFace id
    /some/path         a directory in the container

verl saves FSDP shards (`model_world_size_2_rank_*.pt`), which vLLM cannot
load, so a checkpoint reference is merged to HuggingFace format via
`verl.model_merger` -- the supported path; do not hand-roll DTensor reassembly.
The merge is slow, so its output is cached on the volume at
`runs/<name>/hf/step_<N>` and reused by every later eval and inference call.

The merger writes the tokenizer alongside the weights, so a merged directory is
self-contained.
"""

from __future__ import annotations

import os
import re
import subprocess
import time
from dataclasses import dataclass

from . import paths

_STEP_DIR = re.compile(r"^global_step_(\d+)$")
LOCK_TIMEOUT_S = 3600


@dataclass(frozen=True)
class ModelRef:
    """Either a run checkpoint (run + step) or a plain model id/path."""

    run: str | None = None
    step: int | None = None
    model_id: str | None = None

    @property
    def is_checkpoint(self) -> bool:
        return self.run is not None

    def __str__(self) -> str:
        return f"{self.run}:{self.step}" if self.is_checkpoint else str(self.model_id)


def parse_ref(ref: str) -> ModelRef:
    """`run:step`, `run:latest`, `hf:<id>`, a path, or a bare HF id.

    A bare id like `Qwen/Qwen3-1.7B` has no colon and is unambiguous; `hf:` is
    only needed for the pathological case of a HF id containing one.
    """
    ref = ref.strip()
    if ref.startswith("hf:"):
        return ModelRef(model_id=ref[3:])
    if ref.startswith("/") or ref.startswith("."):
        return ModelRef(model_id=ref)
    if ":" in ref:
        run, _, step = ref.rpartition(":")
        if step == "latest":
            return ModelRef(run=run, step=None)
        if step.isdigit():
            return ModelRef(run=run, step=int(step))
        raise ValueError(
            f"bad model ref {ref!r}: expected '<run>:<step>', '<run>:latest', "
            f"'hf:<id>', a path, or a bare HuggingFace id")
    return ModelRef(model_id=ref)


def list_steps(run_name: str) -> list[int]:
    """Saved checkpoint steps for a run, ascending. Container-side."""
    d = paths.run_dir(run_name)
    if not os.path.isdir(d):
        return []
    out = []
    for name in os.listdir(d):
        m = _STEP_DIR.match(name)
        if m and os.path.isdir(os.path.join(d, name, "actor")):
            out.append(int(m.group(1)))
    return sorted(out)


def merge(run_name: str, step: int, force: bool = False) -> str:
    """FSDP shards -> HuggingFace weights, cached on the volume.

    Safe under concurrency: eval containers for different steps of the same run
    start at once, and a relaunched eval can collide with an in-flight merge.
    The lock is an atomic mkdir; `.done` is written last so a crashed merge
    leaves an incomplete directory that is visibly not done.
    """
    src = paths.checkpoint_dir(run_name, step)
    dst = paths.merged_dir(run_name, step)
    done = os.path.join(dst, ".done")

    if os.path.exists(done) and not force:
        return dst
    if not os.path.isdir(src):
        raise FileNotFoundError(f"no checkpoint at {src}")

    lock = dst + ".lock"
    try:
        os.makedirs(lock)
    except FileExistsError:
        deadline = time.time() + LOCK_TIMEOUT_S
        while time.time() < deadline:
            if os.path.exists(done):
                return dst
            time.sleep(10)
        raise TimeoutError(
            f"waited {LOCK_TIMEOUT_S}s for another container to merge {dst}; "
            f"if no merge is running, remove {lock}")

    try:
        os.makedirs(dst, exist_ok=True)
        subprocess.run(
            ["python", "-m", "verl.model_merger", "merge", "--backend", "fsdp",
             "--local_dir", src, "--target_dir", dst],
            check=True)
        with open(done, "w") as f:
            f.write(f"merged from {src}\n")
    finally:
        os.rmdir(lock)
    return dst


def resolve(ref: str | ModelRef, commit=None) -> str:
    """Container path or HF id that vLLM can be pointed at."""
    r = parse_ref(ref) if isinstance(ref, str) else ref
    if not r.is_checkpoint:
        return r.model_id

    step = r.step
    if step is None:
        steps = list_steps(r.run)
        if not steps:
            raise FileNotFoundError(f"run {r.run!r} has no saved checkpoints")
        step = steps[-1]
    path = merge(r.run, step)
    if commit is not None:
        commit()      # make the merged weights visible to other containers
    return path
