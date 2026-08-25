"""Sweep engine: cartesian product of config overrides -> one run dir per arm.

Copy `runs/TEMPLATE-sweep.py` into a new directory under `runs/`, edit
`SWEEP_AXES`, and run it. Each combination gets

    runs/<sweep>/<arm>/config.yaml

a real `extends:`-based config that `run.py train runs/<sweep>/<arm>` can be
pointed at later to reproduce that exact arm.

That persistence is the point, and the difference from `run.py sweep --grid`:

  * --grid builds configs in memory, so the only record of an arm is the copy
    written to the volume by the run itself. Delete the volume and the arm is
    gone; the local tree never knew about it.
  * --grid takes one dotted key per axis, so it cannot move two keys TOGETHER.
    Half the arms in this project needed that -- dppo_tv is loss_mode plus
    clip_ratio_low plus clip_ratio_high plus clip_ratio_c, and a cartesian
    product over those four independently is 16 arms of which 15 are nonsense.

An axis here is a list of dicts. Each dict is one arm's worth of overrides, so
coupled keys travel together. `_label` names the arm and is stripped before the
config is written.
"""

from __future__ import annotations

import argparse
import io
import itertools
import os
import time
from pathlib import Path
from typing import Any

import yaml

from .config import RunConfig, load

Axis = list[dict[str, Any]]

# One arm is one 8-GPU container. Concurrency is not free even when it fits:
# twelve simultaneous runs contaminated the wall-clock numbers in the fix study
# badly enough that the spread WITHIN a condition (295/287/154 upd/h) exceeded
# the spread between conditions. Anything measuring speed wants --max-parallel.
CONTENDED_ARMS = 6


def _nest(dotted: dict[str, Any], base: Path | None = None) -> dict:
    """{'actor.lr': 1e-6} -> {'actor': {'lr': 1e-6}}, so the written config is
    readable YAML rather than a flat list of paths.

    Some paths traverse a LIST -- `reward.terms.length.coeff` addresses the term
    named "length", which is how lambda gets swept and therefore the single most
    likely override in this project. Naive nesting would put a dict where the
    schema wants a list and fail validation, so when `base` is given, any key
    whose path crosses a list is applied to a copy of the merged base using
    config's own `_set_dotted` (which knows how to index a list by its `name`
    field) and the whole containing section is emitted instead.
    """
    from . import config as _config

    merged = _config._load_raw(base) if base is not None else {}
    out: dict = {}
    for key, value in dotted.items():
        parts = key.split(".")
        # Does this path cross a list in the merged config?
        node, crosses = merged, False
        for part in parts[:-1]:
            if isinstance(node, list):
                crosses = True
                break
            if not isinstance(node, dict) or part not in node:
                node = None
                break
            node = node[part]
        if isinstance(node, list):
            crosses = True
        if crosses:
            _config._set_dotted(merged, key, value)
            out[parts[0]] = merged[parts[0]]
            continue
        cur = out
        for part in parts[:-1]:
            nxt = cur.get(part)
            if not isinstance(nxt, dict):
                nxt = {}
                cur[part] = nxt
            cur = nxt
        cur[parts[-1]] = value
    return out


def expand(axes: list[Axis]) -> list[tuple[str, dict[str, Any]]]:
    """Cartesian product -> [(arm_name, dotted overrides)].

    A single-element axis acts as a global override applied to every arm, which
    is how you pin a horizon or a seed across a whole sweep.
    """
    arms: list[tuple[str, dict[str, Any]]] = []
    seen: set[str] = set()
    for i, combo in enumerate(itertools.product(*axes)):
        overrides: dict[str, Any] = {}
        labels: list[str] = []
        for d in combo:
            for k, v in d.items():
                if k == "_label":
                    if v:
                        labels.append(str(v))
                else:
                    overrides[k] = v
        name = "-".join(labels) or f"arm{i}"
        if name in seen:
            raise SystemExit(
                f"duplicate arm name {name!r}: two combinations produced the same "
                f"_label. Labels must distinguish every arm, or the second would "
                f"resume the first's checkpoints.")
        seen.add(name)
        arms.append((name, overrides))
    return arms


def _standalone_body(base_config: Path, overrides: dict[str, Any]) -> str:
    """Base config, fully expanded, with the overrides applied IN PLACE.

    Round-tripped through ruamel so base's comments survive -- the rationale is
    most of base.yaml's value, and a standalone config that dropped it would be
    a wall of unexplained numbers. yaml.dump would do exactly that.
    """
    try:
        from ruamel.yaml import YAML
    except ImportError:  # pragma: no cover - depends on the local env
        raise SystemExit(
            "standalone=True needs ruamel.yaml (it round-trips comments; PyYAML "
            "drops them). `uv pip install ruamel.yaml`, or set standalone=False "
            "to emit `extends:` configs instead.")
    from . import config as _config

    y = YAML()
    y.preserve_quotes = True
    y.width = 100
    data = y.load(base_config.read_text())
    for key, value in overrides.items():
        _config._set_dotted(data, key, value)
    buf = io.StringIO()
    y.dump(data, buf)
    return buf.getvalue()


def write_arms(sweep_dir: Path, base_config: Path, axes: list[Axis],
               header: str = "", standalone: bool = False) -> list[Path]:
    """Write runs/<sweep>/<arm>/config.yaml for every combination.

    standalone=False emits `extends: <base>` plus the arm's diff -- short, and
    it tracks later changes to base.
    standalone=True inlines the whole of base instead. Everything the arm does
    is then in one file and cannot drift, which is what you want for a long run
    whose result has to stay readable months later; the cost is that a fix to
    base has to be copied into each arm by hand.
    """
    paths = []
    for name, overrides in expand(axes):
        d = sweep_dir / name
        d.mkdir(parents=True, exist_ok=True)
        text = ""
        if header:
            text += "".join(f"# {line}\n" if line else "#\n"
                            for line in header.strip().splitlines()) + "#\n"
        text += (f"# Generated by {sweep_dir.name}/sweep.py -- edit that, not this.\n"
                 f"# Arm: {name}\n")
        if standalone:
            text += ("# Standalone: a full copy of "
                     f"{base_config.name} with this arm's overrides applied.\n"
                     "# It will NOT pick up later changes to that file.\n"
                     "#\n# Overrides: "
                     + ", ".join(f"{k}={v!r}" for k, v in overrides.items())
                     + "\n\n" + _standalone_body(base_config, overrides))
        else:
            # `extends:` resolves relative to the child file (config.py:527).
            rel = Path(os.path.relpath(base_config.resolve(), d.resolve()))
            body = yaml.dump(_nest(overrides, base_config),
                             default_flow_style=False, sort_keys=False)
            text += f"extends: {rel.as_posix()}\n\n{body}"
        (d / "config.yaml").write_text(text)
        paths.append(d / "config.yaml")
    return paths


def preflight(paths: list[Path], max_parallel: int) -> list[RunConfig]:
    cfgs = [load(p) for p in paths]
    concurrent = min(max_parallel, len(cfgs)) if max_parallel else len(cfgs)
    gpus = sum(c.resources.total_gpus for c in cfgs[:concurrent])
    evals = sum((c.train.updates // c.eval.every_steps) if c.eval.enabled and c.eval.every_steps
                else 0 for c in cfgs[:concurrent])
    print(f"\n{len(cfgs)} arm(s), {concurrent} at a time:")
    print(f"  peak training GPUs   {gpus}  ({concurrent} x {cfgs[0].resources.total_gpus})")
    print(f"  eval GPUs, fanning out as checkpoints land, up to {evals} more")
    longest = max(c.train.updates for c in cfgs)
    print(f"  longest arm {longest} updates; at ~284 upd/h that is ~{longest / 284:.1f}h "
          f"({'fits' if longest / 284 < 24 else 'EXCEEDS'} Modal's 24h timeout)")
    if concurrent > CONTENDED_ARMS:
        print(f"  NOTE: >{CONTENDED_ARMS} concurrent arms contaminated wall-clock "
              f"measurements before (spread within a condition exceeded the spread "
              f"between conditions). Fine for stability questions, not for speed ones.")
    return cfgs


POLL_S = 60


def _still_running(name: str, fc: Any) -> bool:
    """True only while the call has not reached a terminal state.

    ONLY a timeout means "not finished". A finished-with-error call re-raises
    the remote exception from get(), and an earlier version treated any
    exception as still-in-flight -- so the first arm to crash would have wedged
    the sweep forever, holding a slot that never frees. A failed arm is
    finished; the sweep should report it and move on.
    """
    try:
        fc.get(timeout=0)
        print(f"[sweep] {name} finished")
    except TimeoutError:
        return True
    except Exception as e:
        print(f"[sweep] {name} finished with {type(e).__name__}: {str(e)[:120]}")
    return False


def launch(paths: list[Path], root: Path, max_parallel: int = 0, delay: int = 0) -> None:
    """Submit arms, holding at most `max_parallel` in flight.

    Bounding needs polling because our launches are detached Modal calls that
    return immediately -- there is no local process per run to block on.
    """
    import modal

    from . import launch as launcher

    inflight: list[tuple[str, Any]] = []
    for i, p in enumerate(paths):
        while max_parallel and len(inflight) >= max_parallel:
            inflight = [x for x in inflight if _still_running(*x)]
            if len(inflight) >= max_parallel:
                time.sleep(POLL_S)
        if delay and i:
            time.sleep(delay)
        for name, cid in launcher.train(load(p), root=root):
            inflight.append((name, modal.FunctionCall.from_id(cid)))


def main(sweep_dir: Path, base_config: Path, axes: list[Axis],
         root: Path, header: str = "", standalone: bool = False) -> None:
    ap = argparse.ArgumentParser(description=f"sweep: {sweep_dir.name}")
    ap.add_argument("--dry-run", action="store_true",
                    help="write the arm configs and print the plan, launch nothing")
    ap.add_argument("--max-parallel", type=int, default=0,
                    help="hold at most N arms in flight, submitting the rest as "
                         "slots free (0 = submit everything at once). NOTE this "
                         "keeps THIS process alive for the whole sweep, polling "
                         "every 60s -- kill it and the unlaunched arms never go. "
                         "0 submits and exits, which is the robust mode.")
    ap.add_argument("--delay", type=int, default=0,
                    help="stagger submissions by N seconds; the dataset upload is "
                         "the only serial local cost, so 0 is usually right")
    a = ap.parse_args()

    paths = write_arms(sweep_dir, base_config, axes, header, standalone)
    print(f"sweep '{sweep_dir.name}': {len(paths)} arm(s)")
    for p in paths:
        print(f"  {p.parent.name}")
    cfgs = preflight(paths, a.max_parallel)
    if a.dry_run:
        print("\n(dry run: configs written, nothing launched)")
        print(f"launch later with: python {sweep_dir}/sweep.py")
        return
    launch(paths, root=root, max_parallel=a.max_parallel, delay=a.delay)
