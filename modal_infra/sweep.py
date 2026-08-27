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
from pathlib import Path
from typing import Any

import yaml

from .config import RunConfig, load

Axis = list[dict[str, Any]]

# Arms are all submitted at once. That is fine for GPUs, but twelve simultaneous
# runs once contaminated the wall-clock numbers badly enough that the spread
# WITHIN a condition (295/287/154 upd/h) exceeded the spread between conditions,
# so preflight warns above this many. It is a warning about how to READ a wide
# sweep, not a reason to serialise one.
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


def preflight(paths: list[Path]) -> list[RunConfig]:
    """Every arm is submitted at once, so peak is the whole sweep."""
    cfgs = [load(p) for p in paths]
    gpus = sum(c.resources.total_gpus for c in cfgs)
    evals = sum((c.train.updates // c.eval.every_steps)
                if c.eval.enabled and c.eval.every_steps else 0 for c in cfgs)
    print(f"\n{len(cfgs)} arm(s), all launched at once:")
    print(f"  peak training GPUs   {gpus}  ({len(cfgs)} x {cfgs[0].resources.total_gpus})")
    print(f"  eval GPUs, fanning out as checkpoints land, up to {evals} more")
    longest = max(c.train.updates for c in cfgs)
    print(f"  longest arm {longest} updates; at ~284 upd/h that is ~{longest / 284:.1f}h "
          f"({'fits' if longest / 284 < 24 else 'EXCEEDS'} Modal's 24h timeout)")
    if len(cfgs) > CONTENDED_ARMS:
        print(f"  NOTE: >{CONTENDED_ARMS} concurrent arms contaminated wall-clock "
              f"measurements before -- the spread within a condition exceeded the "
              f"spread between conditions. Harmless for stability or accuracy "
              f"questions; do not read throughput off a sweep this wide.")
    _refuse_name_collisions(cfgs)
    return cfgs


def _refuse_name_collisions(cfgs: list[RunConfig]) -> None:
    """A new sweep must not reuse a run name that already has checkpoints.

    The run name IS the directory on the volume, and base.yaml ships
    `resume: auto`, so an arm named after an existing run RESUMES it -- loading
    another experiment's weights and optimizer state and continuing under this
    sweep's config. The result looks like data.

    launch.py already prints a note when this happens, which is right for a
    deliberate relaunch of one preempted run and useless for a sweep: 4 of the
    18 arms in the first draft of dppo_tv_lambda_sweep collided with main-5k
    (lam0-s1, lam0-s2, lam1e4-s1, lam1e4-s2), and the note would have scrolled
    past in a list of 18 launch lines. For a sweep it is an error.
    """
    from . import runs as runs_mod

    try:
        existing = {r.name: r for r in runs_mod.list_runs()}
    except Exception as e:                  # never block a launch on a listing
        print(f"  (could not check the volume for name collisions: {e})")
        return
    hits = [(c.name, existing[c.name].last_step)
            for c in cfgs if c.name in existing and existing[c.name].steps]
    if hits:
        lines = "\n".join(f"    {n}  (has checkpoints, latest step {s})"
                           for n, s in hits)
        raise SystemExit(
            f"\n{len(hits)} arm name(s) already exist on the volume WITH "
            f"checkpoints:\n{lines}\n\n"
            f"  base.yaml sets resume: auto, so launching these would resume "
            f"those runs\n  rather than start new ones -- loading another "
            f"experiment's weights and\n  continuing under this sweep's "
            f"config.\n\n"
            f"  Rename the arms (prefix the _label values in sweep.py), or "
            f"delete the old\n  runs from the volume first.")


def launch(paths: list[Path], root: Path) -> None:
    """Submit every arm at once.

    train_many prepares and uploads the datasets ONCE for the whole set before
    spawning anything, so this is both simpler and cheaper than launching arms
    one at a time.
    """
    from . import launch as launcher

    launcher.train_many([load(p) for p in paths], root=root)


def _snapshot_base(sweep_dir: Path, base_config: Path) -> None:
    """Copy the base config into the sweep directory, stamped with its commit.

    The arms are standalone, so the base is already inlined 18 times over -- but
    reading "what was base when this sweep ran" then means diffing arm configs
    against each other to subtract the sweep axes. One file answers it directly.

    Skipped when the sweep already PINS its base by pointing BASE_CONFIG at a
    copy inside its own directory -- snapshotting a file onto itself just adds a
    second copy, and the "nothing reads this file" banner would then be a lie.

    Written every time the sweep script runs, so it tracks base.yaml until the
    arms are launched and then stops being a moving target.
    """
    import subprocess

    if base_config.resolve().parent == sweep_dir.resolve():
        return

    try:
        sha = subprocess.run(
            ["git", "log", "-1", "--format=%h %ad", "--date=short", "--",
             str(base_config)],
            capture_output=True, text=True, timeout=30, cwd=base_config.parent,
        ).stdout.strip() or "uncommitted"
    except Exception:
        sha = "unknown"
    banner = (
        f"# SNAPSHOT of {base_config.name} as of commit {sha}.\n"
        f"# Provenance only -- nothing reads this file. The arms in this\n"
        f"# directory are standalone and already inline it; editing this copy\n"
        f"# changes nothing. To change the sweep, edit sweep.py and re-run it.\n"
    )
    (sweep_dir / "base.snapshot.yaml").write_text(banner + base_config.read_text())


def main(sweep_dir: Path, base_config: Path, axes: list[Axis],
         root: Path, header: str = "", standalone: bool = False) -> None:
    ap = argparse.ArgumentParser(description=f"sweep: {sweep_dir.name}")
    ap.add_argument("--dry-run", action="store_true",
                    help="write the arm configs and print the plan, launch nothing")
    a = ap.parse_args()

    paths = write_arms(sweep_dir, base_config, axes, header, standalone)
    _snapshot_base(sweep_dir, base_config)
    print(f"sweep '{sweep_dir.name}': {len(paths)} arm(s)")
    for p in paths:
        print(f"  {p.parent.name}")
    preflight(paths)
    if a.dry_run:
        print("\n(dry run: configs written, nothing launched)")
        print(f"launch later with: python {sweep_dir}/sweep.py")
        return
    launch(paths, root=root)
