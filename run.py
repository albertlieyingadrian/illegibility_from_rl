#!/usr/bin/env python3
"""Entrypoint for everything: `python run.py <command> ...`

    python run.py train configs/lam1e4.yaml
    python run.py train configs/base.yaml --set actor.lr=2e-6 --name lr2e6
    python run.py train configs/base.yaml --dry-run        # print the verl command
    python run.py sweep configs/base.yaml --grid reward.terms.0.coeff=0,1e-4,1.5e-4
    python run.py stop lam0-s1                             # cancel a running arm
    python run.py sync runs/fix-5k                         # results -> local run dirs

`--set` and `--grid` take dotted paths into the YAML (so the async block is
`async.staleness_threshold`) and parse values with YAML rules, i.e. `1e-4` is a
float and `true` is a bool.
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from modal_infra import config, verl_args  # noqa: E402

CONFIGS = ROOT / "modal_infra" / "configs"


def _resolve_config_path(arg: str) -> Path:
    """A file, a run directory holding config.yaml, or a bare name under
    modal_infra/configs/.

        run.py train runs/cispo-eps5           -> runs/cispo-eps5/config.yaml
        run.py train runs/cispo-eps5/config.yaml
        run.py train base                      -> modal_infra/configs/base.yaml
    """
    p = Path(arg)
    if p.is_dir():
        cand = p / "config.yaml"
        if cand.exists():
            return cand
        raise SystemExit(f"{p} has no config.yaml")
    if p.exists():
        return p
    for cand in (CONFIGS / arg, CONFIGS / f"{arg}.yaml", ROOT / "runs" / arg / "config.yaml"):
        if cand.exists():
            return cand
    raise SystemExit(f"no such config: {arg} (looked in {CONFIGS} and runs/)")


# Leaf names that say nothing about which axis is being swept, so the run name
# uses the segment above them instead: reward.terms.length.coeff -> "length".
_GENERIC_LEAVES = {"coeff", "value", "enabled", "path"}


def _axis_label(dotted: str) -> str:
    parts = dotted.split(".")
    if len(parts) > 1 and parts[-1] in _GENERIC_LEAVES:
        return parts[-2]
    return parts[-1]


def _sanitize(value: str) -> str:
    """Run names become volume directory names, so keep them boring."""
    return "".join(c if (c.isalnum() or c in "._-") else "_" for c in value)


def _parse_sets(pairs: list[str]) -> dict[str, str]:
    out = {}
    for pair in pairs:
        if "=" not in pair:
            raise SystemExit(f"--set expects key=value, got {pair!r}")
        k, v = pair.split("=", 1)
        out[k] = v
    return out


def cmd_train(args: argparse.Namespace) -> None:
    path = _resolve_config_path(args.config)
    overrides = _parse_sets(args.set)
    if args.name:
        overrides["name"] = args.name
    cfg = config.load(path, overrides)

    if args.dry_run:
        print(f"# config: {path}")
        print(f"# run name: {cfg.name}\n")
        print("# --- resolved config ---")
        print(config.dump(cfg))
        print("# --- verl command ---")
        print(verl_args.as_command(verl_args.build(cfg, cfg.name, "<DATA_DIR>")))
        return

    from modal_infra import launch  # lazy: keeps --dry-run modal-free
    launch.train(cfg, root=ROOT, detach=not args.no_detach)


def cmd_sweep(args: argparse.Namespace) -> None:
    path = _resolve_config_path(args.config)
    axes = []
    for spec in args.grid:
        if "=" not in spec:
            raise SystemExit(f"--grid expects key=v1,v2,..., got {spec!r}")
        key, values = spec.split("=", 1)
        axes.append([(key, v) for v in values.split(",")])

    base = _parse_sets(args.set)
    cfgs = []
    for combo in itertools.product(*axes):
        overrides = dict(base)
        overrides.update(dict(combo))
        stem = args.name or path.stem
        suffix = "-".join(f"{_axis_label(k)}{_sanitize(v)}" for k, v in combo)
        overrides["name"] = f"{stem}-{suffix}"
        cfgs.append(config.load(path, overrides))

    print(f"{len(cfgs)} arms:")
    for c in cfgs:
        print(f"  {c.name}")
    if args.dry_run:
        return

    from modal_infra import launch
    launch.train_many(cfgs, root=ROOT, detach=not args.no_detach)


def cmd_infer(args: argparse.Namespace) -> None:
    import json

    from modal_infra import infer, launch

    if args.prompt:
        prompts = [args.prompt]
    elif args.prompts:
        rows = [json.loads(l) for l in Path(args.prompts).read_text().splitlines() if l.strip()]
        prompts = [r["messages"] if "messages" in r else r["prompt"] for r in rows]
    else:
        raise SystemExit("pass --prompt or --prompts")

    if not args.no_deploy:
        launch.deploy()
    results = infer.generate(
        args.model, prompts, max_tokens=args.max_tokens,
        temperature=args.temperature, n=args.n, cache=not args.no_cache,
        gpu=args.gpu)

    if args.out:
        with open(args.out, "w") as f:
            for r in results:
                f.write(json.dumps(r) + "\n")
        print(f"wrote {len(results)} results to {args.out}")
    else:
        for r in results:
            for o in r["outputs"]:
                print(f"--- [{o['finish_reason']}, {o['n_tokens']} tokens] ---")
                print(o["text"])


def cmd_clean(args: argparse.Namespace) -> None:
    """Reclaim optimizer state once a run is over.

    The in-run janitor keeps `train.keep_optimizer_states` of them so the run
    can resume or roll back. Once it is finished none of that is needed, and
    it is 13.8GB per checkpoint for a 1.7B actor. Weights are never touched --
    they are the record every eval and legibility pass reads.
    """
    from modal_infra import launch
    launch.clean_optimizer_states(args.run, keep=args.keep, dry_run=args.dry_run)


def cmd_list(args: argparse.Namespace) -> None:
    from modal_infra import runs

    infos = runs.list_runs()
    if not infos:
        print("no runs on the volume yet")
        return
    print(f"{'run':<32}{'ckpts':>22}{'log lines':>11}")
    for r in infos:
        ck = f"{len(r.steps)} (last {r.last_step})" if r.steps else "-"
        print(f"{r.name:<32}{ck:>22}{r.log_lines:>11}")


def cmd_sync(args: argparse.Namespace) -> None:
    import sys as _sys

    from modal_infra.scripts import sync_results

    argv = _sys.argv
    _sys.argv = ["sync_results", *args.sweep] + (["--full"] if args.full else [])
    try:
        sync_results.main()
    finally:
        _sys.argv = argv


def cmd_stop(args: argparse.Namespace) -> None:
    from modal_infra import launch

    launch.stop(args.run)


def cmd_logs(args: argparse.Namespace) -> None:
    from modal_infra import runs

    if args.follow:
        runs.follow(args.run, tail=args.tail, current_attempt=not args.all_attempts)
        return
    lines = runs.log_text(args.run, current_attempt=not args.all_attempts).splitlines()
    for line in (lines if args.tail <= 0 else lines[-args.tail:]):
        print(line)


def main() -> None:
    ap = argparse.ArgumentParser(prog="run.py", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    def add_common(p):
        p.add_argument("config", help="path, or a name under modal_infra/configs/")
        p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                       help="dotted override into the YAML; repeatable")
        p.add_argument("--name", help="run name (sweeps append the varied axis)")
        p.add_argument("--dry-run", action="store_true",
                       help="resolve and print, launch nothing")
        p.add_argument("--no-detach", action="store_true",
                       help="stream logs and die with the client")

    p = sub.add_parser("train", help="launch one run")
    add_common(p)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("sweep", help="launch the cross product of --grid axes")
    add_common(p)
    p.add_argument("--grid", action="append", default=[], required=True,
                   metavar="KEY=V1,V2", help="swept axis; repeatable")
    p.set_defaults(func=cmd_sweep)

    p = sub.add_parser("list", help="runs on the volume")
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("clean", help="delete optimizer shards from a finished run")
    p.add_argument("run")
    p.add_argument("--keep", type=int, default=0,
                   help="keep optimizer state on the N newest checkpoints (0 = none)")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_clean)

    p = sub.add_parser("sync", help="pull a sweep's results off the volume")
    p.add_argument("sweep", nargs="+", help="e.g. runs/fix-5k")
    p.add_argument("--full", action="store_true",
                   help="also mirror every eval completion, gzipped "
                        "(~14MB per eval point; the default is a stratified sample)")
    p.set_defaults(func=cmd_sync)

    p = sub.add_parser("stop", help="cancel a running run by name")
    p.add_argument("run")
    p.set_defaults(func=cmd_stop)

    p = sub.add_parser("logs", help="print or follow a run's training log")
    p.add_argument("run")
    p.add_argument("--tail", type=int, default=60, help="0 for the whole log")
    p.add_argument("--follow", "-f", action="store_true")
    p.add_argument("--all-attempts", action="store_true",
                   help="include earlier attempts (the log is appended across "
                        "container restarts and relaunches)")
    p.set_defaults(func=cmd_logs)

    p = sub.add_parser("infer", help="generate from any checkpoint")
    p.add_argument("--model", required=True,
                   help="<run>:<step>, <run>:latest, a HuggingFace id, or a path")
    p.add_argument("--prompt", help="a single prompt string")
    p.add_argument("--prompts", help="JSONL with a 'messages' or 'prompt' field")
    p.add_argument("--out", help="write results as JSONL")
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("-n", type=int, default=1, help="completions per prompt")
    p.add_argument("--gpu", default="H200:1")
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--no-deploy", action="store_true",
                   help="skip the redeploy (use the currently deployed code)")
    p.set_defaults(func=cmd_infer)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
