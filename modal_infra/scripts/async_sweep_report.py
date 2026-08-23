#!/usr/bin/env python3
"""Rank async/staleness arms on speed and on degradation.

    python modal_infra/scripts/async_sweep_report.py stale-k05 stale-k8 ...

Speed is reported as wall-clock to reach a fixed number of OPTIMIZER UPDATES,
which needs no length normalisation: every arm runs the same recipe from the
same base model, so "hours to update 240" is the quantity actually being
traded off. Reporting updates/hour off a late window instead would flatter
whichever arm had compressed its CoT the most by then.

Degradation is read from the held-out evals (500 problems x 4 samples,
SE ~0.02) plus the stability metrics that move before accuracy does:
entropy, grad_norm, ppo_kl, truncation.
"""
import argparse
import json
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from modal_infra import config  # noqa: E402

CACHE = "/tmp/sweepcache"
VOLUME = "illegibility"

# One `step:` line per COLLECTION. Only the fields used below are parsed.
WANT = [
    "perf/time_per_step", "perf/throughput", "fully_async/trainer/idle_ratio",
    "fully_async/static/max_concurrent_samples",
    "fully_async/rollouter/idle_ratio",
    "fully_async/static/max_required_samples",
    "fully_async/count/stale_trajectory_processed",
    "fully_async/count/dropped_stale_samples",
    "fully_async/partial/partial_ratio", "fully_async/partial/max_partial_span",
    "actor/pg_clipfrac", "actor/ppo_kl", "actor/entropy_loss", "actor/grad_norm",
    "critic/score/mean", "response_length/mean", "response_length/clip_ratio",
]


def fetch(remote: str, local: str, force: bool = False) -> str | None:
    os.makedirs(os.path.dirname(local), exist_ok=True)
    if os.path.exists(local) and os.path.getsize(local) > 0 and not force:
        return local
    subprocess.run(["modal", "volume", "get", "--force", VOLUME, remote, local],
                   capture_output=True, timeout=600)
    return local if os.path.exists(local) and os.path.getsize(local) > 0 else None


def steps_from_log(path: str) -> dict[int, dict]:
    """{collection index -> metrics} from verl's `step:N - k:v - k:v` lines."""
    out = {}
    roll: dict[int, float] = {}
    for line in open(path, errors="ignore"):
        m = re.search(r"step:(\d+) - ", line)
        if not m:
            continue
        # The rollouter emits its own `step:N - fully_async/rollouter/...` line
        # with no perf/time_per_step on it, so it has to be picked up separately
        # or inference-side idle is silently absent from the report.
        v = re.search(r"fully_async/rollouter/idle_ratio:([-\d.eE+]+)", line)
        if v and int(m.group(1)) > 0:
            roll[int(m.group(1))] = float(v.group(1))
        if " - perf/time_per_step:" not in line:
            continue
        row = {}
        for key in WANT:
            v = re.search(re.escape(key) + r":([-\d.eE+]+)", line)
            if v:
                try:
                    row[key] = float(v.group(1))
                except ValueError:
                    pass
        out[int(m.group(1))] = row
    for k, v in roll.items():
        out.setdefault(k, {})["fully_async/rollouter/idle_ratio"] = v
    return out


def evals(run: str, per_version: int) -> dict[int, dict]:
    """{optimizer updates -> eval summary}. Filenames carry the PARAM VERSION."""
    listing = subprocess.run(["modal", "volume", "ls", VOLUME, f"runs/{run}/eval"],
                             capture_output=True, text=True, timeout=120).stdout
    out = {}
    for ver in sorted({int(m) for m in re.findall(r"/(\d+)_summary\.json", listing)}):
        p = fetch(f"runs/{run}/eval/{ver}_summary.json", f"{CACHE}/{run}/ev{ver}.json")
        if p:
            out[ver * per_version] = json.load(open(p))
    return out


ROOT = os.path.join(os.path.dirname(__file__), "..", "..")


def load_cfg(run: str, force: bool):
    """(updates_per_collection, updates_per_version, ppo_mini_batch_size).

    Prefers the checked-in config; falls back to the copy on the volume. Runs
    predating a schema change do not validate, and their numbers are still
    worth reading, so fall back again to the raw YAML for the three fields
    this report actually needs.
    """
    local = os.path.join(ROOT, "runs", run, "config.yaml")
    path = local if os.path.exists(local) else fetch(
        f"runs/{run}/config.yaml", f"{CACHE}/{run}/config.yaml", force)
    if not path:
        return None
    try:
        cfg = config.load(path)
        return cfg.updates_per_collection, cfg.updates_per_version, cfg.actor.ppo_mini_batch_size
    except Exception as e:
        import yaml
        raw = yaml.safe_load(open(path)) or {}
        a = (raw.get("async") or {})
        rb = a.get("require_batches", 1)
        tr = a.get("trigger_parameter_sync_step", 1)
        mini = (raw.get("actor") or {}).get("ppo_mini_batch_size", 4)
        print(f"[{run}] config does not validate against the current schema "
              f"({type(e).__name__}); read rb={rb} trigger={tr} mini={mini} raw")
        return rb, rb * tr, mini


def report(runs: list[str], target: int, force: bool) -> None:
    rows = []
    for run in runs:
        loaded = load_cfg(run, force)
        log_path = fetch(f"runs/{run}/train.log", f"{CACHE}/{run}/train.log", force=True)
        if not loaded or not log_path:
            print(f"{run}: no config or log available yet")
            continue
        _per_coll, per_version, mini = loaded
        steps = steps_from_log(log_path)
        if not steps:
            print(f"{run}: launched, no completed steps yet")
            continue

        # verl emits ONE metrics line per param version, not per collection
        # (240 collections at trigger_parameter_sync_step=2 produce 120 lines),
        # and its `perf/time_per_step` covers that whole window -- checked
        # against wall-clock from the per-collection timestamps, ratio 1.02-1.07
        # on every arm. So the line index scales by updates_per_version.
        # Getting this wrong halves the measured rate of any trigger>1 arm.
        keep = {s: r for s, r in steps.items() if s * per_version <= target}
        got = max(keep) * per_version if keep else 0
        secs = sum(r.get("perf/time_per_step", 0.0) for r in keep.values())
        mean = lambda k: (sum(r.get(k, 0.0) for r in keep.values()) / len(keep)) if keep else 0.0
        last = keep[max(keep)] if keep else {}
        conc = last.get("fully_async/static/max_concurrent_samples", 0.0)
        rows.append(dict(
            run=run, updates=got, target=target, hours=secs / 3600,
            upd_h=(got / (secs / 3600)) if secs else 0.0,
            conc=conc, k=(conc / mini - 1) if conc else 0.0,
            idle=mean("fully_async/trainer/idle_ratio"),
            ridle=mean("fully_async/rollouter/idle_ratio"),
            tok_s=mean("perf/throughput"),
            span=max((r.get("fully_async/partial/max_partial_span", 0.0)
                      for r in keep.values()), default=0.0),
            partial=mean("fully_async/partial/partial_ratio"),
            dropped=last.get("fully_async/count/dropped_stale_samples", 0.0),
            ent=mean("actor/entropy_loss"), gn=mean("actor/grad_norm"),
            kl=mean("actor/ppo_kl"), clip=mean("actor/pg_clipfrac"),
            rew=mean("critic/score/mean"), ln=mean("response_length/mean"),
            trunc=mean("response_length/clip_ratio"),
            ev=evals(run, per_version),
        ))

    if not rows:
        return
    print(f"\n=== SPEED: wall-clock to {target} optimizer updates "
          f"(ranked; incomplete arms flagged) ===")
    print(f"{'run':<18}{'upd':>5}{'hours':>7}{'upd/h':>8}{'C':>5}{'k':>6}"
          f"{'tr_idle':>8}{'ro_idle':>8}{'tok/s':>8}{'span':>6}")
    for r in sorted(rows, key=lambda r: -r["upd_h"]):
        flag = "" if r["updates"] >= target else f"  <- only {r['updates']}/{target}"
        print(f"{r['run']:<18}{r['updates']:>5}{r['hours']:>7.2f}{r['upd_h']:>8.0f}"
              f"{r['conc']:>5.0f}{r['k']:>6.1f}{r['idle']:>8.3f}{r['ridle']:>8.3f}"
              f"{r['tok_s']:>8.0f}{r['span']:>6.0f}{flag}")

    print(f"\n=== DEGRADATION: held-out eval (500 problems x 4, SE ~0.02) ===")
    pts = sorted({u for r in rows for u in r["ev"]})
    print(f"{'run':<18}" + "".join(f"{'acc@' + str(u):>10}" for u in pts)
          + f"{'len@last':>10}{'trunc':>8}")
    for r in sorted(rows, key=lambda r: -(list(r["ev"].values())[-1]["acc"]
                                          if r["ev"] else -1)):
        cells = "".join(f"{r['ev'][u]['acc']:>10.3f}" if u in r["ev"] else f"{'-':>10}"
                        for u in pts)
        lastev = list(r["ev"].values())[-1] if r["ev"] else {}
        print(f"{r['run']:<18}{cells}"
              f"{lastev.get('mean_tokens', float('nan')):>10.0f}"
              f"{lastev.get('trunc', float('nan')):>8.3f}")

    print(f"\n=== STABILITY (train means over updates 1..{target}) ===")
    print(f"{'run':<18}{'entropy':>9}{'grad_nm':>9}{'ppo_kl':>9}{'clipfrac':>10}"
          f"{'reward':>9}{'len':>7}{'trunc':>7}{'dropped':>9}")
    for r in rows:
        print(f"{r['run']:<18}{r['ent']:>9.4f}{r['gn']:>9.4f}{r['kl']:>9.5f}"
              f"{r['clip']:>10.5f}{r['rew']:>+9.4f}{r['ln']:>7.0f}"
              f"{r['trunc']:>7.3f}{r['dropped']:>9.0f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--target", type=int, default=240,
                    help="horizon in optimizer updates that arms are compared at")
    ap.add_argument("--force", action="store_true", help="re-download configs")
    a = ap.parse_args()
    report(a.runs, a.target, a.force)
