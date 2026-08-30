#!/usr/bin/env python3
"""Pull a sweep's results off the volume via the Modal PYTHON API, not the CLI.

    python modal_infra/scripts/fetch_results.py runs/dppo_tv_lambda_sweep
    python modal_infra/scripts/fetch_results.py runs/*/ --samples

Same artifacts as sync_results.py -- eval summaries, metrics.csv, meta.json, and
optionally the stratified response samples -- but it exists because the CLI path
does not survive being run in parallel. `sync_results.py` shells out to `modal
volume get` once per FILE: 18 arms x ~20 summaries is 400 subprocesses, each
paying CLI startup, and at 16 threads most of them came back empty. Worse, the
listing is read as `vol("ls", ...).stdout` with the return code ignored, so a
failed call is indistinguishable from an empty directory -- 6 arms reported "0
evals" for eval directories that were full.

The API path opens ONE connection, surfaces exceptions, and is ~30x faster.
Failures here are counted and printed; an arm with no summaries says so.
"""

from __future__ import annotations

import concurrent.futures as cf
import csv
import io
import json
import os
import re
import sys

import modal

VOLUME = "illegibility"
STEP = re.compile(r"step:(\d+) - ")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from modal_infra.scripts.sync_results import COLS, _sample  # noqa: E402


def retry(fn, *a, tries: int = 8, **kw):
    """Modal rate-limits VolumeListFiles hard enough that 12 threads trip it on
    the first call. Backoff rather than fewer threads: the limit is on the
    LISTING, and the reads that follow are what actually take the time."""
    import random
    import time
    for i in range(tries):
        try:
            return fn(*a, **kw)
        except modal.exception.ResourceExhaustedError:
            if i == tries - 1:
                raise
            time.sleep(min(2 ** i, 30) * (1 + random.random()))


def read(vol, path: str) -> bytes:
    buf = io.BytesIO()
    retry(vol.read_file_into_fileobj, path, buf)
    return buf.getvalue()


def metrics_csv(text: str, out_path: str) -> int:
    """train.log -> one row per param version. Both the trainer and the
    rollouter emit a `step:N` line, so rows merge rather than duplicate."""
    rows: dict[int, dict] = {}
    for line in text.splitlines():
        m = STEP.search(line)
        if not m:
            continue
        row = rows.setdefault(int(m.group(1)), {})
        for kv in line[m.end():].split(" - "):
            if ":" not in kv:
                continue
            k, v = kv.rsplit(":", 1)
            k = k.strip()
            if k in COLS or k == "training/global_step":
                try:
                    row[k] = float(v)
                except ValueError:
                    pass
    if not rows:
        return 0
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["upd", "version", *COLS])
        for version in sorted(rows):
            r = rows[version]
            w.writerow([int(r.get("training/global_step", 2 * version)), version,
                        *[r.get(c, "") for c in COLS]])
    return len(rows)


def fetch_arm(vol, sweep_dir: str, arm: str, samples: bool = False) -> str:
    local = os.path.join(sweep_dir, arm)
    os.makedirs(os.path.join(local, "eval"), exist_ok=True)
    note = []

    names = [os.path.basename(e.path)
             for e in retry(vol.listdir, f"runs/{arm}/eval")]
    summaries = sorted((n for n in names if n.endswith("_summary.json")),
                       key=lambda s: int(s.split("_")[0]))
    n_kept = 0
    for n in summaries:
        dst = os.path.join(local, "eval", n)
        fresh = json.loads(read(vol, f"runs/{arm}/eval/{n}"))
        # Do NOT clobber a rescored point. rescore_evals.py repairs summaries
        # that were scored with another arm's lambda, and it writes LOCALLY --
        # the copy on the volume is still wrong, so a plain re-fetch silently
        # undoes the repair. It did: a --samples pass over dppo_tv_cliff reverted
        # all three of that sweep's fixes and put a phantom +0.15 spike back into
        # the reward panel of an already-committed plot.
        if os.path.exists(dst):
            try:
                prev = json.load(open(dst))
            except (OSError, json.JSONDecodeError):
                prev = {}
            if prev.get("rescored") is not None:
                fresh.update({k: prev[k] for k in
                              ("mean_reward", "mean_reward_as_scored", "rescored")})
                n_kept += 1
        with open(dst, "w") as f:
            json.dump(fresh, f, indent=2)
    if n_kept:
        note.append(f"{n_kept} rescored kept")
    note.append(f"{len(summaries)} evals")

    if samples:
        detail = sorted((n for n in names if re.fullmatch(r"\d+\.jsonl", n)),
                        key=lambda s: int(s.split(".")[0]))
        n_ok = 0
        for n in detail:
            try:
                rows = [json.loads(x) for x in
                        read(vol, f"runs/{arm}/eval/{n}").decode().splitlines() if x]
            except Exception:
                continue
            out = os.path.join(local, "eval", n.replace(".jsonl", "_sample.jsonl"))
            with open(out, "w") as f:
                for rec in _sample(rows):
                    f.write(json.dumps(rec) + "\n")
            n_ok += 1
        note.append(f"{n_ok}/{len(detail)} samples")

    try:
        with open(os.path.join(local, "meta.json"), "wb") as f:
            f.write(read(vol, f"runs/{arm}/meta.json"))
    except Exception:
        note.append("no meta")

    n = metrics_csv(read(vol, f"runs/{arm}/train.log").decode(errors="ignore"),
                    os.path.join(local, "metrics.csv"))
    note.append(f"{n} metric rows")
    return ", ".join(note)


def sweep_summary(sweep_dir: str, arms: list[str]) -> None:
    out = os.path.join(sweep_dir, "evals.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "upd", "acc", "cond_acc", "mean_tokens",
                    "mean_think_tokens", "mean_answer_tokens", "trunc", "mean_reward"])
        for arm in arms:
            d = os.path.join(sweep_dir, arm, "eval")
            if not os.path.isdir(d):
                continue
            names = [n for n in os.listdir(d) if n.endswith("_summary.json")]
            for name in sorted(names, key=lambda s: int(s.split("_")[0])):
                s = json.load(open(os.path.join(d, name)))
                # `step` is the PARAM VERSION; an optimizer update is two of
                # them at trigger_parameter_sync_step=2, and updates are the
                # unit every other artifact in this project uses.
                w.writerow([arm, s["step"] * 2, s["acc"], s.get("cond_acc"),
                            s.get("mean_tokens"), s.get("mean_think_tokens"),
                            s.get("mean_answer_tokens"), s.get("trunc"),
                            s.get("mean_reward")])
    print(f"  -> {out}")


def main() -> None:
    dirs = [a.rstrip("/") for a in sys.argv[1:] if not a.startswith("--")]
    samples = "--samples" in sys.argv
    vol = modal.Volume.from_name(VOLUME)
    jobs = [(d, a) for d in dirs for a in sorted(os.listdir(d))
            if os.path.isdir(os.path.join(d, a))]
    print(f"{len(jobs)} arm(s) across {len(dirs)} sweep(s)", flush=True)
    with cf.ThreadPoolExecutor(max_workers=12) as ex:
        fs = {ex.submit(fetch_arm, vol, d, a, samples): a for d, a in jobs}
        for f in cf.as_completed(fs):
            arm = fs[f]
            try:
                print(f"  {arm:<16} {f.result()}", flush=True)
            except Exception as e:
                print(f"  {arm:<16} FAILED {e!r}", flush=True)
    for d in dirs:
        arms = sorted(a for a in os.listdir(d) if os.path.isdir(os.path.join(d, a)))
        sweep_summary(d, arms)


if __name__ == "__main__":
    main()
