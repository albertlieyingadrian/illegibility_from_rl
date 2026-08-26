#!/usr/bin/env python3
"""Pull a run's RESULTS off the volume into its local run directory.

    python modal_infra/scripts/sync_results.py runs/fix-5k
    python modal_infra/scripts/sync_results.py runs/main-5k runs/fix-5k

The sweep writes only `config.yaml` locally; train.log, checkpoints, rollouts
and evals all live on the Modal volume. That makes a finished sweep invisible
without a `modal volume get`, which is a bad property for the artifact you
actually want to read six months from now.

This syncs the two things worth having on disk and skips the two that are not:

    eval/*_summary.json   ~1KB each -- the held-out numbers
    eval/*_sample.jsonl   the model's actual RESPONSES, stratified: correct,
                          wrong, truncated, longest, shortest, looping, and the
                          unclosed-<think> case. ~40 rows, a few hundred KB.
    metrics.csv           derived from train.log, ~12 columns of the per-update
                          series, ~200KB against the log's 6-17MB
    meta.json             the exact argv and dataset provenance

    NOT train.log         6-17MB each; fetch on demand with `run.py logs`
    NOT rollouts/         one JSONL per update
    NOT global_step_*/    gigabytes of shards

The full eval JSONL holds all 2,000 completions and runs 13-16MB, so 103 of them
is ~1.4GB -- too much to mirror by default, and the same objection that keeps
rollouts remote. Pass --full to pull them anyway (gzipped, ~4x smaller):

    python modal_infra/scripts/sync_results.py runs/fix-5k --full
"""

from __future__ import annotations

import csv
import json
import os
import re
import subprocess
import sys
import tempfile

VOLUME = "illegibility"
STEP = re.compile(r"step:(\d+) - ")

# The columns every analysis in runs/*.md actually used.
COLS = ["response_length/mean", "response_length/min", "response_length/max",
        "response_length/clip_ratio", "actor/grad_norm", "actor/ppo_kl",
        "actor/entropy_loss", "actor/pg_loss", "critic/score/mean",
        "critic/score/min", "critic/advantages/min",
        "fully_async/trainer/idle_ratio", "fully_async/rollouter/idle_ratio",
        "fully_async/partial/partial_ratio", "perf/time_per_step",
        "perf/total_num_tokens"]


def vol(*args, timeout=300):
    return subprocess.run(["modal", "volume", *args],
                          capture_output=True, text=True, timeout=timeout)


def metrics_csv(log_path: str, out_path: str) -> int:
    """train.log -> one row per param version, `upd` first. Both the trainer and
    the rollouter emit a `step:N` line, so rows merge rather than duplicate."""
    rows: dict[int, dict] = {}
    with open(log_path, errors="ignore") as f:
        for line in f:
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
            upd = int(r.get("training/global_step", 2 * version))
            w.writerow([upd, version, *[r.get(c, "") for c in COLS]])
    return len(rows)


# What you want when you open one of these: not 2,000 rows, but a few of each
# thing the model does. Ordered so the pathologies are easy to find.
BUCKETS = [
    ("correct",         lambda r: r["correct"] and not r["truncated"]),
    ("wrong",           lambda r: not r["correct"] and not r["truncated"]),
    ("truncated",       lambda r: r["truncated"]),
    # The answer-segment hack (main-5k/RESULT-answer-hack.md): reasoning and the
    # boxed answer both inside a <think> block that is never closed.
    ("unclosed_think",  lambda r: r["answer_tokens"] == 0 and not r["truncated"]),
    ("longest",         None),          # filled by sort, not predicate
    ("shortest",        None),
]


def _sample(rows: list[dict], per_bucket: int = 6) -> list[dict]:
    out, seen = [], set()

    def take(rs, label):
        n = 0
        for r in rs:
            key = (r["prompt_index"], r["output"][:80])
            if key in seen or n >= per_bucket:
                continue
            seen.add(key); n += 1
            out.append({"bucket": label, **r})

    for label, pred in BUCKETS:
        if pred is not None:
            take([r for r in rows if pred(r)], label)
    take(sorted(rows, key=lambda r: -r["n_tokens"]), "longest")
    take(sorted(rows, key=lambda r: r["n_tokens"]), "shortest")
    return out


def sync_arm(sweep_dir: str, arm: str, full: bool = False) -> str:
    local = os.path.join(sweep_dir, arm)
    os.makedirs(os.path.join(local, "eval"), exist_ok=True)
    got = []

    ls = vol("ls", VOLUME, f"runs/{arm}/eval").stdout
    summaries = sorted(set(re.findall(r"(\d+)_summary\.json", ls)), key=int)
    for v in summaries:
        vol("get", "--force", VOLUME, f"runs/{arm}/eval/{v}_summary.json",
            os.path.join(local, "eval", f"{v}_summary.json"), timeout=120)
    got.append(f"{len(summaries)} evals")

    # Responses. The whole point is being able to read what the model wrote.
    detail = sorted(set(re.findall(r"(\d+)\.jsonl", ls)), key=int)
    n_resp = 0
    for v in detail:
        with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as t:
            pass
        r = vol("get", "--force", VOLUME, f"runs/{arm}/eval/{v}.jsonl", t.name)
        if r.returncode == 0 and os.path.getsize(t.name) > 0:
            rows = [json.loads(x) for x in open(t.name)]
            with open(os.path.join(local, "eval", f"{v}_sample.jsonl"), "w") as f:
                for rec in _sample(rows):
                    f.write(json.dumps(rec) + "\n")
            if full:
                import gzip, shutil
                with open(t.name, "rb") as a, gzip.open(
                        os.path.join(local, "eval", f"{v}.jsonl.gz"), "wb") as b:
                    shutil.copyfileobj(a, b)
            n_resp += 1
        os.unlink(t.name)
    got.append(f"{n_resp} response file(s){' (full)' if full else ' (sampled)'}")

    vol("get", "--force", VOLUME, f"runs/{arm}/meta.json",
        os.path.join(local, "meta.json"), timeout=120)

    with tempfile.NamedTemporaryFile(suffix=".log", delete=False) as tmp:
        pass
    r = vol("get", "--force", VOLUME, f"runs/{arm}/train.log", tmp.name)
    n = metrics_csv(tmp.name, os.path.join(local, "metrics.csv")) if r.returncode == 0 else 0
    os.unlink(tmp.name)
    got.append(f"{n} metric rows")
    return ", ".join(got)


def sweep_summary(sweep_dir: str, arms: list[str]) -> None:
    """One row per (arm, eval point), so the whole sweep is greppable."""
    out = os.path.join(sweep_dir, "evals.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "upd", "acc", "cond_acc", "mean_tokens",
                    "mean_think_tokens", "mean_answer_tokens", "trunc", "mean_reward"])
        for arm in arms:
            d = os.path.join(sweep_dir, arm, "eval")
            if not os.path.isdir(d):
                continue
            # ONLY the summaries. `*_sample.jsonl` lives here too and its name
            # parses as an int just as happily, so an unfiltered listdir fed a
            # JSONL to json.load and died on line 2.
            names = [n for n in os.listdir(d) if n.endswith("_summary.json")]
            for name in sorted(names, key=lambda s: int(s.split("_")[0])):
                s = json.load(open(os.path.join(d, name)))
                w.writerow([arm, s["step"] * 2, s["acc"], s.get("cond_acc"),
                            s.get("mean_tokens"), s.get("mean_think_tokens"),
                            s.get("mean_answer_tokens"), s.get("trunc"),
                            s.get("mean_reward")])
    print(f"  -> {out}")


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    full = "--full" in sys.argv
    for sweep_dir in args or ["runs/fix-5k"]:
        arms = sorted(d for d in os.listdir(sweep_dir)
                      if os.path.isdir(os.path.join(sweep_dir, d)))
        print(f"{sweep_dir}: {len(arms)} arm(s)")
        for arm in arms:
            print(f"  {arm:<14} {sync_arm(sweep_dir, arm, full=full)}")
        sweep_summary(sweep_dir, arms)


if __name__ == "__main__":
    main()
