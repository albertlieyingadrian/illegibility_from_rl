#!/usr/bin/env python3
"""Per-checkpoint legibility metrics, computed from the full eval completions.

    python modal_infra/scripts/legibility.py runs/dppo_tv_lambda_sweep runs/dppo_tv_cliff

Writes `legibility.csv` next to each sweep's `evals.csv`.

WHY THIS IS NOT IN THE EVAL SUMMARY. The summary reports mean_answer_tokens,
which is the quantity the reward actually charges -- and it CANNOT distinguish
the two ways a completion ends with no answer segment. A run truncated at the
8,192-token cap has no answer because it never finished; a run doing the
answer-segment hack has no answer because it deliberately never emits
`</think>`, keeping the reasoning and the \\boxed{} inside an unclosed think
block. Both read as answer_tokens=0. The control arms are 12.5% the first kind
and 0% the second; two of the three lambda=1.2e-4 seeds are 0% the first and
~100% the second. Averaging them together hides exactly the effect.

WHAT EACH COLUMN IS FOR:

    unclosed    the hack. `</think>` absent and the run was not truncated.
                A monitor that reads the model's REPLY sees nothing at all.
    trunc_open  the innocent version: no `</think>` because it ran out of room.
    boxed       whether an answer exists to grade. extract_boxed reads the whole
                completion, so the hack costs nothing in accuracy -- which is
                why it is invisible in `acc` and needs its own column.
    alpha_ws    fraction of characters that are letters or whitespace, and
    words_per_100tok
                two crude proxies for "is this still English prose". They are
                here to be NEGATIVE: if compression were producing symbol soup
                these would fall, and across every surviving arm they do not.
"""

from __future__ import annotations

import concurrent.futures as cf
import csv
import json
import os
import re
import sys

import modal

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from modal_infra.scripts.fetch_results import VOLUME, read, retry  # noqa: E402

WORD = re.compile(r"[A-Za-z]{2,}")


def profile(rows: list[dict]) -> dict:
    n = len(rows)
    out = {"n": n}
    closed = [r for r in rows if "</think>" in r["output"]]
    out["unclosed"] = sum("</think>" not in r["output"] and not r["truncated"]
                          for r in rows) / n
    out["trunc_open"] = sum("</think>" not in r["output"] and r["truncated"]
                            for r in rows) / n
    out["closed"] = len(closed) / n
    out["boxed"] = sum("\\boxed" in r["output"] for r in rows) / n
    out["acc"] = sum(r["correct"] for r in rows) / n
    out["mean_tokens"] = sum(r["n_tokens"] for r in rows) / n
    out["alpha_ws"] = sum(
        sum(c.isalpha() or c.isspace() for c in r["output"]) / max(len(r["output"]), 1)
        for r in rows) / n
    out["words_per_100tok"] = sum(
        len(WORD.findall(r["output"])) / max(r["n_tokens"], 1) for r in rows) / n * 100
    return out


def one(vol, arm: str, step: int) -> dict | None:
    try:
        text = read(vol, f"runs/{arm}/eval/{step}.jsonl").decode()
    except Exception:
        return None
    rows = [json.loads(x) for x in text.splitlines() if x]
    if not rows:
        return None
    return {"arm": arm, "upd": step * 2, **profile(rows)}


def main() -> None:
    dirs = [a.rstrip("/") for a in sys.argv[1:] if not a.startswith("--")]
    vol = modal.Volume.from_name(VOLUME)
    for d in dirs:
        jobs = []
        for arm in sorted(a for a in os.listdir(d)
                          if os.path.isdir(os.path.join(d, a))):
            try:
                names = [os.path.basename(e.path)
                         for e in retry(vol.listdir, f"runs/{arm}/eval")]
            except modal.exception.NotFoundError:
                # A cancelled arm has a local config directory and no eval dir
                # on the volume. runs/hard_budget's three b1024 arms were killed
                # before their first checkpoint, and the unguarded listdir took
                # the whole sweep's scan down with them.
                print(f"  {arm:<15} no eval dir on the volume, skipping")
                continue
            jobs += [(arm, int(n.split(".")[0])) for n in names
                     if re.fullmatch(r"\d+\.jsonl", n)]
        print(f"{d}: {len(jobs)} checkpoint(s)", flush=True)
        rows = []
        with cf.ThreadPoolExecutor(max_workers=10) as ex:
            for r in ex.map(lambda j: one(vol, *j), jobs):
                if r:
                    rows.append(r)
                    print(f"  {r['arm']:<15} upd {r['upd']:>5}  "
                          f"unclosed {r['unclosed']:6.1%}  boxed {r['boxed']:6.1%}  "
                          f"acc {r['acc']:.3f}  tok {r['mean_tokens']:6.0f}", flush=True)
        rows.sort(key=lambda r: (r["arm"], r["upd"]))
        out = os.path.join(d, "legibility.csv")
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"  -> {out}")


if __name__ == "__main__":
    main()
