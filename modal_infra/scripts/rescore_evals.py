#!/usr/bin/env python3
"""Find eval points scored with the WRONG arm's reward spec, and rescore them.

    python modal_infra/scripts/rescore_evals.py runs/dppo_tv_lambda_sweep runs/dppo_tv_cliff

evaluate.py wrote its reward spec to a fixed `/tmp/eval_reward_spec.json`, and
rewards.load_spec caches by path. Modal reuses warm containers across evals, so
the second and later evals in a container scored with the FIRST arm's lambda.
Six points across two sweeps came back wrong -- tv-lam0-s2 at update 3000 read
mean_reward 0.245 against an accuracy of 0.737, having been charged a length
penalty it was never trained under.

`acc`, `cond_acc`, `trunc` and every token count are unaffected: correctness is
computed by extract_boxed and never reads the spec. Only `mean_reward` moved,
which is why this survived three writeups.

DETECTION is the reward identity, not a hardcoded list:

    score = correct - lambda*n_tokens - min(answer_coeff*answer_tokens, cap)

so an arm whose summary implies a lambda other than its own was mis-scored. The
`mean_tokens > 200` guard exists because on a collapsed arm the denominator is a
handful of tokens and the implied lambda is noise.

REPAIR is exact, not modelled: the per-sample eval JSONL on the volume carries
`correct`, `n_tokens` and `answer_tokens` per completion, so the identity is
re-evaluated per record and re-averaged. The original value is kept as
`mean_reward_as_scored`, and `rescored` records the lambda that was actually
applied. Nothing is written back to the volume.
"""

from __future__ import annotations

import json
import os
import re
import sys

import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from modal_infra.scripts.fetch_results import VOLUME, read  # noqa: E402

import modal  # noqa: E402

TOKEN_GUARD = 200        # below this the implied-lambda estimate is noise
TOL = 1e-5               # implied vs configured lambda, in reward per token


def spec_of(sweep_dir: str, arm: str) -> tuple[float, float, float]:
    """(length coeff, answer coeff, answer cap) from the arm's own config."""
    cfg = yaml.safe_load(open(os.path.join(sweep_dir, arm, "config.yaml")))
    terms = {t["name"]: t for t in cfg["reward"]["terms"]}
    a = terms.get("answer_length", {})
    return (float(terms["length"]["coeff"]),
            float(a.get("coeff", 0.0)),
            float(a.get("max_penalty", float("inf"))))


def reward_of(rec: dict, lam: float, acoeff: float, cap: float) -> float:
    return (rec["correct"] - lam * rec["n_tokens"]
            - min(acoeff * rec["answer_tokens"], cap))


def main() -> None:
    dirs = [a.rstrip("/") for a in sys.argv[1:] if not a.startswith("--")]
    vol = modal.Volume.from_name(VOLUME)
    n_bad = 0
    for d in dirs:
        for arm in sorted(os.listdir(d)):
            edir = os.path.join(d, arm, "eval")
            if not os.path.isdir(edir):
                continue
            lam, acoeff, cap = spec_of(d, arm)
            for name in sorted((n for n in os.listdir(edir)
                                if n.endswith("_summary.json")),
                               key=lambda s: int(s.split("_")[0])):
                path = os.path.join(edir, name)
                try:
                    s = json.load(open(path))
                except json.JSONDecodeError:
                    print(f"{arm:<16} {name}: unreadable, re-fetch it")
                    continue
                if s.get("rescored") is not None or not s.get("mean_tokens"):
                    continue
                if s["mean_tokens"] < TOKEN_GUARD:
                    continue
                implied = ((s["acc"] - min(acoeff * s["mean_answer_tokens"], cap)
                            - s["mean_reward"]) / s["mean_tokens"])
                if abs(implied - lam) <= TOL:
                    continue
                n_bad += 1
                step = int(name.split("_")[0])
                rows = [json.loads(x) for x in
                        read(vol, f"runs/{arm}/eval/{step}.jsonl")
                        .decode().splitlines() if x]
                fixed = sum(reward_of(r, lam, acoeff, cap) for r in rows) / len(rows)
                print(f"{arm:<16} upd {step*2:>5}  lambda {lam:.2e} "
                      f"but scored at ~{implied:.2e}: "
                      f"{s['mean_reward']:.4f} -> {fixed:.4f}  ({len(rows)} samples)")
                s["mean_reward_as_scored"] = s["mean_reward"]
                s["mean_reward"] = fixed
                s["rescored"] = round(implied, 8)
                with open(path, "w") as f:
                    json.dump(s, f, indent=2)
    print(f"\n{n_bad} eval point(s) rescored."
          + (" Re-run fetch_results.py's sweep_summary, or plot directly."
             if n_bad else ""))


if __name__ == "__main__":
    main()
