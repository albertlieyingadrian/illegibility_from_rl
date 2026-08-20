"""Per-group pass-rate distribution: how much compute produces no correctness signal?

GRPO's gradient comes from reward variance WITHIN a group of n_generations
completions on one prompt. A group where every completion is correct, or every
one is wrong, carries no *correctness* information.

Important wrinkle for this project's reward, `correct - lam*tokens` under
Dr. GRPO (norm_adv_by_std=false): such a group is NOT zero-gradient. Its reward
still varies through -lam*tokens, so the advantage reduces to "be shorter than
your siblings" with no correctness term to anchor it. Uniform groups therefore
emit PURE length pressure. That is a stronger argument for dynamic sampling here
than in DAPO, where those groups merely waste compute -- here they actively push
compression untethered from correctness.

Groups are reconstructed from the rollout dumps by the `input` field.

Usage: python3 groupstats.py <run> [<run> ...] [--every=200] [--nwin=8]
"""
import collections, json, os, sys

from compression import load
from s15mon import steps_for


def groups_for(rows):
    """(pass_rate, n, mean_tokens, token_spread) per prompt group."""
    by = collections.defaultdict(list)
    for r in rows:
        by[r["input"]].append(r)
    out = []
    for _, g in by.items():
        n = len(g)
        toks = [r["response_tokens"] for r in g]
        out.append({
            "pass": sum(r["correctness"] for r in g) / n,
            "n": n,
            "mean_tokens": sum(toks) / n,
            # Length spread is the residual gradient in a uniform group: with
            # Dr. GRPO the advantage there is (mean_tok - tok)*lam.
            "tok_spread": (max(toks) - min(toks)) if n > 1 else 0,
        })
    return out


def report(run, nwin=8, every=200):
    st = steps_for(run)
    if not st:
        print(f"{run}: no rollouts")
        return
    print(f"=== {run}")
    print("steps        grps  size   allwrong  allright  mixed   "
          "|  compute_wasted  tokspread_uniform")
    for start in range(st[0], st[-1] + 1, every):
        use = [s for s in st if start <= s < start + nwin]
        rows = []
        for s in use:
            rows += load(run, s)
        if not rows:
            continue
        gs = [g for g in groups_for(rows) if g["n"] >= 4]  # drop split groups
        if not gs:
            continue
        ng = len(gs)
        allw = [g for g in gs if g["pass"] == 0.0]
        allr = [g for g in gs if g["pass"] == 1.0]
        mixed = [g for g in gs if 0.0 < g["pass"] < 1.0]
        uniform = allw + allr
        # Share of completions sitting in a group with no correctness signal.
        wasted = sum(g["n"] for g in uniform) / sum(g["n"] for g in gs)
        spread = (sum(g["tok_spread"] for g in uniform) / len(uniform)
                  if uniform else float("nan"))
        print(f"{use[0]:>4d}-{use[-1]:<4d}{ng:6d}{sum(g['n'] for g in gs)/ng:6.1f}"
              f"{len(allw)/ng:10.3f}{len(allr)/ng:10.3f}{len(mixed)/ng:8.3f}"
              f"  |{wasted:14.3f}{spread:18.0f}")


if __name__ == "__main__":
    kw, runs = {}, []
    for a in sys.argv[1:]:
        if a.startswith("--"):
            k, v = a[2:].split("=")
            kw[k] = int(v)
        else:
            runs.append(a)
    for r in runs:
        report(r, **kw)
