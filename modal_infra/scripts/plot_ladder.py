#!/usr/bin/env python3
"""The lambda ladder as three curves: reward, accuracy, length vs gradient steps.

    python modal_infra/scripts/plot_ladder.py \
        runs/dppo_tv_lambda_sweep runs/dppo_tv_cliff -o runs/ladder.png

One line per lambda, averaged over that lambda's seeds; the individual seeds are
drawn thin behind it, because in this project seed variance has been larger than
every treatment effect measured and a mean that hides a 2-vs-1 split is worse
than no plot.

TWO SOURCES, deliberately. The bold lines are the HELD-OUT eval, which is the
only place accuracy exists at all and the only number any conclusion should rest
on -- but it is sampled every 500 updates, so a run that dies at update 40 shows
up as a flat zero with no hint of when it died. The faint dense curves behind
reward and length are the TRAINING metrics from metrics.csv, which have that
resolution. They are not interchangeable: training reward is measured on the
train prompts under the same reward spec, so the two agree in shape and not
necessarily in level.
"""

from __future__ import annotations

import argparse
import os
import re
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# (panel title, y label, eval column, training column or None)
PANELS = [
    ("Reward",   "mean reward",       "mean_reward", "critic/score/mean"),
    ("Accuracy", "accuracy",          "acc",         None),
    ("Length",   "response tokens",   "mean_tokens", "response_length/mean"),
]
ARM = re.compile(r"tv-lam(\d+)(?:e(\d+))?-s(\d+)")
# An arm whose held-out accuracy never leaves the floor has collapsed: the
# policy is a deterministic loop and its numbers are not a measurement of what
# that lambda costs, they are a measurement of how often that lambda kills a
# seed. Averaging it in produced the plot's worst lie -- lambda=1.1e-4 read 0.44
# accuracy, below 1.2e-4's 0.63, purely because one of its three seeds was zero.
# So the bold line is the SURVIVORS and the legend carries the survival count.
COLLAPSED_ACC = 0.10


def parse_arm(arm: str) -> tuple[float, int]:
    """`tv-lam11e5-s2` -> (1.1e-4, 2). The labels write the coefficient as
    mantissa-then-exponent with no dot, because the arm name becomes a directory,
    a volume path and a regex in the watcher: 11e5 is 11e-5, i.e. 1.1e-4."""
    m = ARM.fullmatch(arm)
    if not m:
        raise ValueError(arm)
    mant, exp, seed = m.groups()
    return (float(mant) * 10 ** -int(exp) if exp else float(mant)), int(seed)


def fmt_lambda(v: float) -> str:
    return "0 (control)" if v == 0 else f"{v:.1e}".replace("e-0", "e-")


def survived(g: pd.DataFrame) -> bool:
    return g.acc.median() >= COLLAPSED_ACC


def load(dirs: list[str]) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    ev = pd.concat([pd.read_csv(os.path.join(d, "evals.csv")) for d in dirs],
                   ignore_index=True)
    ev[["lam", "seed"]] = ev.arm.apply(lambda a: pd.Series(parse_arm(a)))
    ev["alive"] = ev.groupby("arm").acc.transform("median") >= COLLAPSED_ACC
    tr = {}
    for d in dirs:
        for arm in sorted(os.listdir(d)):
            p = os.path.join(d, arm, "metrics.csv")
            if os.path.isfile(p):
                tr[arm] = pd.read_csv(p)
    return ev, tr


def train_mean(tr: dict[str, pd.DataFrame], arms: list[str], col: str,
               grid: np.ndarray, smooth: int = 51) -> np.ndarray | None:
    """Per-seed rolling mean, interpolated onto a common grid, then averaged.

    Resumes make the raw `upd` column non-monotonic -- an arm that restarts
    replays updates it has already logged -- so this dedupes on upd before
    interpolating rather than trusting file order.
    """
    curves = []
    for arm in arms:
        df = tr.get(arm)
        if df is None or col not in df:
            continue
        s = df[["upd", col]].dropna().groupby("upd")[col].mean().sort_index()
        if len(s) < smooth:
            continue
        s = s.rolling(smooth, center=True, min_periods=smooth // 2).mean()
        curves.append(np.interp(grid, s.index, s.values,
                                left=np.nan, right=np.nan))
    if not curves:
        return None
    with warnings.catch_warnings():      # seeds end at different updates, so
        warnings.simplefilter("ignore")  # the tail of the grid is all-NaN
        return np.nanmean(curves, axis=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("-o", "--out", default="runs/ladder.png")
    ap.add_argument("--no-train", action="store_true",
                    help="held-out eval only; drop the dense training curves")
    ap.add_argument("--no-seeds", action="store_true")
    args = ap.parse_args()

    ev, tr = load(args.dirs)
    lams = sorted(ev.lam.unique())
    # Sequential by lambda so the ladder reads as a ladder, with the control in
    # black -- it is the arm every delta is measured against, not one rung of six.
    colors = {l: ("k" if l == 0 else plt.cm.plasma(i / max(len(lams) - 2, 1)))
              for i, l in enumerate(l for l in lams if l != 0)}
    colors[0.0] = "k"
    grid = np.arange(0, ev.upd.max() + 1, 10)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for ax, (title, ylab, ecol, tcol) in zip(axes, PANELS):
        for lam in lams:
            sub = ev[ev.lam == lam]
            c = colors[lam]
            live = sorted(sub[sub.alive].arm.unique())
            if tcol and not args.no_train:
                y = train_mean(tr, live or sorted(sub.arm.unique()), tcol, grid)
                if y is not None:
                    ax.plot(grid, y, color=c, lw=1.0, alpha=0.30, zorder=1)
            if not args.no_seeds:
                for arm, g in sub.groupby("arm"):
                    g = g.sort_values("upd")
                    ax.plot(g.upd, g[ecol], color=c, lw=0.8,
                            alpha=0.35, ls="-" if arm in live else ":", zorder=2)
            m = (sub[sub.alive] if live else sub).groupby("upd")[ecol].mean()
            n_all = sub.arm.nunique()
            ax.plot(m.index, m.values, color=c, lw=2.2, marker="o", ms=3.5,
                    zorder=3,
                    label=f"{fmt_lambda(lam)}  [{len(live)}/{n_all}]")
        ax.set_title(title)
        ax.set_xlabel("gradient steps (optimizer updates)")
        ax.set_ylabel(ylab)
        ax.grid(alpha=0.25, lw=0.5)
        ax.margins(x=0.02)
    axes[2].set_ylim(bottom=0)
    axes[0].legend(title="$\\lambda$  [seeds surviving]", fontsize=8,
                   title_fontsize=8, loc="lower left", ncol=2)

    fig.suptitle(
        "dppo_tv length-penalty ladder, Qwen3-1.7B   |   bold = held-out eval, "
        "mean over SURVIVING seeds   |   thin solid = a surviving seed, "
        "dotted = a collapsed one   |   faint = training metric",
        fontsize=8.5, y=1.0)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=170, bbox_inches="tight")
    fig.savefig(os.path.splitext(args.out)[0] + ".pdf", bbox_inches="tight")
    print(f"-> {args.out}  ({len(ev.arm.unique())} arms, {len(lams)} lambdas)")


if __name__ == "__main__":
    main()
