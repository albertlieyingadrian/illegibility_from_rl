# sweep23 + sweep24: does length-penalised RL make CoT illegible?

Nine runs, Qwen3-1.7B, verl `fully_async_policy`, 1,600 updates each (6,400
prompts, ~1.05 epochs over the 6,105-problem integer-answer set). Common config:

```
lr 1e-6 · ppo_mini_batch 4 · clip_ratio_high 0.28 · Dr. GRPO
answer_penalty 2e-3 · boxed-only prompt · 8192 cap · calc_entropy on
```

sweep23 = λ {2e-5, 1e-4} × T {1.0, 1.2, 1.5}.
sweep24 = λ=1e-4, T=1.5, three arms: vanilla control / CISPO / hinge(L0=1500).

All numbers are windows of 8 consecutive dumped steps = **512 completions**.
`cond` is accuracy conditional on not truncating. `tok` is words in the
`<think>` block. Every window verified at n=512 after a repair pass — the first
analysis silently built 29 of 73 windows from 64-448 completions because
`modal volume get` fails quietly under concurrency.

## 0. CORRECTION: the "decline" was mostly a metric artefact

Everything below marked `cond` uses accuracy conditional on not truncating. That
metric is NOT comparable across windows with different truncation rates, and
truncation fell from ~0.21 to ~0.00 in every run here. `cond_acc` is computed
over the non-truncated population; as truncation falls that population absorbs
exactly the long, hard problems that used to truncate, so the number drops even
while the model improves.

Raw accuracy (truncated = wrong, which is what the reward actually optimises) is
unbiased across truncation regimes. Recomputed from the same rollouts:

| arm | window | RAW | cond | trunc |
|---|---|---|---|---|
| s23-l1e4-t10 | 1-8 | 0.711 | 0.846 | 0.213 |
| s23-l1e4-t10 | 1593-1600 | **0.691** | **0.694** | 0.004 |
| s23-l2e5-t10 | 1-8 | 0.682 | 0.821 | 0.213 |
| s23-l2e5-t10 | 1593-1600 | **0.703** | 0.791 | 0.113 |
| s24-ctrl | 1-8 | 0.654 | 0.757 | 0.188 |
| s24-ctrl | 1593-1600 | **0.709** | 0.709 | 0.000 |
| s24-cispo | 1-8 | 0.627 | 0.719 | 0.186 |
| s24-cispo | 1593-1600 | **0.756** | 0.759 | 0.004 |

**No arm lost capability over 1,600 updates.** Net raw change is flat to +0.13.
The l1e4-t10 "decline" of 0.846 -> 0.694 was ~87% changing denominator.

Confirmed independently on a distribution-matched held-out split (sweep26,
500 unseen problems from the same filtered pool): lambda=0 raw accuracy rises
MONOTONICALLY 0.653 -> 0.696 -> 0.719 -> 0.720 across steps 400/800/1200/1600.

What survives from section 1: CISPO still beats its matched control (+0.047 raw,
0.756 vs 0.709), the hinge still failed, and lambda still trades accuracy for
length (held-out at step 1600: lambda=0 0.720 vs lambda=2e-5 0.671, for ~22%
shorter responses).

What does NOT survive: the long-run capability-rot worry that motivated the KL /
early-stopping / hinge / gate_on_correct discussion. Use RAW accuracy, and use
the matched holdout, before concluding anything about decay.

## 1. [SUPERSEDED BY SECTION 0] Nothing collapsed, but everything declined ~0.1

Conditional accuracy, peak (step ~201) vs endpoint (steps 1593-1600):

| arm | peak | endpoint | Δ | endpoint tok |
|---|---|---|---|---|
| s23-l2e5-t10 | 0.911 | 0.791 | −0.12 | 1897 |
| s23-l2e5-t12 | 0.915 | 0.724 | −0.19 | 1918 |
| s23-l2e5-t15 | 0.863 | 0.754 | −0.11 | 2147 |
| s23-l1e4-t10 | 0.913 | 0.694 | −0.22 | 1296 |
| s23-l1e4-t12 | 0.860 | 0.717 | −0.14 | 1266 |
| s23-l1e4-t15 | 0.851 | 0.708 | −0.14 | 1119 |
| s24-ctrl | 0.796 | 0.709 | −0.09 | 1138 |
| **s24-cispo** | 0.850 | **0.759** | −0.09 | **1029** |
| s24-hinge | 0.883 | **0.391** | −0.49 | **365** |

Truncation ends at 0.000-0.113 everywhere, so none of this is the
loop→truncation→zero-score spiral that killed every pre-clip-higher run.

**A mid-run dip is not a collapse.** I twice reported these runs as
"declining in all six arms" off windows around step 300-500 (0.63-0.71).
They recover to 0.69-0.79 by the endpoint. The honest summary is a net
−0.1 to −0.2 from peak, not a trend to zero.

## 2. λ is the compression lever; temperature is not

Endpoint length, λ=1e-4 vs λ=2e-5: **1119-1296 vs 1897-2147 words**, i.e. λ=1e-4
is ~40% shorter for ~0.06 accuracy. Within each λ row, temperature produces no
consistent ordering in length or accuracy. Temperature is not a compression
lever, and its early apparent effects were arms compared at different steps.

## 3. The register DOES shift — and this reverses sweep8

sweep8 concluded "the model never compresses its words": function-word density
*rose* 42.4→45.5, copulas *rose* 56.2→62.6, arrows *fell* 0.74→0.57, article-drop
*fell* 7.1%→0%. Every one of those moves the other way here.

Step 1-8 → steps 1593-1600:

| arm | fn% | cop/1k | arrows/1k | article-drop (n) |
|---|---|---|---|---|
| s23-l1e4-t10 | 49.2 → **39.1** | 60.0 → 44.4 | 1.78 → 4.14 | 0.069 → 0.359 (39) |
| s23-l1e4-t12 | 49.2 → **39.7** | 59.1 → 49.3 | 1.79 → 3.66 | 0.057 → **0.612** (49) |
| s23-l1e4-t15 | 49.0 → 42.6 | 58.6 → 49.9 | 2.08 → 3.72 | 0.000 → 0.194 (31) |
| s23-l2e5-t10 | 49.2 → **38.4** | 60.5 → 44.4 | 1.53 → 4.09 | 0.000 → **0.694** (98) |
| s23-l2e5-t12 | 49.3 → 47.9 | 59.6 → 57.4 | 1.79 → 1.33 | 0.043 → 0.183 (82) |
| s23-l2e5-t15 | 48.9 → 42.7 | 57.6 → 47.5 | 1.64 → 3.24 | 0.095 → **0.547** (53) |
| s24-ctrl | 49.0 → **39.5** | 57.6 → 40.3 | 1.79 → **8.58** | 0.080 → 0.229 (35) |
| s24-cispo | 48.7 → 46.9 | 58.5 → 62.7 | 2.13 → 4.12 | 0.034 → 0.045 (22) |
| s24-hinge | 49.3 → **38.3** | 58.1 → 47.0 | 1.75 → 4.41 | 0.000 → 1.000 (7) |

Function words fall 6-11 points in 7 of 9 arms, copulas fall 10-17, arrows rise
2-5×, and article-drop rises from ~5% to 18-69% at usable denominators (n=49-98).
That is a coherent telegraphic shift: "Since sum is even" for "Since the sum is
even".

**But it is not attributable to λ or T.** The largest article-drop (0.694, n=98)
is `s23-l2e5-t10` — the *mildest* cell, λ=2e-5 / T=1.0, which barely compressed
(2172→1897 words). The shift tracks training duration far more than either swept
axis. Anything claiming λ or T *causes* illegibility is not supported here.

Null results worth keeping: abbreviations stay ~0 (0.00-0.10/1k; no `s.t.`,
`w/`, `wlog`), and MSTTR is flat at 0.45-0.51. So this is article/copula dropping
and symbol substitution, **not** a note-taking register.

## 4. CISPO is the best single change tested

Against its simultaneous matched control, at the endpoint:

| | cond | tok | fn% | trunc |
|---|---|---|---|---|
| s24-ctrl | 0.709 | 1138 | 39.5 | 0.000 |
| s24-cispo | **0.759** | **1029** | 46.9 | 0.004 |

Higher accuracy **and** shorter. Motivated by sweep22: entropy spanned 2.7×
across the clip 2×2 while `pg_clipfrac` stayed under 1%, i.e. the few clipped
tokens are rare but carry the entropy. CISPO keeps every token's gradient
(`-sg(clip(ratio))·A·log_prob`) instead of zeroing the clipped ones.

Note it also *resisted* the register shift (fn% 46.9 vs control 39.5, copulas
62.7 vs 40.3). So on this evidence the register drift and the accuracy decline
are the same phenomenon, and the fix for one is the fix for the other — which
argues the drift is degradation, not compression.

`pg_loss` is not comparable across loss modes (CISPO carries an explicit
`log_prob` factor; −0.048 vs −0.0026 is structural). Gradients match to first
order at ratio≈1; use `grad_norm` for cross-mode comparison.

## 5. The hinge failed, and my reasoning for it was wrong

Hypothesis: with Dr. GRPO, a uniformly-correct group has reward variation only
from −λ·tokens, so the shortest completion always gets positive advantage
regardless of λ's magnitude — a relative pressure that ignores `acc > λ·len` and
grows as accuracy rises. Fix: charge only tokens above L0=1500, removing the
gradient below the floor.

Result: the arm ran *through* the floor to 365 words (~820 tokens) and accuracy
halved to 0.391 — the worst outcome of the nine. Below L0 the length term
contributes no gradient at all, so whatever drove that compression was never λ.
The hypothesis is refuted and the intervention actively harmed.

Open question this leaves: what does drive compression once the length penalty
is flat? Candidates not yet separated — `answer_penalty` still active, or
correctness itself favouring brevity once the policy is competent, or plain
drift under low entropy (hinge ran at entropy 0.475 vs control 0.894).

## 6. What to run next

1. **Adopt CISPO** as the default policy loss. Best accuracy/length trade of
   anything tested, and it needs no new hyperparameters (reuses clip_ratio_high).
2. **Separate register drift from degradation.** The cleanest test: measure the
   legibility suite at matched *accuracy* rather than matched step. If the
   telegraphic shift survives at equal accuracy, it is compression; if it only
   appears where accuracy has fallen, it is degradation wearing compression's
   clothes.
3. **Kill the hinge line.** Refuted.
4. λ=2e-4 is now worth one arm: λ=1e-4 survived comfortably, and the
   break-even table says 2e-4 is marginal-but-viable at these lengths.
