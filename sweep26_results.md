# sweep26: the lambda sweep, with a control and a matched holdout

Five arms, Qwen3-1.7B, 1,600 updates each. Recipe fixed at what sweeps 19-25
established:

```
lr 1e-6 · T 1.0 · CISPO · clip_ratio_high 0.28 · ppo_mini_batch 4
Dr. GRPO · answer_penalty 2e-3 · 8192 cap
pool v2: 4,377 problems banded 1-7/8 @8k -> 3,877 train + 500 matched holdout
```

lambda in {0, 2e-5, 5e-5, 1e-4, 1.5e-4}. lambda=0 is the register control that
every earlier sweep lacked.

Two metric decisions matter and both reverse earlier conclusions:
**RAW accuracy** (truncated = wrong) not conditional -- cond_acc conditions on the
non-truncated population, which grows as truncation falls, so it drops
mechanically while the model improves. And **pooled windows** (3 x 8 steps =
1,536 completions) not single windows, which swing +/-0.1.

## 1. Accuracy is flat to lambda=1e-4, then falls off a cliff

Held-out RAW accuracy, n=2000 per point, 500 unseen distribution-matched problems:

| step | 0 | 2e-5 | 5e-5 | 1e-4 | 1.5e-4 |
|---|---|---|---|---|---|
| 400 | 0.653 | 0.692 | 0.657 | 0.642 | 0.548 |
| 800 | 0.696 | 0.710 | 0.675 | 0.604 | 0.606 |
| 1200 | 0.719 | 0.668 | 0.690 | 0.668 | 0.623 |
| **1600** | **0.720** | 0.671 | 0.668 | **0.724** | **0.486** |

Held-out mean tokens at step 1600: **4553 / 3714 / 3562 / 2886 / 1324**.

**lambda=1e-4 buys 37% compression at zero accuracy cost** (0.724 vs 0.720, SE
0.010). lambda=1.5e-4 is past the cliff: -0.234, ~23 SE, and it compressed
hardest in the final 400 steps (2202 -> 1324 tokens) while losing 0.14 accuracy.

The curve is NOT monotone -- 2e-5 (0.671) and 5e-5 (0.668) sit below 1e-4 (0.724),
and 5e-5 vs 1e-4 were the same launch batch, so that is run-level training noise
at n=1 per lambda, not a lambda effect. Defensible claim: **flat from 0 to 1e-4,
cliff between 1e-4 and 1.5e-4.** Do not claim 1e-4 beats 2e-5.

## 2. THE ANSWER: at matched capability, compression is NOT illegibility

Pooled, n=1536 per arm, steps 801-808 + 1201-1208 + 1593-1600:

| arm | words | RAW | fn% | cop/1k | arrows/1k | abbrev/1k | w/sent | artdrop (n) |
|---|---|---|---|---|---|---|---|---|
| lambda=0 | 2243 | 0.688 | 48.2 | 65.0 | 2.76 | 0.00 | 9.9 | 0.185 (157) |
| 2e-5 | 1898 | 0.693 | 48.0 | 69.1 | 3.35 | 0.00 | 9.4 | 0.171 (123) |
| 5e-5 | 1684 | 0.676 | 46.0 | 52.8 | 3.61 | 0.00 | 9.1 | 0.237 (93) |
| **1e-4** | **1281** | **0.684** | 45.6 | 57.7 | 4.12 | 0.00 | 10.3 | 0.138 (159) |
| 1.5e-4 | 861 | 0.551 | 45.0 | 49.8 | 6.55 | 0.00 | 9.6 | 0.195 (41) |

lambda=0 through 1e-4 have **identical accuracy** (0.676-0.693) while length falls
**43%**. So this is the comparison the project has wanted since sweep5: same
capability, very different length. At matched capability, lambda=1e-4 vs lambda=0:

- words           2243 -> 1281   (**-43%**)
- function words  48.2 -> 45.6   (-2.6 points, -5% relative)
- copulas         65.0 -> 57.7   (-11%)
- arrows/symbols  2.76 -> 4.12   (+49%, but ~1 extra arrow per 250 words)
- abbreviations   0.00 -> 0.00   (**zero**; no `s.t.`, `w/`, `wlog`, `iff`)
- words/sentence  9.9  -> 10.3   (no change)
- article-drop    0.185 -> 0.138 (**DOWN**)

**The model compresses by deleting content, not by changing register.** Only
symbol substitution moves meaningfully, from a low base. Nothing here is a
note-taking register.

## 3. The telegraphic drift was the OPTIMIZER, not the length penalty

sweep23's headline was function words 49 -> 38 and article-drop 5% -> 69%,
reversing sweep8. Pooled over the same three mature windows:

| | fn% | article-drop (n) |
|---|---|---|
| s23-l2e5-t10 (vanilla clip) | 43.3 | **0.416** (214) |
| s23-l1e4-t12 (vanilla clip) | 42.7 | **0.472** (89) |
| s23-l2e5-t15 (vanilla clip) | 44.6 | **0.425** (113) |
| s26 lambda=0..1e-4 (CISPO) | 45.6-48.2 | **0.138-0.237** |

The drift is real in vanilla-clip runs and **largely absent under CISPO**, at
every lambda including lambda=0. Consistent with s24, where CISPO scored
artdrop 0.045 against its matched control's 0.229 while also being +0.047 more
accurate.

So the telegraphic shift tracks the optimizer, not the compression. It is a
symptom of the same thing CISPO fixes -- which also means the s23 numbers should
not be cited as evidence that length penalties cause illegibility.

Single-window caveat that mattered: the 0.694 artdrop headline was one 8-step
window; pooled it is 0.416.

## 4. Bottom line for the research question

With the best-known recipe, a token-level length penalty compresses CoT by up to
43% at no capability cost and produces **no meaningful illegibility**. Pushing
past the cliff (1.5e-4) does move the register more (arrows 6.55, fn% 45.0) but
buys it with a 0.234 accuracy collapse -- i.e. the illegibility you can get this
way is degradation, not compression.

If illegibility is the goal, per-token length pressure alone does not appear to
be the mechanism. Candidates not yet tried: penalising legibility directly (an
LLM-judge or n-gram-familiarity term), much longer horizons (10k+ steps, now
known not to rot capability), or a larger model with more headroom to invent
notation.

## 5. Operational notes

- Volume filled mid-sweep (ENOSPC) and killed 3 arms; relaunched as `s26b-*`.
  Fixed by weights-only checkpoints (`save_contents=[model,extra]`) and
  save_freq 200: ~27GB/run instead of ~1.2TB.
- lambda=0 did NOT degenerate (5097 tokens, trunc 0.172, entropy 0.258), unlike
  sweep19's lambda=0 at lr 3e-6. The recipe holds without any length pressure.
- Batch confound: lambda 0 and 2e-5 ran ~2 days before the other three, and
  `data.seed` is None. 5e-5/1e-4/1.5e-4 are mutually matched; the two controls
  are not strictly matched to them.
