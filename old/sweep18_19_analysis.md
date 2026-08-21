# sweep18/19 — two opposite failure modes, and what actually fixes them

Qwen3-1.7B, filtered data (6,105 problems), boxed-only prompt,
answer_penalty=2e-3, `norm_adv_by_std_in_grpo=false`, 300 steps, 8192 cap.

All accuracies are **conditional on not truncating** (`acc | response < 8192`)
over 4-5 step windows (~1000-1300 completions). Raw accuracy conflates "reasons
worse" with "ran past the context cap": measured `acc | truncated` is 0.000-0.073,
so a truncated response scores zero regardless of the quality of its reasoning.
Single windows swing ~0.1 and flipped the sign of the sweep18 comparison twice;
only matched-center trajectories are trustworthy here.

## sweep19: lr ladder at λ=0

No length penalty at all, so nothing bounds growth.

| lr | c135 | c165 | slope |
|------|-------|-------|--------|
| 1e-6 | 0.861 | 0.844 | −0.017 |
| 2e-6 | 0.843 | 0.740 | −0.103 |
| 3e-6 | 0.758 | 0.697 | −0.061 |
| 5e-6 | 0.566 | dead  | — |
| 1e-5 | dead  | dead  | — |

**The λ=0 failure mode is repetition.** At step ~165, 5e-6 and 1e-5 have a
12-gram repeated 5+ times in **96-97%** of completions, mean length at the 8192
cap, and 66-79% truncation, giving raw accuracy ~0.10. The loops inflate length
until everything truncates, and truncated responses score zero.

lr does not set instantaneous quality — at step 60 all of 1e-6..5e-6 were
indistinguishable (0.848-0.868). It sets the **onset and slope of degeneration**.
1e-6 is the only lr still stable at step 165.

Note this means every run in sweep15/16/17 (lr=3e-6) was in the degrading regime.

## sweep18: entropy bonus at λ where collapse is NOT reward-rational

`entropy_coeff=0.001` vs matched controls launched simultaneously (data order is
unseeded — `data.seed: None` — so an old run is not a valid control).

Conditional-accuracy difference, ent − ctrl:

| center | 45 | 75 | 105 | 135 | 165 |
|--------|-----|-----|-----|-----|-----|
| λ=2e-5 | +0.009 | −0.040 | −0.009 | +0.036 | +0.065 |
| λ=4e-5 | +0.031 | +0.014 | +0.044 | +0.075 | **+0.220** |

**The effect is real and time-dependent.** Approximately zero before step ~105,
growing steeply after. Measuring only through c135 gives a pooled +0.020 and
reads as null — which is exactly the error made mid-investigation. The bonus
suppresses repetition, repetition is what kills these runs, and repetition does
not dominate until late.

Secondary channel, loop rate and truncation at step ~175-200:

| arm | loop | trunc | len |
|-----|------|-------|-----|
| λ=2e-5 ent | 0.317 | 0.111 | 4219 |
| λ=2e-5 ctrl | 0.661 | 0.289 | 5546 |
| λ=4e-5 ent | 0.408 | 0.266 | 4997 |
| λ=4e-5 ctrl | 0.897 | 0.479 | 6190 |

Caveat: both arms run at lr=3e-6, now known to be degrading. The entropy effect
is measured on top of a large lr effect; a clean test needs lr=1e-6.

## Reconciling with sweep15 (entropy did nothing at λ=3e-4)

Not a contradiction — the two λ regimes have **opposite** pathologies:

| regime | failure | why entropy helps or not |
|--------|---------|--------------------------|
| λ ≥ 2e-4 | give-up attractor: empty policy out-rewards the reasoning policy by 0.2-0.4, so collapse is the reward optimum | no optimizer-side lever can beat a misspecified argmax; entropy held 200x above baseline changed nothing |
| λ ≈ 0 | repetition → length explosion → truncation → zero score | entropy attacks this mechanism directly; +0.065 to +0.220 by step 165 |

This also corrects the sweep15 claim that "repetition is a correlate, not a
cause." That was right for λ=3e-4 (loops *fell* 0.078 → 0.012 while accuracy
fell) and wrong as a general statement: at λ=0 repetition is plainly the driver.

## Current best configuration

lr=1e-6, λ in the 2e-5..4e-5 band, entropy_coeff=0.001, answer_penalty=2e-3.
λ must be low enough that reasoning still out-earns giving up at the operating
length (`acc > λ·len`) and high enough to bound the repetition-driven length
explosion. The 8192 cap is doing a lot of hidden work in every measurement here.
