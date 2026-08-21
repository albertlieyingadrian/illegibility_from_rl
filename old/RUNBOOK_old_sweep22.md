# What we know about making a run not degenerate

Qwen3-1.7B, GRPO via verl `fully_async_policy`, olympiad integer-answer math.
Consolidated from sweeps 1-22. Confidence is marked per item.

## The recipe, as currently understood

```
algorithm.norm_adv_by_std_in_grpo = false      # Dr. GRPO
actor.optim.lr                    = 1e-6       # 2e-6 acceptable, 3e-6+ degrades
actor.ppo_mini_batch_size         = 4          # ONLY together with the clip change
actor.clip_ratio_high             = 0.28       # clip-higher ALONE, not clip_ratio_low
actor.clip_ratio_low              = 0.2        # leave at default
reward: correct - 2e-5*tokens - 2e-3*answer_tokens
data: the 6,105-problem filtered set, 8192 cap
```

**This configuration is stable across a full 6,400-prompt run** (`s22-hi`).
Conditional accuracy at 14 windows, n~1600 each (n~850 for the last):

| prompts | 1200 | 1800 | 2400 | 3000 | 3600 | 4200 | 4600 |
|---------|------|------|------|------|------|------|------|
| cond acc | 0.842 | 0.860 | 0.872 | 0.802 | 0.837 | 0.900 | 0.865 |
| loop     | 0.068 | 0.050 | 0.082 | 0.077 | 0.049 | 0.058 | 0.074 |
| len      | 3455 | 3435 | 3461 | 3300 | 3413 | 3325 | 3259 |

| prompts | 4800 | 5000 | 5200 | 5600 | 6000 | 6400 |
|---------|------|------|------|------|------|------|
| cond acc | 0.804 | 0.723 | 0.761 | 0.809 | 0.814 | 0.804 |
| loop     | 0.039 | 0.049 | 0.041 | 0.029 | 0.038 | 0.031 |
| len      | 3270 | 3206 | 3543 | 3146 | 3779 | 3423 |

First-half mean 0.849, second-half mean 0.797: a mild ~0.05 drift, no collapse.
Loop rate *improves* over the run (0.068 -> 0.031) and truncation *improves*
(0.106 -> 0.050); length is flat at ~3,450. None of the degenerative signature.

Endpoint comparison at 6,400 prompts: `hi` **0.804**, `lo` 0.562 (from 0.843),
`hilo` 0.499 (from 0.816). The mb=16 baseline `s21-base` ended at 0.029 raw
accuracy with 99% of completions looping and 74% truncating.

Caveat: n=1, and `data.seed` is unseeded, so a replicate is worth running.

WARNING on reading this metric: conditional accuracy swings ~0.09 window to
window even at n=1600. During this run the series 0.865 -> 0.804 -> 0.723 was
read as a confirmed decline; it recovered to 0.81 and held for another 1,400
prompts. **Three consecutive monotone points at n=1600 do not establish a
trend.** Use first-half/second-half means over a completed run instead.

`entropy_coeff=0.001` is deliberately *not* in the recipe: it helps at mb=16 but
was never tested on top of clip-higher, which already holds entropy near 0.7.

**clip_ratio_low is NOT recommended.** It looked strongest in one early window
(+0.128) but declines steadily to 0.562 by the end of the run. Same for the
combination (0.816 -> 0.499, with entropy running away to 2.7). Both keep loop
rates low (0.03-0.10) and fail anyway via length growth (3523 -> 4400+). Only
clip-higher alone holds length flat, which appears to be the mechanism.

## Missing DAPO components (verified against the verl 0.8.0 wheel)

DAPO is four techniques; we have two.

- **Clip-Higher** -- have it. eps_high=0.28 / eps_low=0.2 is DAPO's own value.
- **Token-level PG loss** -- already had it: `loss_agg_mode: 'token-mean'` is the
  default. NB this fixes loss *normalisation* across response lengths; it does
  NOT give token-level credit assignment, so the "filler reinforced as much as
  reasoning" problem is untouched by it.
- **Overlong Reward Shaping** -- MISSING, and the highest-value gap. Formula from
  `verl/experimental/reward_loop/reward_manager/dapo.py`:

      expected_len    = max_resp_len - overlong_buffer_len
      exceed_len      = valid_response_length - expected_len
      overlong_reward = min(-exceed_len / overlong_buffer_len * penalty_factor, 0)

  DAPO: max 20480, buffer 4096, penalty 1.0. Scaled to our 8192 cap: buffer
  ~1638, free below ~6550, ramping to -1.0 at the cap. Currently a correct
  8191-token response scores ~1.0 and an 8193-token one scores 0 -- a
  discontinuous full-reward cliff with no gradient warning the model off it.
  This is a real reward pathology, not just a measurement nuisance.
- **Dynamic Sampling** -- MISSING. verl 0.8.0's `filter_groups` is a config-only
  stub (2 refs, no implementation), so it needs custom work.

Also: DAPO uses 512 prompts x 16 generations = 8192 trajectories per step. We use
16 x 16 = 256, i.e. **32x smaller**, which plausibly drives both the instability
and the +/-0.09 measurement noise.

The late-run entropy creep under clip-higher is a documented DAPO failure mode,
not a defect here: CE-GPPO (arXiv 2509.20712) reports "DAPO exhibits an entropy
rebound in the later stage... a potential issue of over-exploration". Their fix
schedules gradient contributions from clipped tokens -- high entropy early,
converging later.

## 1. Dr. GRPO (`norm_adv_by_std_in_grpo=false`) — HIGH confidence

GRPO divides the group-centred reward by the group std. In any group where all
completions share a correctness value, the only reward variation is `-λ·tokens`,
so that division **cancels λ exactly** — measured: identical advantages to 4e-13
for λ=1e-5 versus λ=1e-3. Such groups were 40-60% early and 94% by step 90, so
an all-wrong group emitted full-strength, λ-independent "be shorter" gradient.
Setting this false was the first change that produced a non-collapsing run.

General lesson, which recurred three times: **a reward term that is constant
within a group is invisible to GRPO.** It killed λ in degenerate groups, made a
binary format penalty inert, and made `repeat_penalty` (mean 0.014, tail-only) a
no-op. Continuous terms with within-group variance survive.

## 2. Learning rate — HIGH confidence, with a caveat

At λ=0, conditional accuracy by lr (`acc | not truncated`):

| lr | step 60 | step 100 | step 165 |
|------|-------|-------|-------|
| 1e-6 | 0.868 | 0.889 | 0.844 |
| 2e-6 | 0.848 | 0.855 | 0.740 |
| 3e-6 | 0.866 | 0.808 | 0.697 |
| 5e-6 | 0.858 | 0.703 | dead  |
| 1e-5 | 0.729 | 0.549 | dead  |

lr does **not** set instantaneous quality — at step 60 everything from 1e-6 to
5e-6 was indistinguishable. It sets the **onset and slope of degeneration**.
5e-6 and 1e-5 end at 96-97% of completions containing a repetition loop.

Caveat: what actually matters is *number of optimizer updates*, not lr alone.
Dropping `ppo_mini_batch_size` to 4 quadruples updates per unit data and
accelerated collapse dramatically (`s22-sym` died at ~1,880 prompts).

## 3. λ (length penalty) — HIGH confidence, and it is a cliff not a slope

Reasoning must out-earn giving up: **`acc > λ·len`**. Above that, the empty
policy is the global optimum and *no optimizer-side fix can help*.

**Evaluate this at the INITIAL length, not the converged one.** This is easy to
get wrong and I got it wrong when picking λ for sweep23. The stable config's
*converged* operating point is 3,400 tokens at 0.85 accuracy, which makes λ=1e-4
look safe (cost 0.34 vs 0.85). But the run has to *survive the start*, where
measured length is 4,000-5,400 and raw accuracy is ~0.5-0.6 with truncation
included — cost 0.40-0.54 against ~0.55, i.e. sitting on break-even. λ has to be
paid in full from step 1, while the shortening that makes it affordable is what
the run is still trying to learn. Budget against `len` at initialisation:

| λ | cost @ 5,000 tok (start) | cost @ 3,400 tok (converged) |
|------|------|------|
| 2e-5 | 0.10 | 0.07 |
| 5e-5 | 0.25 | 0.17 |
| 1e-4 | 0.50 | 0.34 |
| 2e-4 | 1.00 | 0.68 |

- λ ≥ 2e-4: measured mean reward for the reasoning policy is **negative at all
  times** (−1.10 → −0.24) while collapsed/empty policies score **−0.015 to
  +0.05**. Collapse is not a pathology, it is the argmax. Runs found it in
  20-250 steps and froze there with zero entropy.
- λ = 0: nothing bounds length; repetition inflates it into the 8192 cap and
  truncated responses score zero.
- **Usable band: 2e-5 to 4e-5.** These were the only λ where reasoning still
  out-earned giving up at step 285.

The two failure modes are one process: loops → length growth → truncation →
accuracy collapse → `λ·len` now exceeds accuracy → give-up becomes optimal.
`s18-lam2e5-ent` showed both phases in a single run.

## 4. Forcing the answer into `\boxed{}` — HIGH confidence

`answer_penalty = 2e-3` per token of the post-`</think>` segment. Works:
compliance 2-12% → 94-97% by step 25, answer segment 450-670 tokens → 6-8.
With the format-checker bugs fixed, **100% compliance among non-truncated
responses, 0 genuine violations in 256**.

It is necessary, not decorative: the prompt-only control rises to 0.624 by step
10 then decays to **0.000 by step 40 and stays there**.

Use the continuous form, not a flat penalty. Not because flat cannot work — that
was never validly tested — but because the per-token version prices the thing we
actually care about (how much reasoning leaked out of the CoT) and always has
within-group variance. A flat penalty charges 1.0 for `The answer is \boxed{42}`,
which contains no proof and is harmless for our purpose.

## 5. Repetition loops are the dominant failure mode — HIGH confidence

Not "entropy collapse" in the abstract. Concretely the self-doubt spiral:

> step 20, worst 12-gram ×15: `methods that remain different even after any rotation of the tetrahedron are`
> step 168, worst 12-gram ×**126**: `But maybe the problem is considering numbers from 100 to 699? Wait,`

It is a **growing tail, not uniform decay** — the median response's worst-gram
count only moves 3 → 4, while the share of completions with a 12-gram repeated
5+ times goes 0.16 → 0.43 → 0.99.

Why RL amplifies it: GRPO broadcasts one sequence-level advantage to every
token, so a loop that co-occurs with a correct answer is reinforced exactly as
much as the reasoning is. There is no token-level credit assignment to
distinguish filler from signal.

## 6. Clip modification is the most effective intervention found — MEDIUM-HIGH

Requires `ppo_mini_batch_size < prompts_per_update`. With one gradient step per
rollout batch the sampling policy *is* the policy being updated, the PPO ratio is
≈1 by construction, and any clip-range change is inert (measured `pg_clipfrac`
0.005 flat, entirely from staleness).

At mini-batch 4, the clip bounds move entropy 2.7×:

| ε_low / ε_high | pg_clipfrac | entropy | loop @~2900 prompts |
|-----|-----|-----|-----|
| 0.2 / 0.2 (control) | 0.0063 | 0.135 | **0.990 (dead)** |
| 0.15 / 0.2 | 0.0094 | 0.306 | 0.094 |
| 0.2 / 0.28 | 0.0013 | 0.396 | **0.055** |
| 0.15 / 0.28 | 0.0031 | 0.474 | 0.034 |

Both levers raise entropy and compose on it -- but only clip-higher survives as
a long-run fix (see the top of this file: `lo` and `hilo` both decline steadily
despite their low loop rates). Entropy is the wrong endpoint to select on.

Note clipfrac stays under 1% in every arm. The clipped tokens are few but carry
the entropy, so a small clip rate with a large effect is exactly what the
mechanism predicts -- the "clipfrac is only 0.005, so the bound cannot matter"
argument is wrong and cost this project several sweeps.

**mini-batch 4 alone is worse than doing nothing** (control died at ~1,880
prompts). It is a package with the clip change.

Matched on prompts consumed (~2,900), the only apples-to-apples comparison —
note `s22-hi` took 4x more optimizer updates to reach the same data, which by
section 2 should handicap it:

| run | raw | trunc | cond | len\|ok |
|-----|-----|-------|------|---------|
| s21-base    | 0.739 | 0.124 | 0.844 | 3315 |
| s21-ent     | 0.767 | 0.104 | 0.856 | 3050 |
| s21-entloop | 0.757 | 0.111 | 0.851 | 3138 |
| **s22-hi**  | **0.829** | **0.059** | **0.880** | **3030** |

The conditional margin (+0.036) is *within* window noise — the same run measured
over steps 182-187 gave raw 0.596 versus 0.739 over 178-184, a 0.14 swing on
overlapping windows. The claim rests on the large gaps instead: loop rate 6.5x
lower (0.055 vs 0.359) and truncation 2x lower.

## 7. Entropy bonus — MEDIUM confidence, modest and late

`entropy_coeff=0.001` holds entropy at 0.21-0.31 against a collapsing baseline's
0.001 — a 200× difference that is mechanically real. But the accuracy benefit is
**time-dependent**: ~0 before step ~105, then growing (+0.065 at λ=2e-5, +0.220
at λ=4e-5 by step 165). Measuring early and concluding "null" is a trap we fell
into twice.

Dose response: 0.001-0.002 usable; 0.004 and 0.01 run away (entropy → 11.6,
accuracy → 0, opener diversity → 1.0, which is noise not diversity).

At λ=3e-4 it does nothing at all, because the give-up attractor kills you first.

## 8. What does NOT work

- **`repeat_penalty`** on fraction-of-repeated-k-grams: length-diluted, p100 was
  0.14 over 256 completions, so any usable coefficient is arithmetically a no-op.
- **`loop_penalty` alone** on worst-gram count: *harmful*. Ended as the worst arm
  in sweep21 (acc 0.305, loop 0.793 vs base 0.406/0.680). Combined with the
  entropy bonus it helps (best sweep21 arm), suggesting the policy needs added
  stochasticity to have somewhere to go when loops are taxed.
- **Binary `format_penalty`**: never validly tested; the only run using it
  collapsed for λ reasons. Deleted.
- **Off-policy staleness**: ruled out. Staleness is ≤1 parameter version,
  `use_rollout_log_probs=True` so the importance ratio genuinely corrects for it,
  `ppo_kl` ≈ 0.001 flat across a 10× lr range, `dropped_stale_samples` = 0.

## 9. Measurement discipline (learned the hard way)

- **Always report `acc | not truncated`.** A response cut off at 8192 has no
  `\boxed{}` and scores zero regardless of reasoning quality (`acc | truncated`
  measured 0.000-0.073). Raw accuracy conflates "reasons worse" with "runs
  longer" and reversed three separate conclusions in this project.
- **6-step windows minimum** (~1,536 completions). Single steps are 16 prompts,
  ±0.2 noise. Even at n=1,536, window-to-window swing is ~0.04.
- **Match on prompts consumed, not step index.** With mini-batch 4 the trainer
  step counter is 4× inflated.
- **Launch controls simultaneously.** `data.seed` is `None`, so every run draws a
  different data order; an old run is not a valid control. What looked like
  "seed bistability" was data-order variance.
- **Test interventions in the regime where the failure they target occurs.**
  Entropy bonus, clip-higher and loop penalty were each first tested at λ=3e-4,
  where the give-up attractor dominates and nothing could have worked. All three
  looked null. Two later proved effective.
- **Check that a term is arithmetically non-negligible before running it.**
  `repeat_penalty=0.5` delivered ≤0.07 reward to the worst completion against a
  λ·len cost near 1.0.

## 10. Open

- Nothing prevents degeneration; the best runs still have rising loop rates.
- Hinge reward `correct - λ·max(0, tokens - L0)` — removes the give-up fixed
  point while keeping compression pressure. Untested.
- KL anchor to the base policy: `use_kl_loss=False` everywhere so far, nothing
  bounds drift. Untested.
- Token-level credit assignment is the structural fix for the loop problem;
  everything we have is a workaround.
