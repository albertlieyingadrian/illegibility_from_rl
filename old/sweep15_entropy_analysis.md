# sweep15/16 — the entropy-collapse diagnosis is wrong

All arms: Qwen3-1.7B, λ=3e-4, lr=3e-6, filtered data (6,105 problems), boxed-only
prompt, answer_penalty=2e-3, `norm_adv_by_std_in_grpo=false`, 300 steps.

Every number below is a 6-step window (~1536 completions). Single steps are 16
prompts and carry ±0.2 noise; earlier readings in this project that used single
steps overstated both the peak and the shape of the decline.

## Result: every arm collapses

Accuracy by step:

| step | baseline s1 | baseline s2 | ent 0.001 | ent 0.002 |
|------|------------|-------------|-----------|-----------|
| 45   | 0.809      | 0.815       | 0.134     | —         |
| 97   | 0.684      | 0.626       | 0.719     | 0.680     |
| 145  | 0.622      | 0.558       | 0.680     | —         |
| 195  | 0.570      | 0.494       | 0.595     | —         |
| 253  | 0.279      | —           | 0.333     | —         |
| 300  | —          | 0.253       | 0.233     | —         |

`baseline s2` is the `repeat_penalty=0.5` arm, which turned out to be a no-op
(below) and therefore serves as a second baseline seed. The seed-to-seed spread
(0.058-0.076 at matched steps) is as large as the entropy arm's apparent
advantage, and the final values are indistinguishable: 0.233 vs 0.253.

## Why this falsifies the hypothesis rather than being a null result

The intervention demonstrably worked on the quantity it targets. verl only
computes entropy when `entropy_coeff != 0`, so the original baseline logged
none; a probe run with `actor.calculate_entropy=true` and `entropy_coeff=0`
recovers it without touching the loss:

- baseline probe: entropy 0.008 by step 45, then **0.001 flat** to step 300
- entropy_coeff=0.001: entropy **0.24-0.30 sustained** across the whole run

Entropy was held 200x above the collapsing baseline and accuracy still went
0.719 -> 0.233. Entropy collapse is a correlate of the decline, not its cause.

Repetition fails the same test in the same run: loops *fell* from 0.078 to
0.012 while accuracy fell 0.719 -> 0.333. The earlier claim that loop rate
"tracks the accuracy decline" was a correlation read off a single run.

## Length is not the explanation either

The natural fallback — λ=3e-4 sits above break-even, so trading accuracy for
brevity is correct optimization — is ruled out by the λ=1e-5 run, where the
length incentive is negligible (1e-5 x 4500 = 0.045 reward):

- length barely moves: 4994 -> 4490 by step 97 (~10%)
- accuracy still collapses: 0.92 (step 45) -> 0.07 (step 285), the worst final
  accuracy of any λ tested
- reward itself declines (0.677 -> 0.627), so this arm is not successfully
  optimizing anything

So the degradation is λ-independent. Not entropy, not repetition, not length.
Leading remaining suspect: there is no KL anchor anywhere in the config
(`use_kl_loss=False`, no KL penalty), so nothing bounds drift from the base
policy over 300 steps. Untested.

## Dose-response for the entropy bonus

| coeff | outcome |
|-------|---------|
| 0.001 | entropy 0.24-0.30, trajectory oscillates violently (len 5112 -> 728 -> 3765 -> **61** -> 3566), final acc 0.233 |
| 0.002 | healthy through step 97 (acc 0.680, len 2345) — matches baseline, no benefit |
| 0.004 | runaway: entropy -> **11.6**, acc 0.000, opener diversity 1.000 |
| 0.01  | runaway: acc 0.031, opener diversity 1.000 (stopped early) |

Opener diversity near 1.0 means every completion starts differently — noise,
not diversity. Usable range is ~0.001-0.002, and neither dose changes the
endpoint.

## `repeat_penalty` was a no-op, and the metric was why

`_repeat_fraction` divides repeated k-grams by response length, so one 12-gram
cycling 16x inside a 4000-token response scores ~0.02. Measured over 256
completions: p50 0.008, **p100 0.14**. At coefficient 0.5 that is ≤0.07 reward
for the single worst completion, against a λ·len cost near 1.0 — invisible.

Replaced with `_loop_severity` (reward.py), which counts repeats of the worst
single 12-gram (3 free, ramping to 1.0 at 13) and is undiluted by length. Same
rollouts: 21.5% nonzero, mean 0.066, max 1.0, and the top offender is a genuine
loop (an inclusion-exclusion fragment repeated 16x). Running as `loop1p0`;
healthy at step 83 (acc 0.710) but too early to read.

## sweep17 (clip-higher) — and the actual explanation

verl implements clip-higher for real (`core_algos.py:1589`,
`torch.clamp(ratio, 1-clip_ratio_low, 1+clip_ratio_high)`), but it is inert in
this config: `pg_clipfrac` is 0.005 flat for 300 steps and `pg_clipfrac_lower`
is exactly 0, because `ppo_mini_batch_size == prompts_per_update` gives one
gradient step per rollout batch, so the PPO ratio is ~1 by construction.

Three arms, all λ=3e-4/lr=3e-6: `cliphi` (ε_high=0.28), `mb4-cliphi` and
`mb4-sym` (`ppo_mini_batch_size=4`, i.e. 4 gradient steps per batch, to make
clipping bind). All three collapsed to empty responses — `cliphi` reached
length 11 by **step 20**; `mb4-sym` reached length 1. Note `mb4-*` count one
"step" per mini-batch, so their step numbers are ~4x inflated.

**The reward trace explains every result in this document:**

| policy | measured mean reward |
|--------|---------------------|
| λ=3e-4 reasoning (baseline, all steps) | −1.10 → −0.20 → −0.24, **always negative** |
| collapsed / empty (probe, cliphi, mb4-sym) | −0.015 → **+0.05** |

At λ=3e-4 the empty policy earns *more* reward than the reasoning policy, by
0.2-0.4. Collapse is not a pathology, an optimization failure, or entropy
loss — **it is the global optimum of the reward we specified**, and every run
is correctly climbing toward it. The only variable across runs is how many
steps the optimizer needs to find it (20 for `cliphi`, ~45 for the probe, ~250
for the two gradual baselines).

This supersedes both earlier diagnoses. No optimizer-side intervention
(entropy bonus, clip-higher, KL anchor) can prevent it, because none of them
changes which policy has the highest reward. That also retracts the
"λ-independent degradation" claim above: at low λ the same crossing happens by
a different route — length grows into the 8192 cap (λ=1e-5: 3128 → 7282
tokens) and truncation destroys accuracy until reasoning stops paying.

Break-even (`acc > λ·len`) at peak vs final, from the λ ladder:

| λ | peak | final |
|------|--------------------|--------------------|
| 1e-5 | 0.92 vs 0.031 WINS | 0.07 vs 0.073 LOSES |
| 2e-5 | 0.87 vs 0.071 WINS | 0.30 vs 0.083 WINS |
| 4e-5 | 0.86 vs 0.136 WINS | 0.32 vs 0.215 WINS |
| 7e-5 | 0.89 vs 0.232 WINS | 0.19 vs 0.272 LOSES |
| 1e-4 | 0.95 vs 0.266 WINS | 0.08 vs 0.310 LOSES |
| 2e-4 | 0.88 vs 0.683 WINS | 0.25 vs 0.531 LOSES |
| 3e-4 | 0.96 vs 0.719 WINS | 0.24 vs 0.656 LOSES |

Only 2e-5 and 4e-5 still have reasoning ahead at step 285, and they have the
two best final accuracies (0.30, 0.32). Using 6-step windows instead of single
steps, λ=3e-4 is already reward-negative at its peak (0.809 vs 1.115).

### Implication for the reward design

A linear `-λ·tokens` term always makes "emit nothing" a fixed point worth ~0,
so it wins as soon as accuracy drops below λ·len. A hinge fixes this:

    score = correct - λ * max(0, tokens - L0)

Reasoning up to L0 is free, so a correct 2500-token answer scores 1.0 against
the empty policy's 0 and the give-up attractor stops being competitive, while
length beyond L0 is still bounded. Untested.

## Caveat: λ=3e-4 looks bistable across seeds

The baseline probe collapsed far harder than either real baseline — length 10
by step 45, reward frozen at -0.015 for 250 steps, accuracy 0.000 — despite an
otherwise identical config. `loop1p0` carries the same `calculate_entropy=true`
flag and is normal at step 83, so the flag is probably not the cause and this
is seed variance near the λ cliff. Not confirmed (n=1). It does mean
single-run comparisons at this λ should be treated with suspicion; the two-seed
baseline above exists for that reason.
