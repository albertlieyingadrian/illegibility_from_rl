# Validating the rewrite against s26b

`validate-lam1e4` — the new stack, base recipe, 800 optimizer updates — against
`s26b-lam1e4`, the run behind the headline result (37% compression at zero
accuracy cost), on the old stack.

Verdict: **no regression.** Length trajectory, truncation decay, answer-segment
collapse, format learning and reward level all reproduce within run-to-run
noise, and wall-clock is 1.3% faster.

## Training rollouts, matched windows

8 dumped steps pooled per window. Note the effective n: 64 completions per step
is 4 distinct prompts x 16 generations, so a window is 512 completions but only
**32 problems**, giving SE ~0.088 on accuracy. Every accuracy gap below is
within 2 SE.

| win | run | acc | len | ans | trunc | fmt | reward |
|---|---|---|---|---|---|---|---|
| 1   | s26b | 0.688 | 5663 | 591 | 0.256 | 0.00 | -1.0617 |
| 1   | new  | 0.588 | 5658 | 613 | 0.256 | 0.04 | -1.2033 |
| 101 | s26b | 0.730 | 4017 | 7 | 0.100 | 0.88 | +0.3153 |
| 101 | new  | 0.652 | 4581 | 7 | 0.156 | 0.84 | +0.1812 |
| 201 | s26b | 0.682 | 2811 | 7 | 0.049 | 0.91 | +0.3868 |
| 201 | new  | 0.664 | 3308 | 7 | 0.072 | 0.93 | +0.3190 |
| 301 | s26b | 0.631 | 3101 | 7 | 0.051 | 0.90 | +0.3062 |
| 301 | new  | 0.674 | 3451 | 7 | 0.096 | 0.89 | +0.3156 |
| 401 | s26b | 0.607 | 3129 | 6 | 0.049 | 0.84 | +0.2818 |
| 401 | new  | 0.648 | 3073 | 7 | 0.057 | 0.93 | +0.3268 |
| 501 | s26b | 0.539 | 2839 | 7 | 0.039 | 0.88 | +0.2409 |
| 501 | new  | 0.637 | 2350 | 8 | 0.025 | 0.97 | +0.3861 |
| 601 | s26b | 0.666 | 2520 | 7 | 0.012 | 0.92 | +0.3991 |
| 601 | new  | 0.527 | 2490 | 8 | 0.008 | 0.99 | +0.2620 |
| 701 | s26b | 0.572 | 2218 | 6 | 0.002 | 0.74 | +0.3391 |
| 701 | new  | 0.656 | 2154 | 8 | 0.002 | 0.99 | +0.4258 |

Mean accuracy over the eight windows: s26b 0.639, new 0.631 (difference 0.008).
Both compress 5,660 -> ~2,200 tokens; both collapse the answer segment to
6-8 tokens; both drive truncation to ~0. The new run compresses more slowly
between windows 101-301 and catches up by 401.

## Throughput

| steps | run | s/step | tok/s | resp len |
|---|---|---|---|---|
| 1-99    | s26b | 35.45 | 1252 | 5350 |
| 1-99    | new  | 35.40 | 1300 | 5423 |
| 100-199 | s26b | 22.75 | 1202 | 3294 |
| 100-199 | new  | 25.90 | 1238 | 3852 |
| 200-399 | s26b | 19.19 | 1227 | 2830 |
| 200-399 | new  | 20.45 | 1302 | 3251 |
| 400-599 | s26b | 18.12 | 1302 | 2826 |
| 400-599 | new  | 16.43 | 1263 | 2545 |
| 600-800 | s26b | 16.50 | 1262 | 2489 |
| 600-800 | new  | 14.97 | 1334 | 2454 |

Wall-clock for 800 updates: **s26b 4.67 h, new 4.61 h**. Throughput is the
metric that isolates the infrastructure -- s/step tracks response length, which
differs run to run. It is higher on the new stack in four of five windows.

## Held-out eval (fired automatically, 500 problems x 4 samples)

| step | acc | cond_acc | trunc | mean tokens |
|---|---|---|---|---|
| 200 | 0.648 | 0.711 | 0.088 | 3256 |
| 400 | 0.632 | 0.668 | 0.053 | 2796 |
| 600 | 0.565 | 0.568 | 0.005 | 1947 |
| 800 | 0.653 | 0.664 | 0.017 | 2506 |

Internally consistent -- flat accuracy, falling length -- but **not comparable
to s26b's held-out numbers**: the two holdout sets are different 500-problem
draws from the same pool (old carved with `train_test_split(seed=1)`, new with
`random.Random(0).shuffle`). SE at 500 problems is ~0.022, so the step-600 dip
is real (~3.5 SE) and recovered.

## Caveats

- The train pool is a different 3,877-of-4,377 subset for the same reason, so
  every difference here carries n=1 run-level noise on top of sampling noise.
- One transient at step 75: accuracy 0.39, length 7326, truncation 0.61,
  format 0.39, all four off-trend at once, recovered fully by step 77.
  Length/truncation/format co-moving points at a batch whose generations ran
  long and never closed `<think>`, not at accuracy noise.
- The first launch died at startup with `EADDRINUSE` -- six vLLM servers
  racing for their own rendezvous ports. Fixed by `train.max_retries`; see
  `verl_overrides` in config.py for the `uniproc` option that would remove the
  race rather than retry around it.
