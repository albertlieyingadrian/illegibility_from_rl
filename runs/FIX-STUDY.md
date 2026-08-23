# Fix study: four conditions x 3 seeds against the k=23 divergence (2026-08-23)

240 updates each, base recipe (lambda=1e-4, ppo_mini_batch_size 4). Three
conditions at staleness 23 (C=96, k=23) plus a low-staleness reference.
Divergence is unambiguous per run: healthy arms top out at max grad_norm 0.79,
diverged arms at 1400-11600.

## Result

| condition | diverged | max grad_norm (3 seeds) | max ppo_kl | eval acc @240 |
|---|---|---|---|---|
| `fix-none` (unchanged, k=23) | **3/3** | 2543 / 9789 / 3820 | 17.5-19.9 | 0.000 x3 |
| `fix-dppotv` (k=23) | **0/3** | 0.57 / 0.79 / 0.42 | 0.002-0.004 | **0.714 / 0.709 / 0.713** |
| `fix-bypassoff` (k=23) | **3/3** | 11556 / 2254 / 1420 | 0.000 | 0.000 x3 |
| `fix-lowk` (k=0.5) | **0/3** | 0.48 / 0.59 / 0.47 | 0.0013-0.0014 | 0.661 / 0.668 / 0.669 |

**DPPO-Binary-TV fixes it completely.** 0 of 3 at the staleness where the
unchanged recipe fails 3 of 3, with grad_norm and ppo_kl at low-staleness
levels despite k=23. This also settles the previous sweep's ambiguity: k=23
diverges 4/4 including stale-k23, so it was never a coin flip -- the earlier
"~50% and independent of k" reading was wrong.

**And dppo_tv is MORE accurate than the low-k reference**, 0.709-0.714 against
0.661-0.669, every seed above every seed. That is ~2x the eval SE of 0.02.
Confounded, though: it compares dppo_tv at k=23 against cispo at k=0.5, so
loss and staleness move together. Separating them needs dppo_tv at k=0.5.

## `bypass_mode: False` is actively harmful -- retracted

It diverged 3/3, EARLIER than the unchanged recipe (grad_norm>1 at updates
65/66/82 versus 113/145/109) and harder (11556 vs 2543).

The diagnosis is exact: `actor/ppo_kl` and `actor/pg_clipfrac` are identically
0.0 across all 239 steps, every seed. With `require_batches: 1` there is ONE
minibatch per anchor, and the decoupled path recomputes `old_log_prob` with the
training engine at the very weights it then differentiates from -- so
`log_prob == old_log_prob` exactly and the ratio is identically 1. CISPO's clip
never engages, and there is **no importance correction of any kind**: k=23
data is treated as perfectly on-policy.

That is why verl's fully-async recipe defaults `bypass_mode` to True. Setting
`old_log_probs = rollout_log_probs` is not a shortcut, it is what makes the
ratio mean anything at require_batches=1. The kernel-mismatch bias floor it
carries is the price of having a correction at all.

Corollary: the ppo_kl guard is BLIND under bypass_mode=False, since ppo_kl is
structurally zero there.

## The ppo_kl guard works, with a caveat

Lead over the first `grad_norm > 1`, on the three arms that diverged with a
live ratio:

| run | alarm @ | grad_norm>1 @ | lead |
|---|---|---|---|
| fix-none-s1 | 87 | 113 | 26 updates |
| fix-none-s2 | 112 | 145 | 33 updates |
| fix-none-s3 | 103 | 109 | **6 updates** |

Two comfortable margins and one thin one, so treat 0.01 as a floor rather than
a safe threshold. It is free and it fired on every live-ratio divergence.

## Speed

dppo_tv at k=23 ran 154-295 upd/h against fix-lowk's 121-127. Treat these as
indicative only: twelve runs shared the cluster, and the spread within
fix-dppotv (295 / 287 / 154) is far wider than the spread within fix-lowk
(127 / 123 / 121), which is contention, not a property of the arm.

## What this changes

`loss_mode: dppo_tv` removes the staleness ceiling entirely at 240 updates, so
the async operating point is no longer a stability/speed tradeoff. Before
adopting it as the recipe:

1. It changes the loss. Every lambda, legibility and compression result in this
   project was measured under cispo. Re-validate before comparing across.
2. 240 updates. The real runs are 800-1600, and arXiv 2602.04879's argument is
   that unconstrained methods diverge eventually, not immediately.
3. The accuracy gain is confounded with staleness. Run dppo_tv at k=0.5 and
   k=8 to separate the loss from the operating point.
