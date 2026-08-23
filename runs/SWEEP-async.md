# Async / staleness sweep (2026-08-23)

Seven arms, identical except the `async` block: base recipe, lambda=1e-4,
`ppo_mini_batch_size: 4`, 240 optimizer updates, held-out eval at 120 and 240.

verl derives rollout concurrency as
`C = mini * require_batches * (staleness+1) * trigger_sync`, capped at a
hardcoded `n_replicas * 16 = 96`, and the trainer consumes `mini` prompts per
update, so `k = C/mini - 1` is the max age of a sample in optimizer updates.
All seven realised exactly the predicted C.

## Speed -- wall-clock to 240 updates

| arm | s | trig | rb | C | k | hours | upd/h | idle | tok/s | span | partial |
|---|---|---|---|---|---|---|---|---|---|---|---|
| stale-k8-sync2 | 3.5 | 2 | 1 | 36 | 8 | **0.71** | **340** | 0.099 | 3578 | 5 | 0.658 |
| stale-k8-tis   | 3.5 | 2 | 1 | 36 | 8 | 0.80 | 300 | 0.126 | 3444 | 5 | 0.666 |
| stale-k17-rb12 | 0.5 | 1 | 12 | 72 | 17 | 0.96 | 250 | 0.404 | 2567 | 0 | 0.000 |
| stale-k23      | 23 | 1 | 1 | 96 | 23 | 0.99 | 242 | 0.200 | 2080 | 98 | 0.809 |
| stale-k8       | 8 | 1 | 1 | 36 | 8 | 1.02 | 235 | 0.215 | 2924 | 14 | 0.878 |
| stale-k2       | 2 | 1 | 1 | 12 | 2 | 1.04 | 231 | 0.351 | 2414 | 4 | 0.490 |
| stale-k05      | 0.5 | 1 | 1 | 6 | 0.5 | 1.89 | 127 | 0.668 | 1249 | 2 | 0.034 |

Hours-to-240-updates, not updates/hour off a late window: step time scales with
response length, so a late window flatters whichever arm compressed most.

`span` is `fully_async/partial/max_partial_span` -- how many weight syncs the
longest single sequence survived. It is the empirical counterpart to k, and it
confirms the arms are doing what the formula says: k23 had a sequence span 98
parameter versions.

**Sync frequency, not concurrency, is the second-order lever.** stale-k8 and
stale-k8-sync2 have identical C and identical k; sync2 syncs half as often and
is 45% faster (0.71h vs 1.02h, idle 0.099 vs 0.215). That gap is verl's
per-sync overhead, which is where verl departs from PipelineRL: on sync verl
aborts in-flight requests, wipes the prefix cache, and resubmits
`prompt + partial` as a fresh generate call, so the partial sequence is fully
RE-PREFILLED under the new weights, plus a hardcoded 1s sleep per interrupted
request. PipelineRL instead continues from a stale KV cache.

## Degradation

| arm | acc@120 | acc@240 | len@240 | trunc@240 | outcome |
|---|---|---|---|---|---|
| stale-k17-rb12 | 0.697 | 0.703 | 3652 | 0.084 | clean |
| stale-k8-sync2 | 0.677 | 0.645 | 2990 | 0.047 | clean |
| stale-k2 | 0.676 | 0.643 | 2850 | 0.036 | clean |
| stale-k8 | 0.692 | 0.625 | 3166 | 0.096 | clean |
| stale-k05 | 0.684 | 0.477 | 2053 | 0.015 | clean (entropy collapse, see below) |
| stale-k23 | 0.630 | **0.000** | 5204 | 0.583 | **COLLAPSED at update 139** |
| stale-k8-tis | 0.653 | **0.000** | 8186 | 0.999 | **COLLAPSED at update 194** |

Both collapses share a signature: entropy falls first, then `ppo_kl` ramps two
orders of magnitude, then `grad_norm` explodes and responses run to the 8k cap.

    k23   upd136 ent=0.127 kl=0.036 gn=0.56  ->  upd145 ent=0.085 kl=0.602 gn=1.09
    tis   upd188 ent=0.116 kl=0.012 gn=0.56  ->  upd206 ent=0.359 kl=0.567 gn=6.76

### Among the survivors, k explains nothing

acc@240 correlates with response length at r=0.948 (n=5), and the CONTROL is
both the shortest and the least accurate. Whatever is moving accuracy at this
horizon is position on the compression curve, not off-policyness.

### The control's own seed variance exceeds every survivor difference

stale-k05 and validate-lam1e4 are the same config. At update 120 they are
indistinguishable (len 3133 vs 3129). By update 240 they are not:

| | upd 120 | upd 200 | upd 240 |
|---|---|---|---|
| stale-k05 | len 3133, ent 0.254 | len 2168, ent 0.131 | len 2225, ent **0.121** |
| validate-lam1e4 | len 3129, ent 0.280 | len 2759, ent 0.263 | len 2562, ent **0.237** |

stale-k05 entropy-collapsed on this seed and validate-lam1e4 did not, at
k=0.5. So "no detectable degradation up to k=17" is bounded by the fact that
a single seed of the CONTROL recipe is itself unstable at 240 updates. This
sweep resolves catastrophic collapse; it does not resolve a few points of
accuracy.

### The TIS arm was inert -- which hands us a seed replicate

`stale-k8-tis` set `algorithm.rollout_correction.rollout_is=token`. It did
nothing, for a reason worth writing down:

  * verl's fully-async recipe sets `algorithm.rollout_correction.bypass_mode:
    True` by DEFAULT (`fully_async_ppo_trainer.yaml:69`). Every run in this
    project has had it on.
  * bypass_mode routes `_fit_compute_log_prob` through `apply_bypass_mode`,
    which sets `old_log_probs = rollout_log_probs` and skips the decoupled
    branch -- the ONLY place `compute_rollout_correction_and_add_to_batch`
    is called. So `rollout_is_weights` is never added to the batch, and
    `workers/utils/losses.py:97` passes `rollout_is_weights=None`.

Confirmed in the logs: zero `rollout_is_weights` / `actor/rollout_is`
occurrences in the TIS arm.

`apply_bypass_mode` also tries to overwrite `policy_loss.loss_mode` with
`"bypass_mode"` (`rollout_corr_helper.py:1137`), but that mutates the DRIVER's
config after the Ray workers were constructed, so the workers keep reading
their own `loss_mode`. CISPO really was the loss: `compute_policy_loss_cispo`
emits `pg_clipfrac_lower` ("return zero for compatibility, not used in CISPO")
and `compute_policy_loss_bypass_mode` does not -- and every arm logs it on
every step.

So `stale-k8-tis` and `stale-k8-sync2` are the SAME CONFIGURATION run twice.

### Divergence is bimodal, and the tally weakly tracks k

`max grad_norm` over the first 240 updates separates cleanly -- every healthy
run tops out below 0.61, the two failures are 553 and 717. There is no middle.

| run | k | max grad_norm | max ppo_kl | min entropy | |
|---|---|---|---|---|---|
| s26b-lam1e4 (old stack) | 0.5 | 0.52 | 0.0014 | 0.163 | ok |
| validate-lam1e4 | 0.5 | 0.44 | 0.0014 | 0.195 | ok |
| stale-k05 | 0.5 | 0.60 | 0.0023 | 0.089 | ok |
| stale-k2 | 2 | 0.57 | 0.0015 | 0.154 | ok |
| stale-k8 | 8 | 0.46 | 0.0058 | 0.144 | ok |
| stale-k8-sync2 | 8 | 0.37 | 0.0016 | 0.183 | ok |
| stale-k8-tis | 8 | **553.39** | 7.16 | 0.062 | **DIVERGED** @194 |
| stale-k17-rb12 | 17 | 0.35 | 0.0024 | 0.236 | ok |
| stale-k23 | 23 | **717.40** | 19.90 | 0.004 | **DIVERGED** @139 |

**0 of 4 diverged at k<=2; 2 of 5 at k>=8.** In the direction verl's "<1" advice
and ScaleRL's k ablation both predict, but Fisher exact gives p~0.44 -- a hint,
not a result. `min entropy` does NOT order cleanly by k (0.089 at k=0.5 is
lower than 0.144 and 0.183 at k=8), so entropy level alone is not the
discriminator.

Since the TIS arm was inert, `stale-k8-tis` and `stale-k8-sync2` are the same
configuration run twice, and they split: 553 vs 0.37. So at k=8 the divergence
is not deterministic either. Both effects -- k mattering, and seed noise --
are present at magnitudes this sweep cannot separate.

### Entropy regime is unchanged from the derisking runs

Checked because clip-higher (0.2/0.28) is still on and the old sweeps had an
entropy-rebound failure mode. s26b-lam1e4, the same recipe on the OLD stack,
over its first 240 updates: entropy 0.18-0.27, min 0.163, pg_clipfrac
0.005-0.007. The current arms sit at 0.14-0.24 and 0.007. Same regime; the
async rewrite did not move it.

The sweep22 rebound (entropy ran away to 3.06, RUNBOOK 2.3) was the arm with
clip-higher AND `clip_ratio_low=0.15` -- both bounds loosened. We only loosen
the upper one. But note the two divergences here END in the same place by a
different path: collapse first, then runaway (tis: 0.116 -> 0.062 -> 0.166 ->
0.359 -> 2.264).

## Mechanism of the two divergences

Both runs follow the identical sequence, and `dropped_stale_samples` is 0
throughout, so nothing was discarded for staleness.

1. `ppo_kl` -- the mean log-ratio gap between the trainer policy and the policy
   that generated the sample -- rises roughly exponentially from the healthy
   floor of 0.001, doubling every 4-6 updates.
2. `pg_clipfrac` tracks it exactly: 0.007 -> 0.22 (k23), 0.014 -> 0.54 (tis).
   A quarter to a half of all tokens end up pinned at the clip bound.
3. Entropy falls monotonically through the ramp.
4. `grad_norm` explodes only ~20 updates AFTER ppo_kl leaves baseline.
5. The policy then degenerates -- k23 to 90-350-token stubs, tis to entropy
   2.23 (near-uniform).

### CISPO has no trust region

    clipped_ratio = torch.clamp(ratio, 1 - clip_ratio_low, 1 + clip_ratio_high)
    pg_losses = -clipped_ratio.detach() * advantages * log_prob

The importance weight is always in [0.8, 1.28] and is **never zero**. A token
whose ratio has drifted to 100 gets weight 1.28, identical to a token at 1.28.
PPO-clip would zero its gradient; CISPO deliberately does not -- keeping rare
high-ratio tokens contributing is its entire premise. So nothing exerts a
restoring force on the ratio, and the update that grew it keeps being applied
at full capped weight. **The clip is a weight cap, not a rejection.**

At k=0.5 the loop cannot start: the rollout policy IS the current policy and
the ratio sits at 1.001. Under staleness the ratio starts genuinely elevated --
k23 was already at ppo_kl 0.0066 and clipfrac 0.040 at update 120, 6x the
healthy floor -- and the loop catches.

### The ratio also carries a systematic bias floor

`bypass_mode: True` (verl's fully-async default) sets `old_log_probs =
rollout_log_probs`, so the ratio is pi_theta(FSDP bf16) / pi(vLLM bf16): it
contains the generator/trainer kernel mismatch, not only policy drift. That is
precisely the quantity ScaleRL removes with FP32 logits at the head, worth
0.52 -> 0.61 on their asymptote. Our 0.001 baseline ppo_kl is that floor.

### Reward is a lagging indicator; ppo_kl is the leading one

k23 at update 143: reward +0.586, accuracy healthy, ppo_kl 0.34, grad_norm
1.43. The rollouts still looked fine because the generator was behind the
broken optimizer. Do not watch reward for this failure.

## The literature says the same thing, and verl already ships the fix

Two papers postdating ScaleRL diagnose exactly this.

**A Step Back: Prefix Importance Ratio Stabilizes Policy Optimization**
(arXiv 2601.22718): "CISPO adopts soft clipping, retaining all token gradients
while only constraining their magnitudes." Under large off-policy drift
"extreme high-ratio tokens appear more frequently, and constraining only
gradient magnitudes is insufficient to suppress their influence"; "without hard
filtering, a small number of extreme tokens dominate gradient updates." CISPO
"achieves higher peak rewards but frequently suffers from abrupt training
collapse", with "rewards abruptly drop and entropy explodes to extremely large
values" -- which is stale-k8-tis verbatim (entropy 0.062 -> 2.234, reward
+0.38 -> -0.53).

**Rethinking the Trust Region in LLM Reinforcement Learning** (arXiv
2602.04879): "methods without a trust region (PG-IS, CISPO) ... suffer from
growing mismatch and eventual collapse", caused by "a small subset of updates
on negative samples that push the policy far outside the trust region" -- under
0.5% of updates. Critically: **"a trust region is essential for stable
training, even with very small learning rates"**, tested at 1e-6, which is our
lr. Lowering lr is not the fix.

### verl 0.8.0 already implements it: `loss_mode: dppo_tv`

The registry has `dppo_tv` and `dppo_kl`, citing 2602.04879. `dppo_tv` is CISPO
plus the missing brake:

    valid_mask = torch.where(advantages > 0,
                             (prob - old_prob) <=  clip_divergence_high,
                             (prob - old_prob) >= -clip_divergence_low)
    pg_losses = -advantages * truncated_ratio * log_prob * valid_mask

Same `-A * sg(ratio) * log_prob` shape, multiplied by a hard 0/1 mask on
per-token TV divergence |p - p_old|, asymmetric by advantage sign. It also
truncates loosely (`clip_ratio_c` default 20.0) rather than at CISPO's tight
[0.8, 1.28].

**Gotcha: `clip_ratio_low/high` are REPURPOSED.** Under dppo_tv they are TV
divergence thresholds in PROBABILITY units, not ratio units. Our 0.2/0.28 would
mean "block if the token's probability moved by more than 0.28", which is very
loose. verl's DPPO doc gives no recommended delta; the reference implementation
is sail-sg/Stable-RL.

### Retraction: rejection sampling / TIS is the WRONG direction

2602.04879 Section 5.4 finds "TIS worsens training stability": "low-probability
tokens, which naturally produce high-variance ratios, are the most likely to be
truncated by TIS", which "systematically down-weights the gradient signal from
these tokens, introducing a significant and harmful bias". Both PG-TIS and
MiniRL-TIS "collapse prematurely and substantially underperform their
untruncated counterparts"; "naive truncation can be as damaging as naive
clipping". So `rollout_rs` / `rollout_is` is not the brake to reach for -- the
brake is a divergence-based mask. Fortunate that the TIS arm was inert.

They also warn that ratio-based diagnostics are "highly volatile for
low-probability tokens" while TV divergence is stable. Noted -- though in these
two runs ppo_kl was a clean leading indicator: a smooth exponential ramp off a
0.001 floor with ~20 updates of warning.

## Fixes, revised

1. **`actor.loss_mode: dppo_tv`** with a tuned divergence threshold. Directly
   addresses the mechanism, ships in verl, one line. Threshold must be chosen;
   0.2/0.28 do not carry over.
2. **A ppo_kl guard at 0.01.** Free, and it fires ~20 updates before grad_norm
   in both runs. Not the literature's preferred diagnostic, but it worked here.
3. **`bypass_mode: False`.** Independent of the trust-region issue: it removes
   the vLLM/FSDP kernel mismatch from the ratio, the quantity ScaleRL fixes
   with FP32 logits. Costs one forward pass per collection.
4. **Lower k.** The blunt option.

NOT recommended any more: `rollout_is` / `rollout_rs` (see the retraction above).

## Recommendation

    async:
      staleness_threshold: 3.5
      trigger_parameter_sync_step: 2
      require_batches: 1
      partial_rollout: true

C=36, k=8 -- ScaleRL's ablated optimum -- and the fastest arm measured, 2.7x
the control's updates per hour. k=23 is 40% SLOWER than this and collapses, so
saturating verl's concurrency cap is not worth chasing.

Before adopting: the degradation half of this sweep is underpowered, not null.
0/4 divergences at k<=2 against 2/5 at k>=8 points the way verl and ScaleRL
both predict, but two same-config runs at k=8 split (grad_norm 0.37 vs 553),
so seed noise is comparable to the effect. Single-arm outcomes at 240 updates
should not be read as evidence about a particular k.

The experiment that settles it: 3+ seeds each of k=0.5, k=8 and k=23 to 500+
updates, compared on DIVERGENCE RATE rather than on single trajectories. At
the speeds measured here that is about 8 hours of wall-clock for nine runs.

If divergence does replicate at k=8, the lever to reach for is an entropy
floor, not the clip bounds: cispo-eps5 showed `clip_ratio_high` 0.28 -> 4.0 is
inert under CISPO, and loosening `clip_ratio_low` is what produced sweep22's
upward runaway.
