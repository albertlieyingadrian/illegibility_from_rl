# t=4 study: k=5 diverges 2/3, and 240 updates could not have seen it (2026-08-24)

`staleness_threshold: 0.5` with `trigger_parameter_sync_step: 4` gives C=24,
k=5. Three seeds against two t=2 (C=12, k=2) controls, 480 updates each.

## Result

| run | C | k | max grad_norm | max ppo_kl | min entropy | verdict |
|---|---|---|---|---|---|---|
| t4-s1 | 24 | 5 | 0.49 | 0.0017 | 0.127 | ok |
| t4-s2 | 24 | 5 | **229.5** | 2.79 | 0.000 | **DIVERGED @372** |
| t4-s3 | 24 | 5 | **175.0** | 1.32 | 0.071 | **DIVERGED @284** |
| t2-long-s1 | 12 | 2 | 0.51 | 0.0014 | 0.165 | ok |
| t2-long-s2 | 12 | 2 | 0.42 | 0.0014 | 0.190 | ok |

**k=5 diverges 2 of 3. k=2 is 0 of 2 at the same horizon.**

## 240 updates was blind to this

Both divergences begin after update 240. Restricted to the first 240 updates:

| run | max grad_norm | max ppo_kl | how it would have read |
|---|---|---|---|
| t4-s2 | 0.383 | 0.00131 | indistinguishable from healthy |
| t4-s3 | 0.491 | 0.00154 | indistinguishable from healthy |

Healthy arms in this study top out at 0.42-0.51, so at 240 updates both
diverging seeds sat *inside* the healthy band.

**Every stability conclusion in this project drawn at 240 updates understates
the risk**, including this one's own predecessors:

* "0/7 clean at k<=2" -- all seven were 240-update runs. t2-long now extends
  that record to 480 with 0/2, which is the only reason k=2 still stands.
* "1/3 at k=8" -- those three were 240-update runs, and at 240 the k=5 arms
  looked clean too. The true rate at k=8 is probably higher.
* The whole first sweep, and the 4-condition fix study, are 240-update
  results. Only their POSITIVE findings (something diverged) are safe; their
  negative findings (something did not) are not.

## The ppo_kl guard barely helps at low k

| run | first alarm | first grad_norm>1 | lead |
|---|---|---|---|
| t4-s2 | update 368 | 372 | **4 updates** |
| t4-s3 | update 276 | 284 | **8 updates** |

Against 26/33/6 at k=23. The fixed 0.01 threshold gives less warning at lower
k, because the baseline is lower: at k=23 ppo_kl was already 0.0066 at update
120 and crawled across the line, whereas at k=5 it sits at 0.0012 and does not
cross 0.01 until the runaway is already steep. A threshold relative to the
run's own trailing median (say 5x) would fire earlier. As it stands, treat the
guard as a post-hoc marker, not a safety margin.

## Speed

| run | upd/h | tr_idle | ro_idle | acc@480 |
|---|---|---|---|---|
| t4-s1 (clean) | 471 | 0.157 | 0.046 | 0.701 |
| t2-long-s1 | 284 | 0.440 | 0.051 | 0.734 |
| t2-long-s2 | 280 | 0.435 | 0.059 | 0.706 |

Clean-against-clean, t=4 is 1.67x. It even beat the ~419 upd/h zero-wait floor
projected from the 240-update data, because it compressed further (len 3112)
and short steps are cheap. But two of three t=4 runs produced nothing, so the
expected value is far below the headline.

Accuracy is still RISING at 480 in the controls (t2-long-s1: 0.614 -> 0.685 ->
0.734), so 480 is not an asymptote either. And t4-s1 dipped to 0.505 at update
240 before recovering to 0.701 -- more evidence that single checkpoints are not
readable.

## Recommendation

    async:
      staleness_threshold: 0.5
      trigger_parameter_sync_step: 2     # C=12, k=2

This reverts the t=4 recommendation made one round earlier on the strength of a
single 240-update seed. C=12 does leave throughput on the table -- 284 upd/h
against a 419+ ceiling, with the trainer idle 0.44 -- but the headroom above it
is not safely reachable with CISPO. k=2 remains 2.3x the original recipe's 122
upd/h.

To get t=4's speed safely, the demonstrated route is `loss_mode: dppo_tv`,
which was 0/3 at k=23 where CISPO was 4/4. That result is also a 240-update
result and now needs re-running at 480 before it can be trusted.

---

# Addendum: resume and >24h runs (2026-08-24)

Modal caps function timeout at **24 hours** ("timeout durations between 1
second and 24 hours"), and **"All Modal Functions are subject to preemption by
default"** -- non-preemptible exists but is unavailable for GPU workloads. A
10k-update run therefore WILL be interrupted, and survives only via
checkpoint + retry + resume.

**Retries fire on timeout.** Probe: three attempts, each with a fresh clock,
then `FunctionTimeoutError`. So the 24h cap is a restart boundary, not a wall.

**Resume works, fully.** Verified by kill-and-relaunch (the first attempt at
this test was mis-designed -- a 12-minute timeout against ~8 minutes of vLLM
boot, so it thrashed without ever training):

    PHASE1 trained to verl global_steps 40, checkpoints at versions 10 and 20
    container killed
    PHASE2 "Setting global step to 41", first step 42
           = current_param_version 20 * trigger 2 + 1, exactly as verl computes

And it restores everything, not just weights:

    Loaded model from ...        x2 ranks
    Loaded optimizer from ...    x2 ranks
    Loaded lr_scheduler from ... x2 ranks
    Loaded rng from ...          x2 ranks

No discontinuity across the seam -- grad_norm 0.157/0.171/0.185 before,
0.163/0.232/0.217 after; entropy 0.238/0.271/0.239 before, 0.216/0.283/0.294
after. Both inside normal step-to-step variation, which is what a *restored*
Adam looks like; a reset one shows a step change.

**This only holds if `save_contents` includes `optimizer`, which base.yaml does
not.** Config now warns when resume is on without it.

## Checkpoint economics, measured

`run.py clean resume-test --dry-run` on real checkpoints: 6 optimizer shards
over 3 checkpoints = **41.3 GB**, i.e. **13.8 GB of optimizer state per
checkpoint** against 3.4 GB of weights.

| save_freq | ckpts over 10k | weights only | + optimizer | + optimizer, pruned to newest 2 |
|---|---|---|---|---|
| 120 | 83 | 286 GB | 1428 GB | **314 GB** |
| 1000 | 10 | 34 GB | 172 GB | 62 GB |

Costs: a volume delete is a metadata op (1.54s for a 1.7 GB shard, most of it
CLI startup) and runs off the training path, so pruning is ~0%. The real cost
is the WRITE -- 6.8s measured for a 3.4 GB weights-only checkpoint, so ~34s
extrapolated at ~17 GB, which at save_freq 120 is **+1.8% wall clock**.

Worth it: 1.8% against losing Adam's moments at every interruption.
