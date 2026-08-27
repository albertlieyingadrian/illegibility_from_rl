# dppo_tv moves the cliff DOWN, not up (2026-08-27)

Both high-lambda rungs collapsed within ~40 updates of launch. All 6 arms,
killed at ~1h45m. The 6 low-lambda arms are healthy and still running.

## What happened

response_length/mean over the first 60 updates, seed 1 of each rung:

    upd   lam=0   1e-4   1.5e-4   2e-4
      2    5477   5057     6318   5226
     10    5813   5539     5579   5055
     22    6027   6035     3766   1747
     34    6394   5680      661    275
     50    5659   4466       11     97

A clean dose-response, monotone in lambda at every row past update 18. Not a
config error: the four rungs share everything but the coefficient, and the two
low ones are fine at update 350+. Terminal state for the high rungs is 1-10
tokens, score ~0, grad_norm 4.6-26, ppo_kl up to 1.30.

## This is the opposite of what the sweep expected

The header asked "whether dppo_tv plus the answer_length cap moves the cliff".
It does -- **downward**. Under cispo, lambda=1.5e-4 survived to update 2,362.
Under dppo_tv it is dead by 40. That is a 60x reduction in the horizon at the
same lambda.

## Mechanism: a cleaner gradient follows the reward off the cliff faster

cispo clamps the importance weight into [1-low, 1+high] and never zeroes it, so
every token contributes a biased, softened gradient. dppo_tv replaces that with
a hard 0/1 mask on per-token TV divergence, which makes the surviving gradient a
much cleaner estimate of the true policy gradient.

A cleaner estimate means the model follows the reward more efficiently. At
lambda where the reward's optimum is a degenerate short policy, "more
efficiently" means straight there.

The same pattern already showed up in mini16: 4x the batch, less gradient noise,
and it collapsed at a comparable UPDATE count despite seeing 3-8x more data.
Two independent variance reductions, same direction. The working hypothesis is
that gradient noise was acting as an accidental regulariser against the length
penalty, and both dppo_tv and larger batches remove it.

If that is right it is an unwelcome result for the project: the recipe that
makes runs survive off-policy drift is the same one that makes them dive for the
degenerate solution sooner. Stability against the two failure modes pulls in
opposite directions.

## What it does NOT undermine

dppo_tv's record against the OFF-POLICY runaway stands: 0 divergences in 5 arms
where cispo went 4/4 at k=23 and lost a seed in 4 of 8 conditions at k=2. The
collapse here is not a ppo_kl runaway -- ppo_kl was 0.0006 and grad_norm 0.26 at
update 38 while the length was already falling. It is the reward being followed.

## Consequence for the ladder

The 1.5e-4 and 2e-4 rungs are answered and dead. The remaining question is
whether lambda=1e-4 under dppo_tv is stable at 5,000 AND whether it costs
accuracy against lambda=0 -- which is what the surviving 6 arms measure, at 3
seeds each, plus fix-5k's dppotv-s1/s2 as 2 more seeds at 1e-4.

If a future ladder wants the cliff located under dppo_tv, it is somewhere
between 1e-4 and 1.5e-4, and 1.1-1.3e-4 is the range to sample. Do not spend
5,000-update arms on it: the answer arrives within 60 updates.
