# main-5k, partial: the recipe diverges at 5,000 updates (2026-08-25)

4 of 8 arms killed after breaking. This is the standing risk that every writeup
since T4-STUDY.md flagged -- "no k=2 run has been observed past 480 updates" --
arriving.

| arm | upd reached | max grad_norm | broke @ | len | acc | outcome |
|---|---|---|---|---|---|---|
| lam1e4-s1 | 1756 | **288** | **924** | 8192 | 0.000 | KILLED |
| lam1e4-s2 | 3190+ | 1.0 | - | 2056 | 0.828 | running |
| lam0-s1 | 2158+ | 0.6 | - | 4511 | 0.797 | running |
| lam0-s2 | 2022+ | 0.3 | - | 3957 | 0.484 | running |
| lam15e5-s1 | 3270 | 47.9 | **2528** | 8192 | 0.000 | KILLED |
| lam15e5-s2 | 5000 | 67.4 | **2362** | **2** | 0.000 | KILLED (ran to term) |
| mini8x8-s1 | 3240+ | 0.7 | - | 2695 | 0.672 | running |
| mini8x8-s2 | 1562 | **412** | **744** | 8192 | 0.000 | KILLED |

## k=2 is not safe at this horizon

Divergence by k, updated with the horizon each was measured at:

| k | <=480 updates | 5,000 updates |
|---|---|---|
| <=2 | 1/14 | **2/4** |
| 5 | 2/3 | - |
| 23 | 4/4 | - |

lam1e4 went 1/2 and mini8x8 1/2, at updates 924 and 744 -- both roughly 2x
past the longest horizon any earlier arm reached. Nothing we had run could have
seen this. The pattern repeats the one from T4-STUDY.md exactly: 240 updates
was blind to what 480 found, and 480 was blind to this.

The mechanism is unchanged -- cispo has no trust region, so nothing restores a
ratio that starts growing (arXiv 2602.04879). What changes is the estimate of
how long you can get away with it.

## The ppo_kl alarm works and nobody was listening

It fired at update 912 on lam1e4-s1 (28 updates before grad_norm crossed 1) and
732 on mini8x8-s2 (20 updates). Both leads are comfortably actionable.

The monitoring was the failure, not the detector. The babysitter was set for a
ONE HOUR window on an eighteen hour run; it was killed at 07:05 and nothing
watched after. The two divergences at ~3h then burned 8 GPUs each for about
seven hours producing nothing. An 18h run needs an 18h watch.

## lambda = 1.5e-4 answers its question, and the answer is no

Both seeds broke around update 2,400, and lam15e5-s2's mean response length
at termination is **2 tokens**. Past the cliff the model does not produce
compressed-but-illegible reasoning -- it stops reasoning. RUNBOOK 2.6 put the
cliff at 1.5e-4 from 800-update runs; at 5,000 it is not a cliff in accuracy so
much as total collapse of the output.

That is a real result for the research question. If illegibility exists in this
setup it is not reachable by turning lambda up: the interesting regime is
BELOW 1.5e-4, and the arm that was meant to find illegibility instead found the
degenerate solution.

## What survives

lam1e4-s2, lam0-s1, lam0-s2, mini8x8-s1 are healthy and still running. That
leaves the headline comparison -- lambda=1e-4 against lambda=0 at 5,000 updates
-- resting on ONE seed of lam1e4 against two of lam0. Enough to look at, not
enough to conclude from.

## What this implies for the next attempt

1. Monitor for the whole run, not the first hour. The alarm already works.
2. `loss_mode: dppo_tv` is the demonstrated fix for exactly this failure
   (0/3 at k=23 where cispo was 4/4) at a cost of ~0.09 accuracy, and is now
   worth its price: an arm that dies at update 924 has an accuracy of zero.
3. Do not bother with lambda > 1e-4.
