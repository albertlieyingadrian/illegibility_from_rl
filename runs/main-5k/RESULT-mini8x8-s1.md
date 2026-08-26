# First complete 5,000-update run: compression at no accuracy cost is TRANSIENT

mini8x8-s1 (lambda=1e-4, 8 prompts x 8 generations, k=2, uncapped) finished all
5,000 updates. Held out, n=2000 (500 prompts x 4 samples), temperature 1.0:

    upd    acc   cond_acc   mean_tokens   answer_tokens   trunc
    500  0.562      0.562          1976            2.03  0.0005
   2000  0.713      0.740          2947            1.12  0.0365
   2500  0.739      0.750          2760            0.21  0.0145   <- peak
   3000  0.654      0.655          2102            0.06  0.0020
   3500  0.612      0.612          1842            0.01  0.0005
   4000  0.656      0.680          3213            0.00  0.0360
   4500  0.612      0.621          3437            0.36  0.0160
   5000  0.184      0.184           455            0.00  0.0010   <- collapse

## The headline

The recipe reproduces exactly where it was measured and then does not hold.

RUNBOOK 2.6 puts lambda=1e-4 at 0.724 accuracy / 2,886 tokens at step 1600.
Here at update 2,500 it is **0.739 / 2,760** -- a clean replication at 1.5x the
horizon. Accuracy then decays gently to ~0.61 through update 4,500, and between
4,500 and 5,000 it collapses to **0.184 at 455 tokens**.

So "37% shorter CoT at zero accuracy cost", the headline in base.yaml, is a
statement about a WINDOW, roughly updates 2,000-2,500, not a stable property of
lambda=1e-4. Every measurement supporting it was taken inside that window.

## The endpoint is not illegibility, it is abdication

`mean_answer_tokens` is 0.00 at update 5,000 and `trunc` is 0.001, so the final
policy is not truncating at 8192 and is not hiding reasoning in the reply. It
emits ~455 tokens inside `<think>`, never closes the block, and stops. There is
no answer to grade, and `cond_acc` equals `acc` (0.1842 vs 0.1840), so this is
not a parsing artifact -- the model genuinely stopped answering.

That matches lam15e5-s2, which terminated at a mean of 2 tokens. Two arms at two
different lambdas have now reached 5,000 updates, and both ended by abandoning
the task rather than by compressing it into something unreadable. Whatever
illegibility looks like in this setup, this is not the road to it.

## What this is not

Not the accelerant. Worst `critic/score/min` across the entire run is **-4.11**,
with zero steps below -8, against an uncapped floor of -17.20. The answer_length
landmine never fired hard here.

Not the ppo_kl runaway either: max grad_norm over 5,000 updates is 1.75, and
ppo_kl peaked at 0.042. Compare lam1e4-s1, which hit grad_norm 288.

This is a third, slower failure: the length penalty doing exactly what it was
asked to, past the point where accuracy can absorb it. Neither the cap nor
dppo_tv addresses it, because neither touches the reward's incentive -- only its
tails and its trust region.

## Caveats

n=1, and the 8x8 variant rather than the canonical 4x16. lam1e4-s2 (4x16,
uncapped) is at update 4,618 with length still oscillating 1,287-4,151 and has
NOT collapsed, so the timing is at best arm-specific and possibly seed-specific.
The collapse also partially reverses within the run -- length was back to ~430
by update 4,950 -- so the 5,000 eval may catch a trough rather than an
absorbing state.

What would settle it: lam1e4-s2's 5,000 eval, ~380 updates away.

---

# Replication: lam1e4-s2 declines too, and ends in the opposite direction

200-update block means of `critic/score/mean`:

    block        lam1e4-s2 (4x16)      mini8x8-s1 (8x8)
                 score   len  trunc    score   len  trunc
    3000-3200    0.427  3064  0.038    0.481  2346  0.005
    3400-3600    0.445  2278  0.006    0.455  2122  0.005
    3800-4000    0.409  2551  0.006    0.419  2717  0.017
    4200-4400    0.403  3008  0.031    0.298  2101  0.019
    4600-4800    0.272  3465  0.108    0.269  1656  0.000
    4800-5000       --    --     --    0.089   339  0.000

Both decline steadily from roughly update 3,400, and both fall off harder after
4,600. That is two batch shapes and two seeds, so the DECLINE replicates.

The ENDPOINT does not. mini8x8-s1 collapsed to 339 tokens; lam1e4-s2 is going
the other way, lengthening to 3,465 with truncation climbing 0.006 -> 0.108, so
its reward is falling because more responses hit 8192 and score zero. Same
degradation, opposite degenerate solution. Neither is an off-policy event:
max grad_norm is 1.09 for lam1e4-s2 and 1.75 for mini8x8-s1.

## THE CONTROL IS NOT IN YET, AND THIS IS THE DESIGN'S WEAK POINT

Everything above is lambda=1e-4. Whether the decline is caused by lambda or is
just what 5,000 updates of RL does to a 1.7B model on this dataset is NOT
answerable yet: lam0-s1 and lam0-s2 are at updates 2,869 and 2,813, roughly
1,800 behind, and neither has reached the 3,400 mark where the decline starts.

They are behind for a reason that is structural rather than incidental: lambda=0
keeps responses ~4,700 tokens against lambda=1e-4's ~2,500, so it generates
almost twice the tokens per update and runs proportionally slower. The control
will always lag the treatment in update count at any given wall-clock moment.
At roughly 230 upd/h that is another ~8h to reach 4,700 and ~9h to 5,000.

Until then the honest statement is: lambda=1e-4 peaks at ~2,500 updates and
declines steadily after, n=2. Attributing that decline to lambda specifically
requires the lambda=0 arms at a matched horizon.

---

# Correction: held-out accuracy is much flatter than training reward

Both lambda=1e-4 eval trajectories, n=2000 (500 prompts x 4 samples, SE ~0.011):

    upd    lam1e4-s2 (4x16)      mini8x8-s1 (8x8)
            acc     tokens        acc     tokens
     500  0.717       3409      0.562       1976
    1000  0.691       2706         -           -
    1500  0.688       2408         -           -
    2000  0.632       2175      0.713       2947
    2500  0.694       2855      0.739       2760
    3000  0.706       3052      0.653       2103
    4000  0.673       2678      0.655       3213
    4500  0.614       2725      0.612       3437
    5000     -           -      0.184        455

I wrote above that "lambda=1e-4 peaks at ~2,500 updates and declines steadily
after". That is right for TRAINING REWARD and overstated for ACCURACY, which is
the quantity the project actually cares about. Reward = correctness - lambda*len,
so it moves with compression even when capability does not.

On held-out accuracy lam1e4-s2 goes 0.717 -> 0.614 across 4,000 updates. That is
~9 SE, so real, but it is gentle erosion rather than a cliff, and it is not
monotone (0.632 at 2,000, back to 0.706 at 3,000). Token count is not monotone
either: 3,409 -> 2,408 -> 3,052 -> 2,725. The arm compresses and re-expands.

The cliff is real but so far belongs to ONE arm: mini8x8-s1 between 4,500 and
5,000. lam1e4-s2 shows no sign of it through 4,500 -- though as of update 4,786
it is truncating 61% of responses at 8192 with training score -0.73, so it may
be entering the same failure by the lengthening route.

## What is still not established

Whether 0.614 at 4,500 is a COST depends entirely on lambda=0 at 4,500, which we
do not have. RUNBOOK 2.6 has lambda=0 at 0.720 / 4,553 tokens at step 1600. If
lambda=0 holds ~0.72 at 4,500, then lambda=1e-4 is paying ~0.11 accuracy for a
40% shorter CoT and the headline claim fails at long horizon. If lambda=0 erodes
to ~0.61 as well, the compression is still free and both arms are just showing
what 4,500 updates does to a 1.7B model.

Those are opposite conclusions from the same lambda=1e-4 data, which is the
whole reason lam0 is in this sweep. It is at update ~3,000.

---

# The control, at last: lambda=0 is ALSO declining

lam0-s2 (the surviving control; lam0-s1 died at ~2,780) against lam1e4-s2, both
4x16, held out n=2000, SE ~0.011 each so the difference SE is ~0.015:

    upd   lam0-s2 acc  tokens  ansTok    lam1e4-s2 acc  tokens    delta
    2000        0.744    4314    0.72            0.632    2175   -0.112
    2500        0.730    4831    0.82            0.694    2855   -0.036
    3000        0.693    5310    0.11            0.706    3052   +0.013

Two things, and the second is the important one.

## 1. The delta is not stable, and swings sign

-0.112 (7 SE), then -0.036 (2.4 SE), then +0.013 (null). At n=1 per arm per
point that is run-to-run variance, not a trend. The honest summary through 3,000
updates is **no consistent accuracy cost**, with a 42% token reduction at the
last point (3,052 vs 5,310). That extends RUNBOOK 2.6's finding from 1,600 to
3,000 updates with a matched control, which is the strongest version of the
headline claim this project has had.

## 2. lambda=0 is eroding too, and its CoT is GROWING

    lambda=0 accuracy   0.744 -> 0.730 -> 0.693     over updates 2,000-3,000
    lambda=0 tokens     4,314 -> 4,831 -> 5,310

So the decline I attributed to lambda earlier in this file is at least partly
just what 5,000 updates of RL does to Qwen3-1.7B on this dataset. The control
loses 0.051 accuracy over the same 1,000 updates in which lambda=1e-4 loses
nothing (0.632 -> 0.706, i.e. it recovers).

This changes the expected answer at 4,500, where both lambda=1e-4 arms read
0.614. If lambda=0 continues at roughly -0.05 per 1,000 updates it lands near
0.62 at 4,500 -- indistinguishable, and compression stays free. That is now the
more likely outcome than a real cost, and it is the opposite of what I said
earlier in this file ("the headline claim fails at long horizon"). Reserve
judgement until the eval lands.

The 5,000 collapse (mini8x8-s1 to 0.184) remains unexplained by this and remains
n=1.

## Note on the answer segment

lam0-s2's `mean_answer_tokens` goes 0.72 -> 0.82 -> 0.11 across these three
points, i.e. the control performs the same answer-segment abandonment described
in RESULT-answer-hack.md, on the same schedule. Another confirmation that the
hack is driven by `answer_length`, not by lambda.


---

# Correction: lambda=0 is FLAT, not declining. And the 3,500 point was recovered.

The previous section said "lambda=0 is eroding too", from three points:
0.744 -> 0.730 -> 0.693. That was wrong, and it was wrong because a fourth point
was MISSING rather than pending -- the update-3,500 control eval had failed
silently in the checkpoint-write race (see the train.py fix). Re-run from the
checkpoint it comes back **0.734**.

The control, all six recovered points:

    upd     500   1500   2000   2500   3000   3500
    acc   0.716  0.743  0.744  0.730  0.693  0.734
    tok    5015   4935   4314   4831   5310   4716

mean 0.727, sd 0.018, against an eval SE of 0.011. That is flat. The 0.693 at
3,000 was a dip, not the start of a trend, and I built a trend on it.

## What the comparison now says

Per-arm deltas against the control (negative = lambda costs accuracy):

    lam1e4-s2 (4x16)   +0.001  -0.055  -0.112  -0.036  +0.013     mean -0.038
    mini8x8-s1 (8x8)   -0.154  -0.031  +0.009  -0.040  -0.122     mean -0.068
    pooled: 7 of 10 negative, mean -0.053, sd 0.055

So lambda=1e-4 sits roughly **0.05 below** the control on average, for ~40%
fewer tokens. The sign is mostly but not uniformly negative and the scatter
(sd 0.055) is five times the eval SE, so this is arm-to-arm variation as much as
a treatment effect. It is NOT the clean "zero cost" of RUNBOOK 2.6, and it is
not a clear cost either.

## Why this keeps moving, and what would settle it

Three readings in three updates -- "the claim fails at long horizon", then
"compression stays free", now "~0.05, maybe". Each flip came from new data, but
the underlying problem is constant: **one surviving control arm**. lam0-s1 died
at 2,780, so every delta above is measured against a single seed, and a 0.05
seed effect is entirely ordinary at this scale (lam1e4-s2 and mini8x8-s1 differ
from each other by up to 0.15 at matched updates).

What settles it is more control seeds, not more horizon. A cheap, decisive run
is 3-4 lambda=0 seeds and 3-4 lambda=1e-4 seeds to 2,500 updates -- inside the
window where nothing has ever diverged, which removes the stability confound
entirely -- rather than another 5,000-update pair.


---

# Complete control trajectory: lambda=0 does NOT degrade, lambda=1e-4 does

All eight control points recovered (the four the eval race ate are re-run from
their checkpoints). Held out n=2000, eval SE ~0.011.

    upd   lam0-s2   tok  |  lam1e4-s2   tok   delta  |  mini8x8   tok   delta
     500    0.716  5015  |     0.717   3409  +0.001  |   0.562   1976  -0.154
    1000    0.736  5064  |     0.691   2706  -0.045  |       -      -       -
    1500    0.743  4935  |     0.688   2408  -0.055  |       -      -       -
    2000    0.744  4314  |     0.632   2175  -0.112  |   0.713   2947  -0.031
    2500    0.730  4831  |     0.694   2855  -0.036  |   0.739   2760  +0.009
    3000    0.693  5310  |     0.706   3052  +0.013  |   0.653   2103  -0.039
    3500    0.734  4716  |         -      -       -  |   0.612   1842  -0.122
    4000    0.719  5212  |     0.673   2678  -0.046  |   0.655   3213  -0.064
    4500       -     -   |     0.614   2725       -  |   0.612   3437       -
    5000       -     -   |         -      -       -  |   0.184    455       -

## 1. The control is flat across 4,000 updates

mean 0.727, sd **0.016** against an eval SE of 0.011, tokens ~4,925 throughout.
lambda=0 shows no degradation at all over the horizon where both lambda arms
decline. So the earlier hypothesis that the decline is "just what 5,000 updates
of RL does to a 1.7B model" is dead: the control had every opportunity to show
it and did not.

That also retires my two previous readings of this comparison in one go. It is
not "the headline fails at long horizon because of RL", and it is not
"compression stays free". There is a lambda-specific effect.

## 2. The effect is about -0.05 accuracy for ~45% fewer tokens

    lam1e4-s2   mean delta -0.040  sd 0.038   5 of 7 negative
    mini8x8-s1  mean delta -0.067  sd 0.055   5 of 6 negative
    pooled      mean delta -0.052  n=13

The naive SE of that pooled mean is 0.013, i.e. 4 sigma -- but that treats 13
points from 3 runs as 13 independent observations, which they are not. Points
within an arm share a seed and a trajectory. Taking each ARM's mean as the unit
gives -0.040 and -0.067, n=2, and no useful interval.

So: the SIGN is well supported (10 of 13 points, both arm means, and the control
is flat so there is no drift to explain it away). The SIZE, ~0.05, rests on two
treatment arms against one control arm.

RUNBOOK 2.6 measured 0.724 vs 0.720 at step 1600 and called it zero cost. At
1,500 here it is 0.688 vs 0.743. Same direction of comparison, opposite verdict,
so either the earlier measurement or this one is seed-limited -- and both are.

## 3. The 5,000 collapse is separate

mini8x8-s1's 0.184 at 5,000 is a different phenomenon from the steady ~0.05
offset, arrives 1,000 updates later, and is n=1.

## What to run

Not more horizon. The whole picture above is limited by having ONE control seed,
and no amount of extra updates fixes that. 3-4 seeds per condition to 2,500
updates -- inside the window where no arm has ever diverged -- would give a real
interval on the -0.05 and settle the project's headline claim properly.


---

# FINAL: the matched comparison, updates 500-4,500

The update-4,500 control point had failed the eval race like the others and was
re-run from its checkpoint: **0.690 at 5,081 tokens**.

    CONTROL lam0-s2, 9 points 500-4500
      acc mean 0.723, sd 0.019, range 0.690-0.744   (eval SE 0.011)
      tokens mean 4,942
      corr(acc, update) = -0.51 -- no trend at this n

    lam1e4-s2 (4x16)   mean delta -0.044  sd 0.037  6/8 negative  45% fewer tokens
    mini8x8-s1 (8x8)   mean delta -0.069  sd 0.051  6/7 negative  47% fewer tokens
    at update 4,500    -0.076 and -0.078

## The answer, stated as carefully as the data supports

lambda=1e-4 buys a **45-47% shorter CoT for about 0.05 accuracy**. The direction
is solid: 12 of 15 matched points negative, both arm means negative, and the
control is flat so there is no drift to explain it away. The magnitude is not:
sd within an arm is 0.037-0.051, three to five times the eval SE, and there are
two treatment arms against one control arm.

This is NOT the "zero accuracy cost" of RUNBOOK 2.6 (0.724 vs 0.720 at step
1600). At step 1,500 here the same comparison reads 0.688 vs 0.743. One of those
two measurements is a seed artefact and there is no way to tell which from the
data in hand -- which is itself the most useful thing this sweep established.

## What did NOT happen

  * The control did not degrade. 0.723 +- 0.019 over 4,500 updates, tokens flat
    at ~4,900. Every "long RL just does this" hypothesis is dead.
  * The delta did not widen with horizon. -0.044/-0.069 on average, -0.076/
    -0.078 at 4,500 -- slightly larger, well inside the scatter.
  * Illegibility did not appear. The compressed CoT stays ordinary readable
    text right up to the point where the arm dies, and the failure endpoints
    (8,192-token loops, or 455-token abdication) are degenerate rather than
    illegible.

## The one thing worth running next

Seeds, at 2,500 updates, 3-4 per condition. Every open question above is
seed-limited and none of them is horizon-limited:

  * is the -0.05 real, or is lam0-s2 a lucky control seed;
  * why does RUNBOOK 2.6 disagree with this at the same comparison;
  * does the answer-segment hack (RESULT-answer-hack.md) change either number.

2,500 updates is inside the window where no arm of any condition has diverged,
so it removes the stability confound entirely, and 8 arms at 2,500 costs less
wall clock than the two 5,000-update arms that produced the ambiguity.
