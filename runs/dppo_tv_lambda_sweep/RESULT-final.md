# The lambda ladder under dppo_tv: lambda=1e-4 costs 0.059 for a 44% shorter CoT

lambda=0 at 2 seeds, lambda=1e-4 at 3, both to 5,000 updates under dppo_tv with
the answer_length cap. Held out n=2000, eval SE ~0.011, measured noise floor
~0.03 (the same checkpoint evaluated twice read 0.690 and 0.678).

    upd     lam0    sd    tok      1e-4    sd    tok    delta   cut
     500   0.722 0.001   4659     0.676 0.010   2955   -0.046   37%
    1000   0.749 0.008   4708     0.692 0.044   2945   -0.057   37%
    1500   0.743 0.017   4458     0.648 0.028   2212   -0.096   50%
    2000   0.739 0.019   4380     0.667 0.021   2387   -0.072   46%
    2500   0.728 0.018   4688     0.705 0.043   2856   -0.024   39%
    3000   0.743 0.004   4483     0.695 0.021   2867   -0.047   36%
    3500   0.714 0.013   5227     0.648 0.041   2514   -0.067   52%
    4000   0.714 0.018   4818     0.646 0.046   2637   -0.068   45%
    4500   0.705 0.014   5119     0.645 0.041   2663   -0.060   48%
    5000   0.713    --   5229     0.659 0.003   2519   -0.054   52%

**10 of 10 matched points negative, mean -0.059, sd 0.018.**

## Why this is the first version of this number worth trusting

Every prior attempt was confounded. main-5k measured -0.053 but against ONE
surviving control seed, with 9 of 16 arms dead before they could be compared and
the two treatment arms disagreeing by up to 0.15. Here nothing died, the control
has two seeds agreeing to sd <=0.019 at every point, and the treatment has three.

The consistency is the evidence, not any single row. Individual deltas range
-0.024 to -0.096 and several sit inside the 0.03 noise floor; what does not is
10 of 10 with the same sign and a spread (sd 0.018) smaller than the effect.

CAVEAT ON THE LAST ROW. tv-lam0-s1 finished minutes ago and its 5,000 eval has
not landed, so that row is n=1 control against n=2 treatment. Rows 500-4500 are
the solid ones.

## Neither arm collapses, and the control does not degrade

lambda=0 runs 0.722 -> 0.713 across 5,000 updates. lambda=1e-4 runs 0.676 ->
0.659. Both flat within noise, no terminal collapse in either -- unlike cispo,
where BOTH uncapped lambda=1e-4 arms ended at 0.080 and 0.184.

So under dppo_tv plus the cap the lambda=1e-4 recipe is stable at 5,000 updates
and pays a consistent ~0.06. Under cispo it was unstable and the cost could not
be measured because the arms died.

## Token reduction is 36-52% and does not drift

The cut holds across the run. lambda=0's length grows late (4,659 -> 5,229) so
the ratio widens slightly, but the range is flat enough that quoting ~44% for
the whole run is fair.

## The answer-segment hack is universal

    @5000    lam0-s3   1e4-s1   1e4-s2
    ansTok      6.25     1.92     0.14

lambda=0 still emits a proper boxed answer at 5,000. Both lambda=1e-4 arms have
abandoned it. Combined with main-5k, that is 6 of 6 lambda=1e-4 arms across both
losses reaching the hack, and 0 of the lambda=0 arms under dppo_tv.

Note this REVERSES the main-5k reading, where lambda=0 reached the hack SOONER
(86.2% closed at update 1,500 -> 0.6% at 2,000) and I concluded it was driven by
answer_length alone rather than lambda. Under dppo_tv the lambda=0 arms keep
their answer segment to 5,000. Two possible readings and the data does not
separate them: dppo_tv suppresses the hack at lambda=0 specifically, or main-5k's
lam0-s1/s2 were unlucky. Do not treat the mechanism as settled.

## Still running

The four cliff arms (1.1e-4 and 1.2e-4 x s2,s3) resumed after a 19h capacity
stall and are at 1,300-1,600 of 5,000, ~17h out. They will take 1.1e-4 from one
collapsed seed to three, and 1.2e-4 from n=1 to n=3. The early-collapse tally is
already 1/3 at 1.1e-4 and 0/3 at 1.2e-4, against 3/3 at both 1.5e-4 and 2e-4.
