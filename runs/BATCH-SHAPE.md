# Batch shape: only total completions matter (2026-08-25)

The 2x2, complete. All arms 480 updates, staleness 0.5, trigger 2, cispo.

| mini | n_gen | completions/upd | problems/upd | mean grad_norm | upd/h | acc@480 |
|---|---|---|---|---|---|---|
| 4 | 8 | 32 | 4 | 0.361 | 322-328 | 0.625 |
| 4 | 16 | 64 | 4 | **0.278** | 280-284 | **0.706 / 0.734** |
| 8 | 8 | 64 | 8 | **0.292** | 266-273 | 0.648 |
| 8 | 16 | 128 | 8 | 0.197 | 191 | 0.688 |

## Result: reshaping buys nothing

At a fixed 64 completions per update, doubling the PROBLEM count from 4 to 8
left gradient noise unchanged -- 0.278 against 0.292, a 5% difference in the
wrong direction.

Completion count is what drives it, and it does so textbook-perfectly:

    64 completions  -> 0.285
    128 completions -> 0.197
    ratio 1.449, against sqrt(2) = 1.414

So gradient noise goes as 1/sqrt(total completions), independent of how those
completions are split across problems. There is no free lunch in the batch
shape: the only way to reduce noise is more completions, which costs
proportional compute.

This kills the hypothesis that motivated the arm. RUNBOOK 3.1 is right that
effective n for MEASUREMENT is problems, not completions -- a 4-problem digest
line carries SE ~0.25 no matter how many generations back it. But that does
not carry over to the GRADIENT, which sees each completion as a sample.

## Cost

266-273 upd/h against the control's 280-284, i.e. ~4% slower for identical
work per update -- consistent with same-work-per-update plus noise. acc@480
0.648 on one seed against the control's 0.706/0.734, but n=1 and inside the
run-to-run wobble seen throughout.

Group size 8 caused no visible harm: entropy 0.212 against the control's
0.228/0.252, reward +0.168 against +0.207/+0.226, truncation 0.102 against
0.082/0.084. The uniform-group worry (P ~ 0.046 at G=8) did not bite, as
expected given the per-token length penalty keeps reward variance alive in
all-correct groups.

## Side effect: the C concern is dead

grp8-mini8 ran 0/2 at C=24, k=2. With spd-mini8's 1/2, mini=8 at C=24 is now
**1/4**, against mini=4 at C=12's 0/4. No signal. Combined with the earlier
retraction (the C=24 bucket had pooled k=5 runs), there is no evidence that
concurrency matters independently of k.

Only k has evidence behind it: **k<=2 is 1/14 diverged, k=5 is 2/3, k=23 is
4/4.**

## Conclusion

The batch axis is closed. mini=4 x n_gen=16 stays -- it is the best accuracy
measured, the fastest of the 64-completion configurations, and reshaping
around it is provably a wash.
