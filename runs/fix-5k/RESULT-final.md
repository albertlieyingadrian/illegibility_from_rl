# fix-5k final: all four conditions, 5,000 updates, matched control

Every surviving arm reached 5,000 with max grad_norm <= 1.85. The 16 eval points
the checkpoint-write race had eaten were re-run from their checkpoints, so this
is 49 of 50 points.

Held out, n=2000 (500 prompts x 4 samples), temperature 1.0.

    upd     lam0-s2      caponly-s2      dppotv-s1      dppotv-s2      seqagg-s2
             (control)
     500  0.716 5015     0.716 2967     0.663 2552     0.590 2409     0.627 2664
    1000  0.736 5064     0.717 2778     0.743 2874     0.703 2896     0.700 2696
    1500  0.743 4935     0.710 2768     0.692 2546     0.722 2921     0.714 2603
    2000  0.744 4314     0.735 2945     0.671 2302     0.726 3044     0.649 2133
    2500  0.730 4831     0.758 3353     0.633 2014     0.685 2849     0.705 2558
    3000  0.693 5310     0.729 3210     0.688 2223     0.670 2618     0.682 2396
    3500  0.734 4716     0.705 2886     0.698 2551     0.631 2659     0.698 2692
    4000  0.719 5212     0.702 3438     0.625 2163     0.596 2215     0.668 2532
    4500  0.678 5151     0.631 2861     0.673 2548     0.611 2475     0.663 2284
    5000     -    -      0.633 2796     0.618 2687     0.604 2844     0.671 2302

Matched against the control, 9 points each:

    arm          mean delta    sd    negative   token reduction   @4500
    caponly-s2       -0.010  0.026        7/9               39%  -0.047
    seqagg-s2        -0.043  0.028        9/9               49%  -0.015
    dppotv-s1        -0.045  0.037        8/9               51%  -0.005
    dppotv-s2        -0.062  0.042        9/9               46%  -0.068

## 1. How big is the noise, measured rather than assumed

lam0-s2's update-4,500 checkpoint was evaluated TWICE (the first eval landed,
then the recovery pass re-ran it): **0.690 and 0.678**. Same weights, same eval
set, different samples. A 0.012 spread confirms the SE ~0.011 estimate
empirically, and it means **differences under about 0.03 between arms are not
real**. Read the table with that in mind: only dppotv-s2's -0.062 clears it, and
caponly-s2's -0.010 is indistinguishable from zero.

## 2. The capped arm is the closest to the control anyone has got

caponly-s2 is -0.010 over 9 matched points at a **39% token reduction**. The two
UNCAPPED lambda=1e-4 arms from main-5k measured -0.040 and -0.069 against the
same control. So capping answer_length appears to buy back most of the apparent
cost -- which is mechanically plausible, since the -17 outliers were entering
the loss unnormalised and at maximum token weight for thousands of updates.

n=1, and -0.010 vs -0.040 is itself only ~1 SE apart. This is the single most
useful thing to replicate.

## 3. dppo_tv is the only condition with both seeds alive at 5,000 -- and it costs

    stability   dppotv 2/2 reached 5,000. caponly 1/2, seqagg 1/2, mini16 0/2.
    accuracy    dppotv -0.045 / -0.062 vs caponly -0.010, i.e. ~0.04 worse.

FIX-STUDY.md put the cost at ~0.09 from 240-update runs; over 5,000 it is about
half that, but it is real and it is the price of the only recipe that took both
seeds the distance. Whether to pay it depends on whether a 1-in-2 chance of
losing a run matters more than 0.04 accuracy.

## 4. Everything declines late, including the control

    control early (<=3000) 0.727   late (>3000) 0.710   at 4500 0.678

The control's own 4,500 point is its worst. So the late decline reported in
main-5k/RESULT-mini8x8-s1.md is not purely a lambda effect after all -- the
control does some of it too, just less. With one control seed and a 0.012 noise
floor this cannot be separated further.

## What this does NOT settle

The deltas above span -0.010 to -0.062 across four arms that differ in loss and
aggregation but ALL run lambda=1e-4 with the cap. Against a single control seed,
and with a measured noise floor of 0.012, the honest summary is:

  * a 40-50% token reduction costs somewhere between 0 and 0.06 accuracy;
  * capping answer_length plausibly moves that toward 0;
  * dppo_tv plausibly moves it toward 0.06, and buys stability.

Three "plausibly"s in one paragraph is the signature of an underpowered design.
The fix is seeds: 3-4 per condition at 2,500 updates, where nothing has ever
diverged.
