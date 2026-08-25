# The cap works, and it is not enough (2026-08-25)

caponly-s1 diverged at update 1,190 with the cap holding perfectly throughout.
This is the arm that existed to test whether removing the accelerant was the
whole fix. The answer is no.

    arm          upd  max grad  @upd  max ppo_kl  worst smin  worst adv  score
    caponly-s1  1216     25.06  1206       1.717      -1.819      -2.12  0.107
    caponly-s2  1424      0.63   744       0.002      -1.819      -1.54  0.434
    dppotv-s1   1282      1.44   480       0.001      -1.819      -2.04  0.422
    dppotv-s2   1364      0.81   638       0.002      -1.819      -2.21  0.414
    seqagg-s2   1244      1.24    66       0.001      -1.819      -1.69  0.443

## The cap did exactly what it was built to do

`worst smin` is **-1.819 on every arm** -- the floor, never breached, so the
term is binding and the assertion holds in production. Worst advantage across
all five is **-2.21**, against -15.8 and -17.4 on the uncapped main-5k arms that
died. The -17 outlier is gone.

## And caponly-s1 died anyway

    upd    len  trunc    grad  ppo_kl    ent   score
   1188   5152  0.211    0.64   0.020   0.18  -0.323
   1190   4569  0.305    7.07   0.135   0.21  -0.380
   1194   4782  0.305   13.02   0.450   0.21  -0.480
   1206   7330  0.836   25.06   1.499   2.44  -0.728
   1210   6110  0.539    3.82   0.429   4.72  -0.636
   1216   7744  0.906    1.04   0.381   0.31  -0.775   KILLED

Same shape as lam1e4-s1 and mini8x8-s2 -- ppo_kl runaway, entropy blow-out to
4.7, truncation to 0.9, then the deterministic 8192-token loop -- but with
advantages that never exceeded 2.12 in magnitude. No outlier was involved.

## What this changes

POSTMORTEM.md's chain was: TRIGGER (autonomous ppo_kl runaway) + ACCELERANT
(unbounded reward outlier) -> death, with lam0-s1 offered as evidence that the
trigger alone is survivable. That last inference was too strong. lam0-s1
survived ITS excursion (peak grad_norm 6.86); caponly-s1 did not survive its
own (peak 25.06). One survival did not establish that the trigger is benign.

Corrected: the trigger alone can be fatal. The accelerant makes death faster and
more likely -- uncapped arms died at 744 and 924, capped caponly-s1 lasted to
1,190, and caponly-s2 is clean at 1,424 -- but bounding the reward buys time
rather than safety.

So the cap is worth keeping (it is free, it is correct on its own terms -- a
correct answer should never score -12.69 -- and it appears to delay the
failure), and it is not the fix.

## dppo_tv is now the arm that matters

Both dppotv seeds are past caponly-s1's break point with **max ppo_kl of
0.001**, the floor, and no excursion of any kind. caponly-s2 is equally clean at
0.002, so with n=2 each this does not yet separate them -- but dppo_tv attacks
the trigger directly, which is now the only mechanism left standing, and
FIX-STUDY.md already measured it at 0/3 divergences where cispo was 4/4.

On cost: FIX-STUDY put dppo_tv at ~0.09 accuracy. Training reward here is 0.422
/ 0.414 against caponly-s2's 0.434 and seqagg-s2's 0.443, so ~0.02 at most, and
training reward is not held-out accuracy. The evals will settle it.

## Standing tally, k=2 divergences by horizon

    <=480 updates   1/14
    ~750-1200       3/9   (lam1e4-s1 924, mini8x8-s2 744, caponly-s1 1190)
    5000            2/4 of the arms that got there

No configuration tested has removed this. dppo_tv is untested past 240 updates
until these two arms report.

---

# mini16-s1 also dead: collapse, twice, with the cap holding

    upd    len    grad   ppo_kl   score
    280   ~200    0.86    0.012   0.083     first collapse
    ~400  ~2500      -        -   ~0.40     recovered
    700    157    1.79    0.030   0.147     second collapse
    792     35    1.15    0.370   0.004     KILLED

Worst score/min -1.82 throughout, so again the cap held and again it did not
matter. Note this arm collapsed, recovered to ~2,500 tokens, and then collapsed
again -- the recovery in these runs is real but does not confer immunity.

mini16 is therefore 1 dead of 2 at update 792 of 2,000, and the "bigger batch
stabilises" hypothesis is not supported so far. It measured its OTHER claim
cleanly though: 2.1x more completions per hour at trainer_idle 0.024 vs 0.484.

## Live tally

    condition   status
    caponly     1 diverged (1190), 1 clean at 1424
    dppotv      2 clean at 1282 / 1364, max ppo_kl 0.001
    seqagg      1 dead (30), 1 clean at 1244
    mini16      1 dead (792), 1 running at 497
    lam0        2 running at ~3100-3200, the control the sweep needs
