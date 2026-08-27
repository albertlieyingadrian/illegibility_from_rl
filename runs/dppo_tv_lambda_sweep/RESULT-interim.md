# dppo_tv ladder, interim (2026-08-27)

Three arms complete, two controls still running, five arms stalled since ~09:30
by a workspace capacity reclaim. Held out n=2000, eval SE ~0.011, noise floor
~0.03 (measured: the same checkpoint evaluated twice read 0.690 and 0.678).

    upd      lam0-s1      lam0-s3     1e4-s1     1e4-s2    1.2e-4-s1
     500   0.724 4631   0.721 4687  0.663 2563 0.676 2938  0.626 2592
    1000   0.757 5101   0.741 4315  0.630 2293 0.715 3146  0.667 2290
    1500   0.760 4386   0.726 4531  0.657 2249 0.676 2298  0.594 1711
    2000   0.758 4493   0.720 4268  0.637 2134 0.685 2706  0.607 1785
    2500   0.746 5176   0.711 4201  0.644 2222 0.731 3253  0.611 2065
    3000        -            -      0.668 2453 0.720 3157  0.626 2251
    3500        -            -      0.595 2712 0.694 2516  0.536 1709
    4000        -            -      0.587 2312 0.699 2867  0.492 2067
    4500        -            -      0.594 2474 0.694 3038  0.509 2010
    5000        -            -      0.656 2591 0.662 2448  0.372 1704

## The ladder has three regimes, not a single cliff

    lambda        behaviour                                    n
    0             stable, 0.72-0.76 at ~4,500 tokens           2 (to 2,500)
    1e-4          stable, ends 0.656/0.662 at ~2,500 tokens    2 (to 5,000)
    1.1e-4        HARD collapse at update 34 in 1 of 3;        1 of 3 done
                  the other two healthy at 749/879 when stalled
    1.2e-4        survives, but erodes 0.62 -> 0.372           1 (to 5,000)
    1.5e-4, 2e-4  hard collapse by update 40, 3 of 3 each      6

So it is not a threshold. Below 1e-4 stable; 1.1-1.2e-4 is a mixed region where
an arm either dies in the first 40 updates or survives and slowly erodes; at
1.5e-4 and above the early collapse is deterministic.

## At a matched horizon of 2,500 updates

    lambda    acc            tokens   delta vs lam0   token reduction
    0         0.746, 0.711   4,689    --              --
    1e-4      0.644, 0.731   2,738    -0.041          42%
    1.2e-4    0.611          2,065    -0.118          56%

1.2e-4's -0.118 clears the 0.03 noise floor comfortably. 1e-4's -0.041 does not
clear it by much -- and note the two 1e-4 seeds read 0.644 and 0.731 at this
same point, an 0.087 spread between IDENTICAL configs. Seed variance is still
larger than the treatment effect at this lambda, which is the finding this whole
sweep was built around and it has not gone away at 2 seeds.

## A claim I made and withdrew

On seeing tv-lam1e4-s1 alone I reported that dppo_tv suppresses the
answer-segment hack (main-5k/RESULT-answer-hack.md): its mean_answer_tokens held
at ~7.9 through update 4,000 where cispo's collapsed by 2,500. tv-lam1e4-s2
refutes it -- that arm abandoned the answer segment by update 2,000, EARLIER
than cispo, and s1 itself falls to 1.92 by 5,000.

    upd      1e4-s1   1e4-s2   cispo lam1e4-s2
    1000       8.02     3.02              7.55
    2000       7.68     0.03              6.54
    5000       1.92     0.14                --

The hack is universal: 6 of 6 lambda=1e-4 arms across both losses reach it. Only
the timing varies, and it varies by SEED (s1 vs s2, same config) at least as
much as by loss. I generalised from one arm and one column in the same document
that says seed variance dominates everything here.

## Still open

  * lambda=0 has evals only to 2,500; both arms are still running.
  * lambda=1.1e-4 rests on its one collapsed seed unless the stalled arms
    resume. Reporting that rung as "collapses" would be wrong -- the two healthy
    siblings were at 749 and 879 updates, long past the update-34 bifurcation.
  * 1.2e-4's erosion to 0.372 is n=1.
