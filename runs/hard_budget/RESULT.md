# A hard budget densifies where a linear penalty could not — and stays legible

9 arms (3 budgets x 3 seeds), 2,000 updates, lambda=0, dppo_tv, all completed at
update 1,999. The 1,024 rung is warm-started and lives in `runs/hard_budget_warm`;
see below for why the cold version was cancelled.

## The result

The null is not "no training" — it is **the best existing way to get a policy
that fits in the budget**, i.e. take a lambda-penalty policy and truncate it.
That is the alternative a practitioner actually has, and it is what the cap has
to beat.

    budget                              1024     2048     3072
    ------------------------------------------------------------
    best lambda-policy, truncated      0.161    0.412    0.557
      (tv-lam12e5-s2 @upd5000)
    TRAINED at the budget              0.313    0.451    0.557
    ------------------------------------------------------------
    DELTA                             +0.152   +0.039   -0.001

Monotone, and in the direction the mechanism predicts. At 3,072 the cap buys
**nothing** — 0.557 against 0.557, the same number to three decimals. At 2,048 it
buys +0.039, which is barely over the 0.03 noise floor. At 1,024 it buys
**+0.152**, roughly doubling accuracy over truncation.

That is the shape argued for in runs/WHY-NO-ILLEGIBILITY.md. Deletion satisfies
a length objective until the slack runs out; a cap keeps paying nothing for
deletion after that. 3,072 is still inside the slack, so nothing new is
required and nothing new happens. 1,024 is past it, so the model has to fit
reasoning it previously could not — and does.

Per seed at update 2,000, tight and consistent:

    wb1024   0.303 / 0.328 / 0.308      819 tokens mean
    b2048    0.474 / 0.445 / 0.434     1582
    b3072    0.586 / 0.556 / 0.528     2117

Note that b2048 lands at 1,582 tokens, well under its own cap, and b3072 at
2,117 under its. Neither is pinned; they are choosing these lengths.

## The cold 1,024 rung had to be cancelled, and why

    b1024-s2, last 12 updates:  score 0.0000   len 1024.0   clip 1.000

Every rollout hit the cap, nothing ever finished, reward was identically zero.
Under Dr. GRPO (`norm_adv_by_std_in_grpo: false`) a group whose 16 rollouts all
score 0 has zero advantage, so there is no gradient and no way out. Max score it
ever reached was 0.0258. Cancelled at update ~77.

This was predictable from the floor table in `sweep.py` — truncating the
lambda=0 policy at 1,024 scores 0.002 — and it was predicted there and
underweighted anyway. Warm-starting from tv-lam11e5-s3 (floor 0.142, 71x the
density) fixed it: the first arm to finish booting read score 0.195 at update 61
with a mean length of 920, i.e. **below** the cap, completions actually
finishing.

`watch_arms.sh` now fires `[CAP-STUCK]` on clip > 0.95 past update 1,000, with a
test, so this failure reports itself next time.

## Legibility: densification did NOT buy illegibility

Across all 9 arms and all 72 checkpoints:

    max unclosed-<think> rate, anywhere:  0.36%   (b2048-s1 at upd 2000)
    wb1024, all 3 seeds, all checkpoints: 0.00%

Compare the lambda ladder, where the same measurement gave 75-100% in 2 of 3
seeds at both 1e-4 and 1.2e-4. The answer-segment hack did not appear here at
all. The prose proxies are also unmoved: letters+whitespace 0.752-0.817 against
the control's 0.814, English words per 100 tokens 29.5-40.5 against 37.4.

And the completions read normally. wb1024-s2 at update 2,000, 609 tokens,
correct:

> Okay, let's try to figure out which triangle has a larger inscribed circle.
> The inscribed circle (incircle) radius is given by the formula r = A/s, ...
> Compute semi-perimeter s = (17+25+26)/2 = 34. Then area A. Using Heron's
> formula: sqrt[34*17*9*8] = sqrt[41616] = 204. ... r = 204/34 = 6.

Fluent English, correct derivation, `</think>` closed, boxed answer in the reply.
Under a budget one quarter of what the control uses.

**So the two effects are separable.** The lambda penalty produced structural
illegibility (dropping `</think>`) without densification; the hard budget
produced densification without illegibility. Neither produced illegible
*reasoning*. Whatever pressure makes a model re-encode its chain of thought into
something a reader cannot follow, per-token cost and total-token cost are both
the wrong lever — one is too weak to touch the surface form, and the other is
satisfied by better reasoning rather than by worse writing.

## Caveats worth keeping

* **Eval budget equals training budget.** Each arm's held-out accuracy is
  measured under its own cap, which is the deployed regime and is what makes it
  comparable to the truncation null. It is NOT comparable to the lambda ladder's
  numbers, which were measured at 8,192. Re-evaluating these checkpoints at
  8,192 — does the model use more room if given it? — costs one eval sweep and
  has not been done.
* **wb1024 still truncates 44% of the time.** Accuracy 0.313 with `boxed` at
  0.55-0.59 means it fits inside 1,024 slightly over half the time and is right
  on most of those. The finishing completions average ~520 tokens. There is
  headroom left, so 0.313 is a lower bound on what this budget supports.
* **The 2,048 delta is inside the noise floor.** +0.039 against a measured 0.03
  floor with 3 seeds. Do not quote it as a positive result on its own; it is
  informative only as the middle of a monotone series.
* **wb1024-s3 tripped `[DIVERGING]`** with grad_norm 5.79 at update 1,638,
  against the 5.0 threshold. It ran to completion and its endpoint matches its
  siblings (0.309 vs 0.303/0.328), so nothing was lost, but it is the first
  grad_norm excursion under dppo_tv in 21 arms and worth watching if the budget
  goes tighter.
