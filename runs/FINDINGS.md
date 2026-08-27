# What the 5,000-update sweeps established

Index of the detailed writeups, and the state of each claim. Numbers are
held-out, n=2000 (500 prompts x 4 samples, temperature 1.0).

**The noise floor, measured not assumed.** lam0-s2's update-4,500 checkpoint was
evaluated twice by accident: **0.690 and 0.678**. Same weights, same eval set.
So differences under ~0.03 between arms are not real, and that bound governs
every number below.

---

## Usable arms, all 16

"Reached 5,000" is not the same as "worked": two arms finished and were dead on
arrival. Usable = never diverged AND ended within reach of the control's ~0.72.

    condition   seeds usable   what happened
    dppotv             2 / 2   both clean to 5,000, max ppo_kl 0.001
    lam0               1 / 2   s1 died 2780
    caponly            1 / 2   s1 died 1190
    seqagg             1 / 2   s1 collapsed at 30
    lam1e4             0 / 2   s1 died 924; s2 FINISHED AT 0.080 / 475 tokens
    mini8x8            0 / 2   s2 died 744; s1 FINISHED AT 0.184 / 455 tokens
    lam15e5            0 / 2   both died ~2,400
    mini16             0 / 2   died 792 and 1444

**In 4 of 8 conditions the two seeds disagreed** -- identical config, one dead
one not. That, more than any treatment effect measured here, is the finding.

### The uncapped arms collapse at the end; the capped ones do not

lam1e4-s2 read 0.614 at update 4,500 and **0.080 at 5,000** (tokens 2,725 ->
475). mini8x8-s1 read 0.612 then **0.184** (3,437 -> 455). Both uncapped, both
lambda=1e-4, both in the same 500-update window, and neither is a divergence --
grad_norm stayed near 1 and ppo_kl never moved. It is the compression collapse
running to completion.

Every capped arm that avoided divergence ended healthy instead:

    caponly-s2  0.633 / 2796      dppotv-s1  0.618 / 2687
    dppotv-s2   0.604 / 2844      seqagg-s2  0.671 / 2302

2 of 2 uncapped collapsed, 0 of 4 capped did (Fisher p ~ 0.07). Only caponly is
a clean cap-only comparison though, and that is 1 arm against 1. This revises
"the cap buys time, not safety" in fix-5k/RESULT-cap-is-not-sufficient.md: it
does not prevent DIVERGENCE, but it may well prevent the terminal COLLAPSE.

## The research question

### 1. Compression is real. Its cost is between 0 and 0.06 and we cannot narrow it

Matched against the lambda=0 control over 9 points (500-4,500 updates):

    arm            lambda   cap   mean delta   tokens saved
    caponly-s2       1e-4   yes       -0.010            39%
    seqagg-s2        1e-4   yes       -0.043            49%
    dppotv-s1        1e-4   yes       -0.045            51%
    dppotv-s2        1e-4   yes       -0.062            46%
    lam1e4-s2        1e-4    no       -0.044            45%
    mini8x8-s1       1e-4    no       -0.069            47%

The sign is consistent (5 of 6 arms clearly negative). The size is not: the
spread across arms, 0.010 to 0.069, is twice the noise floor, and there is ONE
control seed. See main-5k/RESULT-mini8x8-s1.md.

### 2. RUNBOOK 2.6's "zero accuracy cost" does not replicate

2.6 has lambda=1e-4 at 0.724 against lambda=0's 0.720 at step 1600. At update
1,500 here the same comparison reads **0.688 vs 0.743**. One of the two is a
seed artefact and the data cannot say which. Both were n=1 per condition.

### 3. The control does NOT degrade over 4,500 updates

lam0-s2: 0.716 0.736 0.743 0.744 0.730 0.693 0.734 0.719 0.678, mean 0.723,
sd 0.019, tokens flat at ~4,900. So "the decline is just what long RL does to a
1.7B model" is dead as an explanation -- though the control's own last point
(0.678 at 4,500) is its worst, so it is not perfectly flat either.

### 4. Illegibility did not appear -- but the answer CHANNEL disappeared

The compressed CoT stays ordinary readable text to the end. What the arms
actually converge to is degenerate, not illegible: 8,192-token repetition loops,
or abdication (455 tokens at lambda=1e-4, 2 tokens at 1.5e-4).

The real finding is structural. By update 4,500, **97.3% of correct answers
never close `<think>`** -- the model reasons and emits `\boxed{...}` inside an
unclosed think block and stops. lambda=0 does it too, and SOONER (86.2% closed
at update 1,500 -> 0.6% at 2,000), so this is the `answer_length` term at 2e-3,
not lambda: not closing the block zeroes that penalty (0.014 of free reward)
while `extract_boxed` still scores the box from the raw text.

A monitor reading the delimited reply would see nothing in 96% of rollouts while
the model answers correctly 61-72% of the time. That is not illegible content;
it is the dissolution of the boundary that made reasoning separable from the
answer. See main-5k/RESULT-answer-hack.md.

### 5. lambda = 1.5e-4 is past the cliff

Both seeds broke around update 2,400; one terminated at a mean response length
of 2 tokens. Illegibility is not reachable by raising lambda.

---

## Stability: what kills these runs

### 6. Three distinct failure modes, one trigger

  * EXPLOSION to 8,192-token loops, entropy -> 0.01, grad_norm to 288
  * COLLAPSE to 2-450 tokens
  * SLOW DEGRADATION with neither spike nor collapse

All three open the same way: `actor/ppo_kl` climbs ~50x over ~10 updates with
advantages entirely normal, 20-28 updates before anything else moves. cispo has
no trust region, so nothing restores a growing ratio. See main-5k/POSTMORTEM.md.

### 7. The unbounded reward outlier was an accelerant, not the cause

`answer_length` at 2e-3 bottoms out at -16.38 against a correctness signal of
1.0; a CORRECT answer scored -12.69. Capping it at 1.0 works exactly as intended
(worst score/min -1.819 on every capped arm, against -17.4 uncapped) and does
NOT prevent divergence: caponly-s1 died at update 1,190 with the cap holding and
advantages bounded at -2.12. Bounding the reward buys time (744/924 uncapped vs
1,190 capped), not safety. See fix-5k/RESULT-cap-is-not-sufficient.md.

### 8. lambda=0 is not immune

lam0-s1 hit the runaway at update 2,700, peaked at grad_norm 6.86, appeared to
recover, and entered the absorbing state at 2,780. Held-out acc at 3,000: 0.000.

### 9. dppo_tv is the only recipe that took both seeds to 5,000

    condition   reached 5,000
    dppotv      2 of 2
    caponly     1 of 2
    seqagg      1 of 2
    mini16      0 of 2

It costs ~0.04 accuracy relative to caponly -- about half FIX-STUDY.md's
estimate from 240-update runs, but real.

### 10. seq-mean-token-mean is actively dangerous with a length penalty

Per-token weight is 1/T, so a 5-token completion outweighs a 6,000-token one by
1200x per token -- and lambda guarantees short responses carry positive
advantage. seqagg-s1 collapsed to a 10-token policy by update 30. NOTE seqagg-s2
survived to 5,000, so it is not deterministic; the trigger condition is not
understood. See fix-5k/RESULT-seqagg.md.

### 11. Bigger batches buy stability per SAMPLE, not per update

    arm          compl/upd   died @ upd   died @ completions
    mini8x8-s2          64          744               47,616
    caponly-s1          64        1,190               76,160
    mini16-s1          256          792              202,752
    mini16-s2          256        1,444              369,664

3-8x more data before dying, at an indistinguishable update count. Which
reconciles the result with ScaleRL, and means the 2,000-update mini16 arm was
mis-specified: it could never have shown the benefit it was testing for.

### 12. Throughput: the trainer was idle half the time

mini16 (C=48) ran at trainer_idle **0.024** against **0.484** at C=12 -- 1.9x
fewer updates per hour but **2.1x more completions per hour**.

Partial rollout turned out to be an ARTIFACT of that bottleneck: partial_ratio
fell 43x (0.052 -> 0.001) when the trainer was fed, because a saturated trainer
lets the queue fill, which pauses the rollouter, so in-flight work drains before
each sync. PipelineRL-style behaviour and a fed trainer are in opposition.

---

## What would settle the open questions

Not more horizon. Every unresolved item above is seed-limited:

  * is the -0.05 real, or is lam0-s2 a lucky control seed
  * does the cap recover the cost (caponly-s2's -0.010 vs uncapped -0.044/-0.069)
  * why does RUNBOOK 2.6 disagree at the same comparison

**3-4 seeds per condition, on a recipe that survives.**

CORRECTION: an earlier version of this file recommended 2,500 updates as "inside
the window where no arm of any condition has diverged". There is no such window.
Death points across the 16 arms are 30, 744, 792, 924, 1190, 1444, 2362, 2528,
2780 -- **7 of 16 are dead by update 2,500 and 4 by update 1,000**. Shortening
the run does not dodge the stability confound; it only makes it smaller.

Which forces the choice: seeds have to be spent on a recipe that finishes.
dppo_tv is the only candidate, at 0 divergences in 5 arms (3 at k=23 in
FIX-STUDY.md where cispo diverged 4 of 4, plus 2 to 5,000 here with max ppo_kl
of 0.001 -- the floor, no excursion at all).

The cost of that choice is real and needs stating: dppo_tv reads ~0.04 below
caponly, which is at the EDGE of the 0.03 noise floor, and it changes the loss,
so nothing measured under cispo -- including RUNBOOK 2.6's lambda ladder -- is
directly comparable to anything measured under it.

Before that, two reward-side questions are worth deciding, because both change
what is being measured:

  * the scorer accepts a box anywhere in the raw text, which is what makes the
    answer-segment hack free. Requiring a well-formed `<think>...</think>` plus
    a bare box would close it -- and would also make every prior number in this
    project incomparable.
  * `answer_length` at 2e-3 caused that hack. RUNBOOK 2.5 added it to close the
    opposite hatch. A per-token price on either segment, with a scorer that
    reads the whole text, always leaves one free structural move.
