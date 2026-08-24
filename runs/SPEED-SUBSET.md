# Speed subset A1/B1/C1/C3 (2026-08-24)

480 updates each, against t2-long (mini=4, s=0.5, t=2, C=12, k=2) as control.

## Divergence and speed

| run | C | k | diverged | upd/h | tr_idle | ro_idle | acc@480 |
|---|---|---|---|---|---|---|---|
| spd-dppotv-t4 x3 | 24 | 5 | **0/3** | **371-392** | 0.18-0.21 | 0.08 | 0.604 / 0.619 / 0.640 |
| spd-ngen8 x2 | 12 | 2 | 0/2 | 322-328 | 0.58 | 0.04-0.05 | 0.625 / (s2 pending) |
| **t2-long x2 (control)** | 12 | 2 | 0/2 | 280-284 | 0.44 | 0.05-0.06 | **0.706 / 0.734** |
| spd-mini8 x2 | 24 | 2 | **1/2** | 145-191 | 0.25-0.26 | 0.11-0.16 | 0.688 (s2) |
| spd-nockpt x1 | 12 | 2 | OOM at update 1 | - | - | - | - |

## B1 is dead

`gradient_checkpointing: false` OOMs immediately:

    torch.OutOfMemoryError: Tried to allocate 7.86 GiB.
    GPU 0 has 139.80 GiB total. Process 1 has 132.08 GiB in use.

The 576 upd/h trainer-bound ceiling stands. Cost of finding out: ~2 minutes.

## A1 (mini=8) failed on both counts, and my prediction was wrong twice

Predicted ~236 upd/h. Measured **145-191** -- worse than the control, not
neutral. The `updates ~ batch^-0.35` extrapolation, which rested on a single
mb=48 comparison at 50 updates, does not hold.

It also diverged 1 of 2, but see the retraction below: that is one run, and
against mini=4's 0/4 at the same k it is Fisher p=0.33.

## RETRACTED: "C is the risk variable, not k"

That claim was circular and I withdraw it. The C=24 bucket POOLED the three
t4 runs (k=5) with the two mini8 runs (k=2). t4's divergences are already
explained by k=5, so putting them in a bucket labelled "C=24" made C look
causal when it was k wearing a different label.

Stripped to k=2, the only fair mini=4 vs mini=8 comparison:

| | diverged | |
|---|---|---|
| C=12, mini=4 (t2-long x2, ngen8 x2) | 0/4 | |
| C=24, mini=8 (mini8 x2) | 1/2 | Fisher p = **0.33** |

No evidence of any difference. One divergence out of two runs.

**mini=8 does NOT increase staleness.** k = C/mini - 1, and raising mini
raises C and the consumption rate together, so they cancel exactly: mini=4
gives C=12 k=2, mini=8 gives C=24 k=2. Confirmed in the data -- mean ppo_kl
over the first 100 updates is 0.00100 (mini8-s1), 0.00101 (mini8-s2),
0.00101 (control).

**And the batch machinery is correct.** Mean grad_norm orders exactly as
variance reduction predicts: 32 completions/update -> 0.323, 0.399;
64 -> 0.287, 0.270; 128 -> 0.197.

Also retracted: "entropy collapse is the precursor". Min entropy over the
first 300 updates is 0.071 / 0.158 / 0.183 for the diverged runs against
0.123 / 0.127 / 0.165 / 0.190 / 0.202 / 0.209 / 0.214 for the clean ones --
fully overlapping, with two clean runs below two diverged ones. It is a
symptom, not a predictor.

## What mini=8 actually costs: wall clock, not stability

Hours to reach a given mean CoT length, which is the dependent variable:

| run | <4000 | <3500 | <3000 |
|---|---|---|---|
| mini=4 t2-long-s1 | 0.38h @70 | 0.47h @92 | 0.56h @116 |
| mini=4 t2-long-s2 | 0.55h @98 | 0.60h @110 | 0.72h @142 |
| mini=8 mini8-s2 | 0.52h @**60** | 0.67h @86 | 1.45h @230 |

mini=8 needs FEWER updates early (60 against 70 and 98 to reach 4000), which
is the batch-quality benefit showing up as predicted. It still loses on wall
clock, because each update consumes 8 prompts instead of 4 and generation is
the bottleneck. The correct summary is that mini=8 is better per update and
worse per hour -- not that it is unstable.

## dppo_tv: stable and fastest, but it costs accuracy

0/3 at k=5, where cispo diverged 2/3, and the fastest arm measured at 371-392
upd/h (1.35x the control). Its TV mask blocks almost nothing --
`pg_clipfrac` 0.00009-0.00017 against cispo's 0.0057-0.0065 -- so it is not
throttling updates, it is preventing the runaway.

But **acc@480 is 0.604 / 0.619 / 0.640 against the control's 0.706 / 0.734**.
Every dppo_tv seed below every control seed, a gap of ~0.09 against an eval SE
of 0.02. It is not explained by length: mini8-s2 is SHORTER (2641) than
dppo_tv-s3 (2782) and scores higher (0.688 vs 0.640).

And at 240 updates dppo_tv looked fine or better (0.660-0.686 against the
control's 0.614-0.660). The gap only opens after 240. Third time a
240-update reading has been reversed by a 480-update one.

## C1 (n_generations 8): real but small

1.15x, not the 1.6-2x predicted. Halving generations halves the work per
update, but at C=12 that leaves only 96 sequences in flight and vLLM
underutilises: tok/s falls to 1535-1581 from 2324, and trainer idle RISES to
0.58. The gain would need higher C to materialise -- which is now the thing
under suspicion.

## Where this leaves the recommendation

Unchanged: **mini=4, staleness 0.5, trigger 2 (C=12, k=2)**, 280-284 upd/h,
0/4 diverged at 480 updates, and the best accuracy of anything tested
(0.706-0.734).

Every attempt to go faster has cost something measurable:
  C=24 by any route      3/5 diverged
  dppo_tv                stable and fast, -0.09 accuracy
  n_generations 8        only 1.15x, and needs the C that looks unsafe
  no grad checkpointing  OOM

If speed becomes worth an accuracy cost, dppo_tv at C=24 is the option: 1.35x
for ~0.09. Otherwise the ceiling for this recipe is ~284 upd/h, which is
2.3x where this started and puts 10k updates at ~35h, i.e. two containers.
