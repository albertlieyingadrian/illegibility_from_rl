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
