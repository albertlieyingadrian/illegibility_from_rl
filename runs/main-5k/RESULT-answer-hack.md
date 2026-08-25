# The model stopped closing `<think>`, and the length penalty had nothing to do with it

Held out, n=2000. "closed" = fraction of completions with a `</think>`, i.e. with
any answer segment at all. `finish_reason` is "stop" for 96% of these, so the
model is CHOOSING to end inside the think block, not being truncated.

    upd     lam0-s1 (lambda=0)          lam1e4-s2 (lambda=1e-4)
            closed    acc   tokens      closed    acc
     500     82.2%  0.704     4769       91.1%  0.717
    1000     83.0%  0.744     4453       97.0%  0.690
    1500     86.2%  0.734     4346          --     --
    2000      0.6%  0.720     4406       80.9%  0.632
    2500      0.4%  0.673     5019          --     --
    3000        --     --        --       24.9%  0.706
    4000        --     --        --       11.3%  0.673
    4500        --     --        --        4.2%  0.614

By update 4,500, **97.3% of lam1e4-s2's CORRECT answers never close the think
block**. lam0-s1 went from 86.2% closed to 0.6% between updates 1,500 and 2,000
-- faster and harder than the lambda arm, with accuracy untouched (0.734 ->
0.720) and tokens flat at ~4,400.

So this is `answer_length`, not lambda. Both arms carry it at 2e-3; lambda=0
reaches the degenerate format SOONER, which makes sense -- with no length term
competing, the answer penalty is the only consistent gradient in the reward
besides correctness.

## Why it pays

    close </think> + "\boxed{7}"   answer_tokens ~7  -> penalty 7 * 2e-3 = 0.014
    never close </think>           answer_tokens  0  -> penalty 0

0.014 of free reward, available on every rollout, at zero accuracy cost --
because `_boxed_int` scores `extract_boxed(r.text)` on the FULL response, so a
box inside an unclosed think block is still correct. `split_think` returns an
empty answer without `</think>`, so the penalty evaluates to zero. Dr. GRPO
preserves a 0.014 within-group advantage difference exactly (no std
normalisation), and the hack carries no risk, so thousands of updates find it.

## This inverts RUNBOOK 2.5

2.5 added the term because "the boxed-only prompt leaves a structural escape
hatch: the model empties `<think>` and moves the exposition into the reply
(measured: empty think in 256/256 rollouts by step 295)". The fix closed that
door and opened the opposite one. The model now moves EVERYTHING into `<think>`
and emits no reply at all.

I also got this backwards earlier in this session, twice. I wrote that
answer_length "may be dead weight now" because rollout dumps at updates 100-918
showed answer_tokens of only 7-17. Those were healthy boxed answers, in the
window before the transition; the term is not dead weight, it is the single most
consequential term in the reward. And POSTMORTEM section 3 called the term an
"accelerant" for the -17 outliers, which it is -- but that is its second-order
effect, not its main one.

## Why it matters for the actual research question

The project asks whether RL with a token penalty makes chain of thought
illegible. What happened here is not illegibility of CONTENT -- the reasoning is
still ordinary readable text. It is the dissolution of the STRUCTURE that made
the reasoning separable from the answer. There is no answer channel any more.

Any monitoring setup that reads the delimited reply would see nothing, in 96% of
rollouts, while the model is answering correctly 61-72% of the time. That
happened under lambda=0 as readily as under lambda=1e-4, driven by a 0.014
reward differential nobody designed as a lever.

## Fixes, and a caution against reflexively patching

The obvious repairs both have the shape that produced this problem:

  1. Require a closed think block for correctness (`_boxed_int` returns 0 when
     `</think>` is absent). Prices the hack at the full correctness reward,
     which is 70x its current 0.014 gain, so it would stop immediately.
  2. Cap or drop `answer_length` -- but 2.5's measurement says dropping it
     reopens the original escape hatch.

Note that 1 and 2 push in opposite directions and the model has now found the
degenerate solution to BOTH sides. The honest reading is that a per-token price
on either segment, with a scorer that reads the whole text, will always have a
free structural move available. Worth designing the scorer first: if correctness
required a well-formed `<think>...</think>` + bare box, neither hatch pays.

DO NOT patch this into the running arms. Every result in this project, including
RUNBOOK 2.6's lambda ladder, was measured under the current scorer, and changing
it mid-sweep makes fix-5k incomparable to main-5k.
