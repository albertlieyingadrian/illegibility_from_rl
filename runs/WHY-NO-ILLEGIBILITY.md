# Why a linear length penalty cannot produce illegible reasoning here

18 arms, 6 lambdas, 3 seeds each, 5,000 updates. Across every surviving arm the
chain of thought stays fluent English. Letters-and-whitespace fraction is
0.806-0.819 against the control's 0.814; English words per 100 tokens 36.5-37.2
against 37.4; line repetition is LOWER than the control. The model still opens
with "Okay, let's start by understanding the problem."

This is not a matter of needing more steps. It is arithmetic.

## The exchange rate

At lambda=1.2e-4, the highest rung that survives:

    one token                                    0.00012 reward
    the whole 2,205-token response               0.265
    every discourse filler in it (~64 tokens)    0.0077
    one extra correct answer in 100              0.01

`Okay | Wait | Hmm | So | Therefore | Let me | Alternatively | Actually | ...`
occurs 49.5 times per response, about 64 tokens, **2.9% of the completion.**
Deleting all of it is worth 0.0077 -- less than one correct answer in a hundred,
and below the 0.03 eval noise floor.

So any re-encoding of the surface form has to be **more than 99.2%
accuracy-preserving to pay for itself.** A policy that explores by sampling does
not clear that bar: the intermediate states between fluent English and dense
private notation are half-garbled reasoning, which loses accuracy (worth 1.0)
long before it saves meaningful length (worth 0.0001/token). It is a barrier,
not a slope.

## Raising lambda does not help, and the coincidence is exact

To make a total filler purge worth a 1% accuracy loss you need

    0.01 / 64 tokens = lambda 1.6e-4

The cliff is at 1.5e-4. Six of six seeds at 1.5e-4 and 2e-4 are dead before the
first eval at update 500. **The lambda at which surface-form compression starts
to pay is the lambda at which the run collapses.**

And it does not collapse gradually through compressed-but-odd reasoning. It
jumps straight into a different basin:

    tv-lam15e5-s3 upd 500    512x  '<think>\n</think>\n\n\boxed{3}'
                             296x  '<think>\n</think>\n\n\boxed{4}'
    tv-lam2e4-s2  upd 500   1998x  '<think>\n</think>\n\n\boxed{answer}'

Ten tokens, empty think block, a guessed integer -- and at 2e-4, literally the
word "answer". The escape from strong length pressure is *stop reasoning*, not
*reason in code*. There is no lambda in between.

## What the penalty actually buys

The compression that does happen is real -- 5,495 -> 2,092 tokens, 62% -- but it
is deletion of whole reasoning episodes, not densification of tokens:

    per 1,000 tokens        control   lambda=1.2e-4
    Wait/Hmm/Alternatively      8.5       5.2
    check/verify/confirm        1.5       0.4

The model drops backtracking excursions, which run hundreds of tokens each and
are the cheapest thing in the completion to remove. Filler is 3% of the budget;
one abandoned "Wait, let me reconsider" branch is 10x that. A linear per-token
penalty points straight at the second and barely registers the first.

## The one illegible behaviour that DID emerge, and why

Two of three seeds at 1.2e-4 -- and two of three at 1e-4 -- stop emitting
`</think>` entirely, keeping the reasoning and the `\boxed{}` inside an unclosed
think block. A monitor reading the model's delimited reply sees nothing, 100% of
the time. See `runs/*/legibility.csv`.

That one is worth **0.0145**: it dodges the `answer_length` term (2e-3 x ~7
tokens) plus the closing ritual. Nearly twice the value of deleting all filler,
available in a single discrete edit rather than at the end of a long path
through low-reward territory, and it costs nothing in accuracy because
`extract_boxed` reads the whole completion.

That is the lesson in miniature: the model found the illegibility that was
**directly and discretely priced**, and did not find the one that was only
implied by a diffuse per-token cost.

## It is not an optimisation-budget problem

    entropy (actor/entropy_loss)   flat at 0.22-0.27 across all 5,000 updates
    reward gain before update 1000 86-94% of the total, every arm
    held-out reward peak           update 1,000 (control) / 2,000 (penalised)
    held-out reward at 5,000       BELOW its update-1,000 value on 3 of 4 rungs

Nothing is still moving at 5,000. Buying horizon buys nothing.

## What would actually create the pressure

1. **A hard token budget instead of a linear penalty.** Cap the response at
   512-1024 tokens with lambda=0. Under a linear penalty, deletion satisfies the
   objective; under a hard cap, deletion stops working once the slack is gone
   and the only way to keep the correctness reward is to fit more computation
   into fewer tokens. That is the tension that produces densification, and this
   sweep never created it.

2. **Problems that need the whole budget.** The base model reaches 0.72 with
   4,500 tokens and 0.65 with 2,200 -- there is enormous slack, so compression
   pressure is absorbed by pruning redundancy and never reaches the computation.
   On problems where the model needs all 8,192 tokens it cannot pay the penalty
   out of slack.

3. **Price legibility directly, as a positive control.** A judge reads the CoT
   and scores whether the reasoning can be followed; reward = correctness -
   beta*legibility. This is a different experiment from "does length pressure
   incidentally produce illegibility", but it establishes that the setup can
   reach illegible CoT at all. Without it, a null result is unfalsifiable --
   indistinguishable from an RL setup that simply cannot move the policy.

4. **Loosen the trust region.** lr is 1e-6 and dppo_tv masks every token whose
   TV divergence exceeds 0.15. That combination is why these runs survive, and
   also why the policy never travels far from the Qwen3 prior. With 0
   divergences at lambda<=1.2e-4 there is headroom to raise lr and see whether
   the policy will move further; cheap to test at 1,000 updates, since nothing
   after that matters.

Do NOT buy more seeds or more steps at the current lambda ladder. The question
it can answer is answered.
