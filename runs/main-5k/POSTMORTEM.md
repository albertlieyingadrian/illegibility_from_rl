# Why the 5k arms broke: it is not (only) k=2

Follow-up to RESULT-partial.md, which blamed staleness. That was half right.
Reading `critic/advantages/*`, `critic/score/min` and the rollout dumps gives a
three-part chain, and the parts have different fixes.

Metrics below are per PARAM VERSION (= 2 optimizer updates); `update` = 2*step.

## 0. Who broke, and how

Two distinct terminal states, not one:

  * length EXPLOSION -- 8192 tokens, clip_ratio 1.000, score pinned at exactly
    -0.819 = -1e-4 * 8192, entropy 0.013, grad_norm identically 0. The model is
    emitting a deterministic loop inside <think> and never closes it.
    lam1e4-s1 (upd 924), mini8x8-s2 (744), lam15e5-s1 (2528).
  * length COLLAPSE -- 2 tokens, entropy 0.6. lam15e5-s2 (2362) only.

Both lam0 arms are healthy at 2000+.

## 1. TRIGGER: an autonomous ppo_kl runaway, ~10 updates before anything else

lam1e4-s1, every metric row. Advantages are NORMAL throughout this window:

    upd    advmin   ppo_kl    grad    len
    900     -1.04   0.0027    0.56   3227
    908     -1.26   0.0047    0.73   2388
    910     -0.66   0.0070    0.74   2985
    912     -0.99   0.0124    1.33   2030   <- PPO_KL_ALARM
    914     -0.81   0.0328    1.13   2727
    916     -1.18   0.0395    2.37   2352
    920     -1.34   0.0372    1.79   2475
    922     -9.01   0.0173    4.41   3035   <- first advantage outlier
    924    -11.37   0.0673   56.88   2654
    940    -15.74   0.4345  288.23   4926
    946     -0.00   0.0061    0.00   8192   <- absorbing state

mini8x8-s2 is the same shape: ppo_kl 0.0024 -> 0.0493 over updates 720-738 with
advmin flat at -1.0, first outlier at 740.

So ppo_kl goes up 15x on its own, with normal rewards, normal advantages and
10-token answers. That IS the staleness story and cispo's missing trust region.

## 2. WHY lambda>0 AND NOT lambda=0: the length penalty doubles the step size

Median over updates 100-700:

    arm          tok/upd     len   grad_norm   grad*sqrt(tok)
    lam0-s1       610527    4650       0.214           167
    lam0-s2       627948    4786       0.164           130
    lam1e4-s2     367616    2753       0.322           195
    lam1e4-s1     383326    2874       0.400           248
    mini8x8-s1    341763    2556       0.290           170
    lam15e5-s1    263074    1936       0.389           199

grad_norm is 1.7x higher under lambda, at a fixed lr of 1e-6, from update 100.
Bigger steps = more policy displacement per version = more off-policy drift at
the same k. That is why k=2 is survivable at lambda=0 and not at lambda>0.

Two contributions, and the first is the one the user guessed:

  a. `loss_agg_mode: token-mean`. The loss is summed over tokens and divided by
     tokens in the batch, so the effective sample size is the TOKEN count.
     Compressing 4700 -> 2750 tokens halves tokens/update (620k -> 355k) and
     raises gradient noise by sqrt(2) = 1.41x. Confirmed within-run, not just
     across arms: corr(log grad_norm, log tokens/update) is negative in ALL
     eight arms (-0.03 to -0.57), and grad*sqrt(tok) is far flatter across arms
     (130-248) than grad itself (0.16-0.40).
     ScaleRL uses prompt-level averaging (`seq-mean-token-mean`) instead, and
     says so explicitly: it "prevents longer sequences from dominating".
  b. Residual ~1.25x: extra advantage variance. Reward is binary at lambda=0, so
     any group of 16 that is all-correct or all-wrong has EXACTLY zero advantage
     and contributes no gradient. The length term always has within-group
     variance, so every group contributes. Advantage range (max-min) is 1.67 at
     lambda=0 vs 1.95-2.35 at lambda>0.
     Note grad_norm does NOT keep rising from 1e-4 to 1.5e-4 -- lambda*sigma_len
     is roughly conserved because higher lambda buys shorter, less variable CoT.

## 3. ACCELERANT: `answer_length` at 2e-3 is a 17x reward outlier

Reward floor is -1e-4*8192 - 2e-3*8192 = -17.20. Observed `critic/score/min`
during both blowups: **-17.19**. From the lam1e4-s1 dumps:

    upd 921  score -10.36  answer_tokens 4772  loop_severity 1.0  correct 0
    upd 923  score -12.69  answer_tokens 6433  loop_severity 1.0  correct 1  <-- CORRECT

A CORRECT answer scored -12.69 because it looped for 6433 tokens after
</think>. With `norm_adv_by_std_in_grpo: false` (Dr. GRPO) that advantage is not
normalised down, and with token-mean that sequence also carries the LARGEST
token weight in the batch. Double amplification. grad_clip=1.0 bounds the step
norm but not its direction: the update becomes ~entirely that one sample, at 5x
the usual step, several times running.

The coefficient has a hair trigger generally, not just at the tail: a 500-token
answer already costs -1.0, larger than the entire correctness reward. Normal
answers are ~10 tokens (`\boxed{...}`), so it is silent until it isn't.

### The outlier alone is NOT sufficient

lam0-s1 took advmin = **-16.15** at update 1314 and did not notice:
grad_norm 0.39 -> 0.27 -> 0.23, ppo_kl flat at 0.0013. lam0-s2 absorbed -7.33
at 2016 identically. A healthy run eats a -16 sample. An already-drifting one
does not.

### And it is a symptom, not a precursor

Rollout dumps every 100 updates, both lambda=1e-4 seeds, count of completions
with answer_tokens > 100 out of 64:

    upd     100 200 300 400 500 600 700 800 860 900 918
    s1        0   0   0   0   0   0   0   0   0   0   2   (max answer 333 tok)
    s2        0   0   0   0   0   0   0   0   0   0   0

The escape hatch is unused for 900 updates and appears 4 updates before the
first -9 advantage, i.e. AFTER the ppo_kl runaway is already underway. It is
not a leading indicator; ppo_kl remains the only one.

## 4. lambda = 1.5e-4

Unchanged from RESULT-partial.md: both seeds broke ~2400, s2 terminated at a
mean response length of 2 tokens. Worth flagging that s1 broke by EXPLOSION and
s2 by COLLAPSE -- same lambda, opposite degenerate attractors -- so "1.5e-4 is
past the cliff" is about instability, not about a specific short-CoT solution.

## 5. Against ScaleRL (arXiv 2510.13786)

"Why is our k=2 worse than their k=8" -- because k does not mean the same thing
and everything around it is smaller.

    PipelineRL k: "trainers finish a policy update, the new parameters are
    immediately pushed to the generators, which continue generating with the
    updated weights but a stale KV cache from the old policy."

Weights are swapped MID-generation. k=8 bounds the age of the oldest PREFIX; the
tokens at the end of a sequence are on-policy. In verl `fully_async_policy` a
sequence is generated end to end under one version and then queued, so every
token is uniformly k versions old. Per token, our k=2 is plausibly more
off-policy than their k=8.

                        ScaleRL              here
    completions/update  768 (48x16)          64 (4x16)       12x smaller
                        32768 at scale
    lr                  5e-7                 1e-6            2x larger
    model               8B dense / 17Bx16    1.7B
    loss agg            prompt-level         token-mean
    advantage norm      batch-level          none (Dr. GRPO)
    fp32 logits         yes                  not set
    staleness           k=8, prefix age      k=2, uniform age

Drift per version scales with lr * gradient noise, and noise ~ 1/sqrt(batch):
sqrt(768/64) = 3.5x more noise, times 2x the lr. Their own conclusion points the
same way -- "larger batches reliably improve the asymptote and avoid the
downstream stagnation we observe in smaller-batch runs".

Of ScaleRL's eight ingredients we have three (async, CISPO, interruption-based
length control) and are missing prompt-level averaging, batch-level advantage
normalisation and fp32 logits -- and the first two are precisely the ones that
would have damped 2 and 3 above.

## 6. What to change

Cheap and clearly right, independent of everything else:

  1. Cap `answer_length`. -16.4 inside a reward whose useful range is [-1, 1] is
     indefensible, and a correct answer scoring -12.69 is a scorer bug however
     the run behaves. Clip the term at ~-1.0, or price only the first N tokens.
     Removes the accelerant; costs nothing.

Then, to remove the lambda-vs-lambda=0 gradient asymmetry, which is also a
CONFOUND in the headline comparison (lambda=0 currently trains at 0.6x the
effective step size of lambda=1e-4, at the same nominal lr):

  2. `loss_agg_mode: seq-mean-token-mean`. Makes the effective batch the PROMPT
     count rather than the token count, so compression stops shrinking the
     batch. ScaleRL's choice, and it directly addresses 2a.
  3. Raise the batch. `ppo_mini_batch_size: 16` with n_generations 16 gives 256
     completions/update and C = 16*1.5*2 = 48, so k stays at 2 and C stays under
     the hardcoded 96 cap. NB raising `require_batches` instead does NOT work --
     the trainer still consumes ppo_mini_batch_size prompts per update, so
     k = C/mini - 1 would go to 11.

Not recommended: `norm_adv_by_std_in_grpo: true` equalises the gradient scale
but reintroduces the difficulty bias Dr. GRPO exists to remove. `dppo_tv` still
works and still costs ~0.09 accuracy; prefer 1-3 first.
