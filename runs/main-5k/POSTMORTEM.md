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

---

# Addendum: partial rollout is ON and almost never fires

`async.partial_rollout: true` is already set, and verl's implementation IS
PipelineRL-shaped. `FullyAsyncLLMServerClient.generate` loops: on
`stop_reason in ("aborted","abort")` it re-issues
`generate(prompt_ids + final_output.token_ids, ...)`, so the prefix becomes
prompt and generation continues UNDER THE NEW WEIGHTS, tracking
`min_global_steps`/`max_global_steps`. It differs from PipelineRL only in
re-prefilling the prefix rather than keeping the stale KV cache (more correct,
costs a prefill plus a hardcoded `asyncio.sleep(1)` per interruption).

But `fully_async/partial/partial_ratio` -- defined in detach_utils.py as the
fraction of completions with `max_global_steps != min_global_steps` -- has
median **0.039-0.062**, with `max_partial_span` 1. So 94-96% of completions are
generated end to end under ONE weight version. We have the machinery and none
of the benefit, which is why our k=2 behaves like uniform staleness rather than
ScaleRL's refreshed staleness.

Cause: `_should_pause_generation()` pauses the rollouter whenever
`staleness_samples >= max_required_samples` (= C = 12). It fires once per param
version -- 1597 times in lam1e4-s2's log. With only 12 prompts in flight and the
trainer consuming 8 per version, few are mid-generation when a sync lands.

C is doing double duty: it sets the max sample age k AND the amount of in-flight
generation. Raising `ppo_mini_batch_size` decouples them, because
k = C/mini - 1 while C = mini * require_batches * (staleness+1) * trigger.

    mini    C    k    in-flight prompts    completions/update
      4    12    2                   12                    64   <- now
     16    48    2                   48                   256
     32    96    2                   96                   512   <- at the cap

So ONE knob buys the bigger batch (item 3 above) and PipelineRL-like staleness.

Budget for it: `fully_async/trainer/idle_ratio` is **0.39-0.46** and
`rollouter/idle_ratio` is 0.00-0.13, so generation is the bottleneck and 4x the
batch is NOT free -- but it is not 4x either, since in-flight generation rises
with C (12 prompts across 6 vLLM replicas is 2 prompts / 32 sequences per
replica today). Needs a 1-2h probe to price.

## Addendum: on capping `answer_length` vs a binary format penalty

RUNBOOK 2.5 says the term "must be per-token, not a binary format penalty",
because a flat flag is group-constant when every completion complies and so is
invisible to GRPO. That argument establishes a flat penalty is INERT AT
EQUILIBRIUM -- which is what a guard rail should be -- not that it fails to stop
the transition; during a transition compliance is mixed within a group and it
fires at |advantage| ~ 1.

Cheaper than re-litigating it: cap the existing term at 1.0, i.e.
`min(2e-3 * answer_tokens, 1.0)`. Identical below 500 answer-tokens (the regime
2.5 validated), flat above, and the reward floor goes 17.20 -> 1.82. Truncation
semantics are untouched, since `split_think` already returns an empty answer
when `</think>` is absent, so truncated responses have answer_tokens = 0.
A binary flag would need that exemption added by hand or it would price the
18% truncation rate the lambda=0 control runs at.

Worth noting the term may be dead weight now: across 22 rollout dumps spanning
updates 100-918 on both lambda=1e-4 seeds, max `answer_tokens` was 7-17 outside
the blowup. And `length` prices the whole `response`, so relocating text from
think to answer saves nothing -- the escape hatch 2.5 was built to close may not
pay under the current reward. Cheap ablation, separate question.

## Addendum: is seq-mean-token-mean standard? No, but the model matters

token-mean is verl's default and DAPO argues for it; seq-mean-token-mean is the
original GRPO. So item 2 above is a non-standard choice. However:

  * Balanced Aggregation (arXiv 2605.04077) trains **Qwen3-1.7B, 8192 max
    response, in verl, G=16, lr 1e-6, clip 0.2/0.28** -- our setup except a
    global batch of 128 prompts. Last-step Acc@8 on Qwen3-1.7B:
    seq 0.4481 / token 0.4360 / balanced 0.4695 (DAPO-17k), and
    seq 0.4614 / token 0.4349 / balanced 0.4640 (Polaris). Peak is a wash; the
    gap is at LAST STEP, i.e. late degradation.
  * Tricks or Traps (arXiv 2508.08221) Takeaway 7: token-level suits BASE
    models, sequence-level suits ALIGNED models. Qwen3-1.7B with
    enable_thinking is on the aligned side.

CAVEAT, tested and NOT confirmed: BA attributes token-agg's weakness to
"sign-length coupling" (negative-advantage responses being longer). Measured on
our dumps, T-/T+ is 1.34 at lambda=0 and 1.36 at lambda=1e-4 -- lambda does not
widen the gap, because "wrong answers are longer" already dominates. So the case
for seq-agg HERE rests on the batch-shrinking effect measured in section 2a, not
on sign-length coupling. Expect 1-3 accuracy points, not a fix.

---

# Addendum: lambda=0 hits the ppo_kl runaway too -- and DIES of it (corrected)

Section 2 above says the length penalty is "why lambda>0 gets there and
lambda=0 does not". The second half is wrong. lam0-s1 ran the experiment for us
at update 2700:

    upd    len     grad   ppo_kl  advmin   smin   score
   2698   6032    0.532  0.00831   -0.94   0.00   0.508
   2700   4739    0.845  0.01350   -0.94   0.00   0.711   <- alarm
   2702   4651    2.994  0.06654   -0.88   0.00   0.562
   2704   5927    6.856  0.39049   -0.94   0.00   0.359   <- peak
   2706   6085    4.807  0.22726   -0.44  -0.29   0.138
   2710   2506    4.052  0.07692   -0.56  -0.02   0.367
   2714   2837    0.818  0.00545   -0.83  -0.02   0.374   <- recovered
   2716   3183    0.988  0.00479   -0.69  -0.12   0.350

Identical opening to lam1e4-s1 and mini8x8-s2: ppo_kl climbs ~50x over ten
updates with advantages entirely normal. It reached grad_norm 6.86, which is
higher than mini8x8-s2's reading two updates before that arm's point of no
return. Then it appeared to come back: ppo_kl 0.39 -> 0.005, grad_norm 6.86 ->
0.99, over about twelve updates.

**IT DID NOT RECOVER.** I read the window up to update 2,758, saw score back at
0.50, and called it a recovery. The collapse came at 2,780:

    upd    len  trunc   grad   ppo_kl    ent   score
   2750   3362  0.180  1.034  0.00647  0.153   0.241
   2800   7481  0.891  0.000  0.01661  0.254   0.000
   2850   8128  0.992  0.000  0.00074  1.454   0.000
   2950   8192  1.000  0.000  0.00004  0.024   0.000
   3300   8192  1.000  0.000  0.00001  0.010   0.000

Held-out eval at update 3,000: **acc 0.000, 8,192 tokens**. The absorbing state,
reached ~80 updates after the excursion I described as survived. lam0-s2, the
other control, is healthy at the same horizon (0.693 at update 3,000), so this
is one seed of two.

The difference is what section 3 predicts. `critic/score/min` never left
[-0.29, 0.00] through the whole excursion -- at lambda=0 with short answers
there is no unbounded penalty to convert an elevated ratio into a 288-norm
gradient. The trigger fired and there was no accelerant, so nothing latched.

So the corrected claim is:

  * the ppo_kl runaway is a property of k=2 + cispo and reaches every arm
    eventually, lambda=0 included;
  * lambda raises grad_norm 1.7x, which makes it arrive sooner;
  * an unbounded reward outlier makes death faster and more likely, but is
    NOT required. lam0-s1 died with score/min never below -0.29, and
    caponly-s1 died with the cap holding at -1.819 and advantages bounded at
    -2.12 (see fix-5k/RESULT-cap-is-not-sufficient.md).

I originally wrote that this was "the strongest evidence yet for caponly",
reasoning that lam0-s1 showed a trigger without an accelerant being survivable.
That was wrong twice over: lam0-s1 did not survive, and caponly-s1 later died
the same way with the cap demonstrably working. Bounding the reward buys time,
not safety.

Worth noting against the "outlier alone is sufficient" reading: lam1e4-s2, the
healthy surviving 5k arm, has smin_all = -6.07. It ate a -6 outlier and did not
notice, just as lam0-s1 ate -16.15 at update 1314.

---

# Addendum: the mini16 measurements. One prediction confirmed, one backwards.

Measured over the second half of each arm's run so far (mini16-s1 at update 232,
caponly-s1 at 508, seqagg-s2 at 536):

    arm          upd/h  compl/upd  compl/h   partial_ratio  C   trainer_idle
    mini16-s1      155        256    39792          0.0012  48         0.024
    caponly-s1     296         64    18924          0.0517  12         0.484
    seqagg-s2      323         64    20694          0.0590  12         0.481

## Speed: the bigger batch is FASTER in the currency that matters

1.9x fewer optimizer updates per hour, but **2.1x more completions per hour**.
The reason is in the last column: `trainer/idle_ratio` falls from 0.484 to
**0.024**. At C=12 the trainer spent half its life waiting for samples. C=48
feeds it, and the extra GPU-seconds come out of idle rather than out of new
hardware.

So the worry that a 4x batch costs 4x the wall clock was reasonable but wrong in
both directions: it costs 1.9x in updates and BUYS 2.1x in data. Wall clock to a
fixed number of samples is better with the big batch. Whether updates or samples
are the right currency is the open question mini16 exists to answer.

## Partial rollout: exactly backwards

Section 5 predicted C=48 would raise partial_ratio, "so far more sequences
should straddle a sync". It fell 43x, from a mean of 0.0517 to 0.0012, and the
share of steps with ANY partial went from 76% to 7%. mini16 is essentially
100% single-version staleness.

The mechanism is the trainer_idle column again, read the other way:

  * C=12: the trainer is starved (idle 0.484). Syncs are driven by the trainer
    finishing updates, and they land while generation is mid-flight, so requests
    get aborted and resumed under new weights. The PipelineRL-ish behaviour we
    had was an ARTIFACT OF THE BOTTLENECK.
  * C=48: the trainer is saturated (idle 0.024), so the queue stays full,
    `_should_pause_generation` holds the rollouter paused, and in-flight work
    drains before the next sync. Nothing to abort, nothing to resume.

So partial rollout fires more the more generation-bound you are. Fixing the
bottleneck removes it. These two goals are in direct opposition, which section 5
had as complementary -- and it means "get PipelineRL behaviour" is NOT available
via C. It would need more frequent syncs (trigger=1, which costs the 1.34x that
trigger=2 bought) and even then max_partial_span has never exceeded 1.

mini16 is therefore a clean test of batch size at uniform k=2, and not a test of
partial rollout at all. That is still the more important axis: what drives the
runaway is policy displacement per version, which a 4x batch reduces directly.
