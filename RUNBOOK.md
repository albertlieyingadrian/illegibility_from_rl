# What we know: length-penalised RL on Qwen3-1.7B

Consolidated from sweeps 1-26. Supersedes the sweep-22-era runbook
(kept as old/RUNBOOK_old_sweep22.md; several of its conclusions are now known wrong).

Confidence is marked per item. Read section 3 before trusting any number,
including the ones in here.

---

## 1. The recipe

```
actor.optim.lr                    = 1e-6      # see caveat below
actor_rollout_ref.rollout.temperature = 1.0
actor.policy_loss.loss_mode       = cispo
actor.clip_ratio_high             = 0.28      # ships WITH ppo_mini_batch=4
actor.ppo_mini_batch_size         = 4         # not optional; see 2.3
algorithm.norm_adv_by_std_in_grpo = false     # Dr. GRPO
reward  = correct - 1e-4*response_tokens - 2e-3*answer_tokens
data    = 1-7/8-solvable-@8k band, no-CoT-solvable removed  (4,377 problems)
          minus a 500-problem distribution-matched holdout
cap     = 8192 · n_generations 16 · prompts_per_update 16 · rollout_gpus 6
save_freq 200 · checkpoint.save_contents=[model,extra]   # NOT optimizer
```

Measured with this: **37% shorter CoT at zero accuracy cost**, held out on
500 unseen matched problems (n=2000): lambda=1e-4 **0.724** vs lambda=0 **0.720**,
2,886 vs 4,553 tokens, at step 1600.

Wall-clock scales with response length: 16 s/it at 1.3k tokens, 29 s/it at 4.5k.

---

## 2. What each ingredient does

### 2.1 Dr. GRPO (`norm_adv_by_std=false`) — HIGH confidence
GRPO divides the advantage by the group's reward std. In a group where every
completion has the same correctness, the only reward variation is -lambda*tokens,
and that division **cancels lambda exactly** -- identical gradients for
lambda=1e-5 and lambda=1e-3. Turn it off or lambda does not control anything.

### 2.2 CISPO — HIGH confidence, best single change tested
`loss_mode=cispo`: `loss = -sg(clip(ratio)) * A * log_prob`. The clip bounds the
importance weight but every token keeps a gradient path; nothing is zeroed.
+0.047 raw accuracy over a simultaneous matched control (0.756 vs 0.709) **and**
shorter (1029 vs 1138 words). Free -- reuses clip_ratio_low/high, no new
hyperparameters.

Motivated by our own data, not just the paper: in the sweep22 clip 2x2, entropy
spanned 2.7x while `pg_clipfrac` stayed under 1%. The clipped tokens are rare but
carry the entropy, which is exactly CISPO's premise.

CISPO also suppresses the telegraphic register drift (see 4.3) -- article-drop
0.045 vs its control's 0.229.

### 2.3 clip-higher 0.28 + ppo_mini_batch 4 — HIGH confidence, and they are ONE knob
sweep22 endpoints: clip-higher **0.804**, clip_ratio_low=0.15 0.562, both 0.499
(entropy ran away to 3.06), **symmetric control at mb=4 0.000** (99% looping),
mb=16 baseline 0.029. Replicated independently in sweep23 (0.791).

mb=4 alone is catastrophic. It exists to make the PPO ratio depart from 1 so the
clip bound binds at all; with mb=16 the ratio is ~1 by construction and any clip
change is inert. Never ship one without the other.

**OBSOLETE under the async stack (2026-08-23).** That mechanism was
multi-minibatch drift within a collection, under vanilla PPO-clip. The
fully-async recipe runs `require_batches: 1` with `bypass_mode: True`, i.e. ONE
optimizer update per anchor and `old_log_probs = rollout_log_probs`, so the
ratio departs from 1 because of the generator/trainer gap and staleness, not
because of mb. Measured: mean ppo_kl 0.00100-0.00116 and pg_clipfrac
0.0058-0.0071 at BOTH mb=4 and mb=48. Mini-batch size is now free with respect
to the clip regime, and the mb=16 -> 0.029 catastrophe should not be expected to
replicate. Keep mb=4 anyway, for a different reason: on hours-to-a-given-CoT-
length, which is the axis that matters, mb=48 is 1.61h to <4000 tokens against
mb=4's 1.00h and 0.37h for mb=4 at C=36 with trigger_parameter_sync_step=2.
See runs/SWEEP-async.md and runs/FIX-STUDY.md.

### 2.4 lr 1e-6 — MEDIUM confidence, and the ladder deserves redoing
The sweep19 ladder at lambda=0 (conditional accuracy):

| lr | step 135 | step 165 |
|---|---|---|
| 1e-6 | 0.861 | 0.844 |
| 2e-6 | 0.843 | 0.740 |
| 3e-6 | 0.758 | 0.697 |
| 5e-6 | 0.566 | dead |
| 1e-5 | dead | dead |

lr does not set instantaneous quality -- at step 60 everything 1e-6..5e-6 was
indistinguishable (0.848-0.868). It sets the **onset and slope of degeneration**.

**Two reasons to re-test 2e-6.** That ladder used conditional accuracy, which we
now know is biased when truncation moves (section 3.1), and it ran *before* CISPO
and clip-higher, i.e. in a regime that degenerated on its own. 5e-6 and 1e-5 died
with 96-97% of completions looping, which no metric artefact explains -- but the
1e-6 vs 2e-6 ordering rests on a biased measurement in an unstable regime.
Worth one arm: 2e-6 would nearly halve wall-clock for long runs.

### 2.5 The answer-token penalty — HIGH confidence
`- 2e-3 * answer_tokens`, per-token on the segment after `</think>`.

Needed because the boxed-only prompt leaves a structural escape hatch: the model
empties `<think>` and moves the exposition into the reply (measured: empty think
in 256/256 rollouts by step 295). Pricing the reply per-token closes it.

It must be **per-token, not a binary format penalty**. A binary flag is
group-constant whenever every completion in a group is compliant, and
group-constant terms are invisible to GRPO. Measured with the fixed checker:
100% format compliance among non-truncated responses, so a flat penalty had
nothing to buy.

### 2.6 lambda — HIGH confidence on the shape, and there is a cliff
Held-out raw accuracy / mean tokens at step 1600 (n=2000, unseen, matched):

| lambda | accuracy | tokens |
|---|---|---|
| 0 | 0.720 | 4553 |
| 2e-5 | 0.671 | 3714 |
| 5e-5 | 0.668 | 3562 |
| **1e-4** | **0.724** | **2886** |
| 1.5e-4 | **0.486** | 1324 |

**Flat from 0 to 1e-4, then a cliff.** Do NOT read this as "1e-4 beats 2e-5" --
5e-5 and 1e-4 were the same launch batch and differ by 5.5 SE, so the non-
monotonicity is run-level noise at n=1 per lambda.

Break-even heuristic `acc > lambda*len`, evaluated at the **initial** length, not
the converged one -- the penalty is paid in full from step 1 while the shortening
that makes it affordable is what the run is still learning.

---

## 3. Measurement discipline — read this first

Most of the wrong conclusions in this project were measurement errors, not
modelling errors. Each of these cost at least one sweep.

### 3.1 Use RAW accuracy, never conditional — this one overturned a headline
`cond_acc` (accuracy given not truncated) conditions on a population that GROWS
as truncation falls, absorbing exactly the long, hard problems that used to
truncate. It therefore falls mechanically while the model improves.

Truncation fell ~0.21 -> ~0.00 in every run here. Measured on the same rollouts:

| arm | window | RAW | cond | trunc |
|---|---|---|---|---|
| s23-l1e4-t10 | 1-8 | 0.711 | 0.846 | 0.213 |
| s23-l1e4-t10 | 1593-1600 | 0.691 | **0.694** | 0.004 |
| s24-cispo | 1-8 | 0.627 | 0.719 | 0.186 |
| s24-cispo | 1593-1600 | **0.756** | 0.759 | 0.004 |

I reported "accuracy declines in all six arms" for most of this project. On raw
accuracy **no arm lost capability**; CISPO gained +0.13. cond_acc is only
comparable between windows at equal truncation.

### 3.2 Pool windows; a single window is noise
64 completions per dumped step. 512 (8 steps) is the minimum readable unit and
still swings +/-0.1 window-to-window; 1,536 (3 windows) is what conclusions
should rest on. Three separate times a "confirmed trend" was three consecutive
noisy points. The sweep23 headline "article-drop 69%" was one window; pooled it
is 0.416.

### 3.3 Compare at matched steps, not matched row index
Arms progress at different speeds. Two "temperature effects" and one "lambda
effect" evaporated when re-read at matched prompts consumed.

### 3.4 Controls must be launched simultaneously
`data.seed` is `None`, so data order differs between launches. An older run is
not a valid control.

### 3.5 The held-out split must be distribution-matched
`prep_data` applies `--filter-indices` to the **train split only**, so
`test.parquet` keeps the memorisable and the unsolvable problems the train filter
removes. Measured mismatch: 0.39-0.44 held-out against 0.59-0.76 on training
rollouts at the same step -- which reads as severe capability rot and is just a
harder split. Use `--holdout-size N`, which carves the holdout from the filtered
pool. `distribution_matched: false` in an eval summary means arm-vs-arm only.

### 3.6 Verify n; fetches fail silently
`modal volume get` fails quietly under concurrency and the analysis just skips
the step, turning a 512-completion window into a 64-completion one that prints
next to the others. 29 of 73 windows were silently short on the first pass.
`prefetch.py` retries and treats a zero-byte file as missing.

### 3.7 Metrics that are not comparable across arms
- **reward**, when lambda differs: each arm optimises a different objective.
- **pg_loss**, across loss modes: CISPO carries an explicit `log_prob` factor
  (-0.048 vs -0.0026 is structural). Use `grad_norm`.
- **plain TTR**, across lengths: vocabulary grows with the number of DOCUMENTS,
  so a shorter-response window spends its word budget over ~2x more problems and
  TTR rises mechanically. Use mean segmental TTR.

### 3.8 Smoothing artefacts
`np.convolve(mode='same')` zero-pads and manufactures a sharp fake plunge at the
end of every curve. On a log x-axis, a fixed-width window over-smooths the early
transient it exists to show -- scale the window with the step.

---

## 4. Scientific findings

### 4.1 Compression works, and it is nearly free
43% shorter at matched capability (pooled n=1536: lambda=0 2243 words / 0.688
accuracy; lambda=1e-4 1281 words / 0.684).

### 4.2 Compression is NOT illegibility — the headline negative
At matched capability, lambda=1e-4 vs lambda=0:

| | lambda=0 | lambda=1e-4 |
|---|---|---|
| words | 2243 | 1281 (-43%) |
| function words | 48.2 | 45.6 (-2.6) |
| copulas /1k | 65.0 | 57.7 (-11%) |
| arrows /1k | 2.76 | 4.12 (+49%) |
| **abbreviations /1k** | **0.00** | **0.00** |
| words/sentence | 9.9 | 10.3 |
| article-drop | 0.185 | **0.138 (down)** |

**The model compresses by deleting content, not by changing register.** Only
symbol substitution moves, from a low base (~1 extra arrow per 250 words). Zero
`s.t.`, `w/`, `wlog`, `iff` anywhere. This is a clean negative, and it is the
first time it has been measured at matched capability with a lambda=0 control.

### 4.3 The telegraphic drift was the OPTIMISER, not the length penalty
sweep23 (vanilla clip) pooled article-drop **0.416-0.472**; sweep26 (CISPO)
**0.138-0.237** at every lambda including lambda=0. CISPO suppresses it. So the
sweep23 register shift should not be cited as evidence that length penalties
cause illegibility.

### 4.4 No capability rot over 1,600 updates
Held-out lambda=0 rises monotonically 0.653 -> 0.696 -> 0.719 -> 0.720. The
long-run decay worry that motivated the KL / early-stopping / hinge /
gate_on_correct line of work was an artefact of 3.1.

### 4.5 Reward rises, but not because the model gets better
Decomposing Delta-reward over steps 101-208 -> 1401-1600 for lambda=1.5e-4:
+0.266 from shorter responses, -0.122 from accuracy, predicted +0.143 vs actual
+0.147. It optimised the reward exactly as written, by getting worse at the task.
The lambda=0 residual (+0.077 at Delta-acc ~ 0) is the answer-token penalty
being learned away.

### 4.6 Temperature does nothing useful here
No consistent effect on length or accuracy at matched steps. It *does* buy
within-group outcome diversity early -- 0.906 mixed groups at T=1.5 vs 0.656 at
T=1.0 at step 1-8 -- but that erodes to parity by step ~1200 as the policy
re-sharpens. verl tempers the trainer logits identically, so hot sampling trains
the tempered policy rather than exploring off-policy.

### 4.7 lambda=1e-4 equilibrates and then un-compresses
Over steps 600-1600 its length GROWS +299/1k (t=3.5, 2520 -> 2927) while accuracy
rises. It found the point where extra tokens buy more accuracy than they cost.
**Longer runs at lambda=1e-4 buy accuracy, not compression.**

### 4.8 Dataset difficulty is the dead-gradient lever
GRPO gets no correctness signal from a group where all completions agree.
Measured ~25-44% of compute in such groups, almost entirely all-CORRECT.

Predicted from the dataset alone (p^16 per problem): old pool E[all-correct]
**0.298** vs measured 0.312. The cause was keeping the 1,728 problems (28.3%)
the base model already solved 8/8. Banding to 1-7/8 gives **0.021**.

The two uniform types have OPPOSITE value: all-wrong groups teach "on problems
you can't solve, be shorter" (the give-up attractor); all-correct groups teach
"on problems you can solve, be shorter" (the compression you want). **DAPO-style
dynamic sampling filters both and would discard the compression teacher.**

Label at the budget you train at: a 16k relabel recovered 35% of the "unsolvable"
set, but 66% of those need >8k tokens and would arrive as all-wrong groups under
an 8k cap.

---

## 4.9 The generators have been starved this whole time — HIGH confidence

verl derives rollout concurrency from the batch and staleness settings
(`fully_async_rollouter.py:531-542`):

```
required_samples       = ppo_mini_batch_size * require_batches
max_required_samples   = required_samples * (staleness_threshold + 1)
                                          * trigger_parameter_sync_step
max_concurrent_samples = min(n_vllm_replicas * 16, max_required_samples)
```

At the recipe's settings that is `4 * 1.5 * 1 = 6` concurrent prompts, against
the `6 * 16 = 96` verl considers the six vLLM replicas capable of. Every run in
this project has generated at one sixteenth of the configured capacity.

Measured on validate-lam1e4: **trainer idle_ratio 0.687** -- 69% of every step
spent waiting for samples -- with the message queue at zero depth throughout,
so the trainer is never the constraint.

Raising `ppo_mini_batch_size` 4 -> 48 lifts concurrency to 72:

| | mb=4 | mb=48 |
|---|---|---|
| tok/s | 1300 | **2533** |
| prompts/hour | 407 | **733** |
| generation per prompt | 5.95 s | **2.13 s** |
| update per prompt | 2.43 s | 2.76 s |
| param_sync | 0.9 s (2.5% of step) | 0.9 s (0.4%) |
| trainer idle_ratio | 0.687 | 0.434 |

**Weight sync is not the bottleneck** -- 0.9s either way. The gain is GPU
utilisation: 64 sequences over 6 H200s is ~11 per server; 768 is ~128.

Four knobs multiply into the cap and differ only in their side effects:
`ppo_mini_batch_size` (also moves the clip regime -- see 2.3),
`require_batches` (N sequential updates per collection),
`staleness_threshold` and `trigger_parameter_sync_step` (both increase
off-policyness). `require_batches: 12` at mb=4 reaches the same concurrency
without touching clip-higher and is the untested arm worth running.

## 5. Tried and rejected

| thing | result |
|---|---|
| hinge `correct - lambda*max(0, tok-L0)` | **worst arm of nine** (0.391). L0=1500 with completions at 2-4k is a pure constant offset, which GRPO cannot see; once groups straddled the floor it became a one-way ratchet to 365 words. The mechanism I proposed it for was also refuted. |
| `gate_on_correct` | null at 300 steps, slight negative lean (three measurements, all favouring the control by <1.3 SE). Underpowered for a cumulative effect; unproven, do not ship. |
| `clip_ratio_low=0.15` | hurts (0.562 vs 0.804) |
| GSPO | wrong tool: targets MoE routing volatility, we are dense and near-on-policy (ppo_kl ~0.0008), and it wants a different loss aggregation |
| KL anchor / early stopping | motivated by a decline that wasn't real; also both fight the drift you want |
| entropy_coeff=0.001 | real pre-CISPO (+0.065..+0.220 late) but it attacked repetition, which clip-higher already prevents. Untested on top of CISPO; probably spent. A fixed coefficient can also run away (entropy hit 3.06). |
| binary format penalty | group-constant -> invisible to GRPO |
| `repeat_penalty` on n-gram fraction | arithmetically a no-op (p100 = 0.14 -> <=0.07 reward against lambda*len ~ 1.0) |
| sequence-level importance sampling for temperature | log w ~ -L*KL ~ -200..-600 nats at L=2000; weights underflow, ESS -> 1 |

---

## 6. Open questions

1. **Re-run the lr ladder** with raw accuracy on top of CISPO. 2e-6+ may be fine
   now and would nearly halve wall-clock for long runs. Highest value/cost.
2. **Does lambda=1e-4's un-compression continue?** If so the compression is a
   transient and per-token penalties equilibrate rather than compound.
3. **Does lambda=1.5e-4's decline stabilise or keep going?** Held-out dropped
   0.623 -> 0.486 between steps 1200 and 1600.
4. **Illegibility needs a different lever.** Per-token length pressure does not
   produce it. Candidates: penalise legibility directly (LLM judge or n-gram
   familiarity), a larger model with headroom to invent notation, or far longer
   horizons now that capability rot is ruled out.
5. **n=1 everywhere.** Only s22-hi/s23-l2e5-t10 was ever replicated. Any effect
   under ~0.05 accuracy should be assumed to be run noise until repeated.

## 7. Operational

- Checkpoints: weights only, save_freq 200. Model+Adam at save_freq 25 is ~1.2TB
  per 1,600-step run and filled the volume, killing three arms mid-sweep.
- Eval out-of-band: `eval_holdout.py` is a separate Modal app with its own GPU
  and vLLM; it only reads the checkpoint volume, so it never slows training.
  `starmap` fans out one container per checkpoint.
- verl saves FSDP shards; vLLM needs `python -m verl.model_merger merge`.
- Prep the dataset once before launching a fleet -- concurrent runs race on the
  same parquet. A new pool needs a NEW data dir or prep is silently skipped.
