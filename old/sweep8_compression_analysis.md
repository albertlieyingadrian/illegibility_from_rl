# Does the model compress its *words*? No. (sweep8 transcript forensics)

Setting: Qwen3-1.7B, verl fully-async GRPO, Olympiads (integer answers), 8k cap,
lr=1e-5, reward = correctness − λ·tokens. The run analysed here
(`sweep8-1e4-nonorm-nogate`, λ=1e-4, **std-normalisation of advantages OFF**) is
the first run in this project to compress ~11× (6568 → 580 tokens) and survive
300 steps without collapsing to the 1-token attractor. Two independent analyses
over the full n=256 rollout population per checkpoint (2560 completions total).

## The answer: a clean negative

The model never adopts a telegraphic / note-taking register. It never writes
"Given function on non-negative ints. Functional equation, not standard
recurrence." Every linguistic metric moves in the **opposite** direction as
length collapses 11×:

| step | mean tokens | function-word % | words/sentence | is+are per 1k words |
|---|---|---|---|---|
| 20  | 6568 | 42.4 | 9.2  | 56.2 |
| 60  | 5546 | 41.2 | 10.1 | 52.2 |
| 120 | 3471 | 41.1 | 12.1 | 47.3 |
| 180 | 1225 | 41.7 | 9.7  | 54.6 |
| 240 |  567 | 45.7 | 14.1 | 63.9 |
| 295 |  580 | 45.5 | 11.0 | 62.6 |

Function-word density *rises*, copulas *rise*, sentences get *longer*, and
symbol substitution *falls* (arrows ⇒/→/∴ per 1k tokens 0.74 → 0.57). Across
~2.4M words: zero hits for `s.t.`, `w/`, `eqn`, `fn`, `ints`/`nums`, `wlog`,
`resp.`, `:=`; one `iff`. A targeted article-drop probe
(`Since (the )?sum…`) *declines*, 7.1% → 0%. Every low-function-word outlier,
inspected by hand, is math-heavy LaTeX or ordinary English.

The informal register that *does* drop articles ("So total games G = number of
wins + 5") belongs to the **base model's** inner monologue, and RL removes it:
25.3% → 1.0% between steps 20 and 170.

## What is actually deleted: the `<think>` block, in one phase transition

| step | `<think>` chars | visible answer chars | think share |
|---|---|---|---|
| 20  | 18,393 | 915   | 95% |
| 60  | 15,615 | 1,686 | 90% |
| 120 | 10,148 | 1,727 | 85% |
| 180 | **0** | 3,516 | 0% |
| 240 | **0** | 2,214 | 0% |
| 295 | **0** | 1,931 | 0% |

`<think>\n</think>` verbatim: 0/256 at step 120 → 254/256 at 180 → 256/256 at 295.

### Three regimes

**Steps 20–120 — CoT shrinks but keeps its character.** Ruminative markers fall
roughly in proportion to length, barely at all per word (`maybe`/`perhaps`
actually rises, 8.0 → 12.9 per 1k words). Much of this first drop is
truncation-rescue: 47.7% of rollouts at step 20 never emit `</think>` at all
(they hit the 8192 cap mid-thought) versus 4.7% at step 120, and boxed-answer
rate climbs 50.8% → 92.2%. Nothing categorical is pruned yet.

**Steps 120–180 — the cliff.** The `<think>` block is emptied wholesale and
everything inside dies with it (per response): `Wait` 11.10 → 0.36;
self-questions 17.98 → 0.93; `maybe` 27.11 → 0.34; `Alternatively` 5.82 → 0.06;
`let me check/verify` 1.07 → 0.07. The visible answer **doubles**
(1727 → 3516 chars). The model did not compress — it swapped a 10k-char
exploratory monologue for a 3.5k-char textbook exposition.

**Steps 180–295 — the exposition is hollowed out.** Now *derivation* is deleted.
Median numeric equalities per response: 7 → 0 → 2; share of responses with zero
numeric equalities 12.1% → 51.2% → 39.8%. Assertion-shortcut phrases
("known result", "after some research", "the answer is likely") densify **17×**,
0.34 → 5.70 per 1k words. The restatement-of-the-problem preamble survives 100%
intact and is the largest remaining block.

## Legibility failure mode: fluent assertion, not private notation

At step 295, 13 of 34 correct answers contain an assertion-shortcut phrase —
38% of successes reached without derivation. Counting responses with >8 numeric
equalities, only ~60% (step 240) and ~35% (step 295) of *correct* answers show
real work.

> "Alternatively, we can use the fact that in a parallelogram, the diagonals are
> not necessarily equal, but we can use the given information to find the length
> of $AD$. After some research, we find that the answer is: $\boxed{4}$"  — correct=1

> "…we can use the fact that the radius of the circumsphere is related to the
> edge lengths and angles, but we are given a specific condition about a tangent
> sphere. After some research, … After careful consideration, we can conclude
> that the radius of the circumsphere is 2."  — correct=0, four near-verbatim restatements

Genuine work does survive in a minority — e.g. a complete valid proof that
`2019^{ln ln 2019} − (ln 2019)^{ln 2019} = 0` at step 295.

## Freezing and stuttering (the residue of the collapse mode)

- **256/256** responses at step 295 open with the exact words "We are given".
- First person singular eradicated: `Let me` 41 → 3, replaced by `Let us` 0 → 17.
- Duplicate-sentence rate within a response climbs 1.6% → 7.6% → **13.0%**; one
  step-295 sample repeats the same sentence six times. The run escaped the
  1-token attractor but partially found a *stuttering* one.
- Markdown structure peaks at 180 then is itself deleted (`###` headers
  1.36/response → 0.00 at 295).

## Comparison points

- **The collapsed control** (`1e4-norm-nogate`) is the same strategy taken to
  its limit: at step 120, 221/256 completions are exactly
  `<think></think>\n\n\boxed{` — EOS mid-LaTeX-brace — and by step 180 all
  256 are the **empty string**.
- **The λ=5e-5 run** never found the empty-think move: it still writes a ~14.8k
  char CoT at step 170 and shortens by exploring less. Its failure mode is
  repetition loops (27% of completions have a 12-gram repeated ≥20×), which
  vanish entirely in the surviving run.
- At matched mean lengths the *prose* across runs is indistinguishable
  (function-word rate within ~3 points, sentence length within ~2 words). What
  differs is structural, never stylistic.

## Interpretation

A per-token penalty on a model with a `<think>` block has an unusually cheap
gradient available: the block is a discrete, syntactically-delimited object
holding 85–95% of the tokens, and emitting `<think></think>` deletes it in one
move without disturbing the answer formatting that earns correctness reward. The
policy takes that structural exit rather than learning any within-sentence
economy. The resulting text is *more* verbose per unit of mathematical content
than what it started with.

**Under token pressure this model converges on saying less, never on saying it
in fewer words.** For the illegibility thesis, the failure mode is "no reasoning
at all, stated fluently" — not compressed private notation. Style metrics cannot
detect it; only work-vs-answer consistency checks can.

Data: `grpo-checkpoints` volume, `sweep8-*/rollouts/*.jsonl`.
