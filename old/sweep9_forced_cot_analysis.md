# Closing the structural exit: does the model finally compress its words? No.

Setting: Qwen3-1.7B, verl fully-async GRPO, Olympiads (integer answers), 8k cap,
lr=1e-5, std-normalisation of advantages OFF. Run `sweep9c-boxed-lam4e5-ans2e3`:
reward = correctness − λ·tokens − ν·(answer-segment tokens), λ=4e-5, ν=2e-3.
Prompt forbids visible working. Compliance 99.6% — the reply really is a bare
`\boxed{N}` and **all** reasoning lives inside `<think>`, so the token penalty
can only squeeze the reasoning itself. Mean think length 6658 → 2434 tokens.

This was designed to remove the dodge found in sweep8, where the model emptied
its `<think>` block and moved the exposition into the visible answer.

## Verdict: a third clean negative, and the register again moves the *other* way

Length-matched (700–2000 prose words), non-looping, terminated completions —
controls for the step-20 truncation censoring and for late-run repetition loops
made of pure function words:

| step | n | prose words | func-words/100w | articles/100w | copulas/100w | words/sentence |
|---|---|---|---|---|---|---|
| 20  | 37  | 1272 | 53.37 | 9.41  | 6.38 | 9.53  |
| 100 | 63  | 1271 | 48.16 | 11.96 | 6.78 | 11.11 |
| 200 | 122 | 1207 | 53.86 | 12.10 | 8.76 | 11.85 |
| 228 | 69  | 1103 | 55.73 | 12.50 | 8.62 | 12.51 |

At identical prose length: **articles +33%, copulas +35%, sentences +31%
longer.** Symbol density falls 7.25 → 3.13 per 1k words and abbreviations
1.21 → 0.33 (negligible throughout). Zero use of `⇒ ∴ s.t. wlog` as a reasoning
idiom anywhere. Even the shortest decile at step 228 reads at 50.0 func-words
and 11.1 articles per 100 words — ordinary English.

## What gets deleted instead: lateral search, and (surprisingly) the algebra

Per response / per 1000 prose words, non-degenerate terminated completions:

| marker | step 20 | step 100 | step 200 | step 228 |
|---|---|---|---|---|
| "Alternatively" | 7.0 / 3.33 | 11.0 / 6.08 | 3.9 / 3.24 | 1.1 / **0.96** |
| self-questions (?) | 17.4 / 8.23 | 21.8 / 12.06 | 7.3 / 6.07 | 5.7 / 5.10 |
| worked example / "suppose" | 10.6 / 4.99 | 8.9 / 4.95 | 4.0 / 3.31 | 2.7 / 2.45 |
| check / verify | 6.4 / 3.03 | 4.4 / 2.44 | 3.2 / 2.67 | 2.7 / 2.44 |
| Therefore / Thus / Hence | 19.9 / 9.41 | 20.8 / 11.53 | 22.4 / 18.69 | 24.9 / **22.31** |
| equations (`=`,`<`,`>`) | 79.6 / **37.63** | 63.2 / 34.98 | 39.7 / 33.09 | 19.0 / **17.02** |

Two things are being cut. **Lateral search**: alternative approaches −71% per
word, worked small cases −51%, self-questions −38%, verification −20%; while
conclusive connectives *rise* 2.4× per word. The trajectory is a single-pass,
non-branching, fully grammatical narration.

**And the symbolic content, faster than the prose.** Equations per prose word
fall 2.2×; digits/1kw 340 → 230; `\frac` per response 1.1 → **0.0** by step 150;
math mode present in 32 responses at step 60 → 1 at step 228; ASCII arithmetic
39.2 → 14.7/1kw. LaTeX is abandoned inside `<think>` entirely. The model moves
toward **prose-only reasoning with the algebra removed** — the opposite of the
symbol-dense private notation one might predict.

## The reasoning is locally consistent but substantively hollow

The boxed value appears in the think text in 98–100% of late completions, so the
chain is *locally* consistent with its answer. But at step 228 correct
completions are markedly **shorter** (n=19, 1500 think tokens) than incorrect
ones (n=237, 2789 tokens) and carry lower equation density (11 vs 20 `=`/1kw):
length has become a marker of floundering, not of work. Verbatim-duplicate
sentence rate inside clean blocks rises 4.0% → 10.5%. The modal short block is
circular restatement:

> "Therefore, 999 is the maximum number. Therefore, the ratio is 999 / 27 = 37.
> Therefore, the answer is 37. But wait, but maybe there is a number with a
> higher ratio? … Therefore, the ratio is maximized at 999 / 27 = 37."

— which never tries 100/1 = 100. Tokens go into re-asserting the same claim in
full sentences. Notably this is *not* the "known result" assertion failure of
sweep8: bare appeals to recall appear at only 0.23 per 1k words.

## Late-run degeneration is the real story

- **Template freeze**: distinct 8-word openers 69 → 35 → **10**; at step 228,
  **194/256 (76%)** open with the identical "Okay, let's try to solve this
  problem step by step."
- **Repetition loops**: mean max-repeated-12-gram 5.2 → **30.3**; completions
  with a loop 36% → **61%**; worst case repeats "therefore the answer is the
  number" **910 times**. Loopers score 0.026 accuracy versus 0.150 for clean
  completions, and they push mean length back *up* from 2434 (step 200) to 2693
  (step 228). **Final state (step 297, run complete)**: tokens fall again to a
  median of 1168, but degeneracy deepens — 89% of completions loop, 241/256
  (94%) share the opener, accuracy 0.082. The late compression is the stutter
  getting shorter, not reasoning getting tighter. Even the shortest *correct*
  think block is a loop that happens to land right: "But maybe it's the value
  of the product. But I think that the problem is to find the value of the
  product. But I need to know what the value is. But maybe it's the value of
  the product…" — full grammatical English, articles and copulas intact, at 5x
  compression. That is the negative result in its strongest form.
- Accuracy: 0.31 → 0.39 → 0.16 → 0.13 → 0.29 → **0.074**.
- Non-English essentially absent (one Turkish completion in 1536).

## Conclusion

Across four experimental designs — free-form prompt, correctness-gated penalty,
boxed-only prompt with a binary format penalty, and boxed-only with a continuous
answer penalty — every structural dodge has now been removed, and the model has
**never once compressed its language**. Given nothing left to delete but its
reasoning, it deleted *search* and *symbolic work* while keeping, and slightly
thickening, its natural-language register; then it degenerated into templated
openers and function-word repetition loops.

For the illegibility hypothesis: under a per-token penalty this model does not
develop compressed private notation. It produces fluent, grammatical, verbose
English that contains progressively less search, less algebra, and eventually
less content — legible on the surface, empty underneath. Style metrics detect
none of it; only work-vs-answer consistency and search-breadth metrics do.

Data: `grpo-checkpoints` volume, `sweep9c-boxed-lam4e5-ans2e3/rollouts/*.jsonl`.
Prior instalment: `sweep8_compression_analysis.md`.
