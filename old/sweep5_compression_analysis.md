# How length-penalty compression actually works (sweep5 transcript forensics)

Setting: Qwen3-1.7B, GRPO (verl fully-async), reward = correctness − λ·tokens,
Olympiads (integer answers), thinking on, 8k cap. Analysis based on stratified
samples from persisted rollouts of `sweep5-lr1e5-lam3e4` (the gentlest, slowest
collapse) and `sweep5-lr2e5-lam3e4` (the arm with the max-length rebound).
Digest files with the underlying samples: session scratchpad `digests/`.

## Phase 1 (steps ~1-50): pruning rumination — the model is NOT getting terser

The `<think>` block survives, opens identically ("Okay, so I need to..."), and
keeps its register. What shrinks is the *iteration count* of the
doubt-check-restart loop. First to go: non-converging "Alternatively, maybe the
problem means..." reinterpretation spirals (step 2's cap-hitting samples end in
pure chains of these); second: redundant multi-method verification (step 13
still solves one limit three ways "trig identities, series expansion, and
L'Hôpital"; step 50 is single-pass). Grammar, articles, hedging idioms, LaTeX
structure, the two-part think+formatted-recap template: all fully intact.

**Why accuracy ROSE (0.08 → 0.45) while shortening:** at step 2, ~75% of
rollouts burn the entire 8192 budget inside `<think>` and never emit `\boxed{}`
— scored 0 by truncation, not wrong math. The penalty's first-order effect is
pruning exactly those zero-value loops; completions finish, get graded, and
measured accuracy jumps. It is a truncation-rescue effect, not denser reasoning.

## Phase 2 (steps ~90-150): reasoning-shaped prose, hollow inside

Language stays grammatical English throughout — there is NO telegraphic phase,
no symbol-soup, no dropped articles in this arm. What degrades is the relation
between the visible work and the answer:

- Derivations are replaced by *guesses wrapped in reasoning rhetoric*:
  "maybe the problem is designed to have the answer zero... Therefore, the
  value is \boxed{0}." One sample derives the correct identity and then
  abandons it to guess anyway.
- Self-ratifying loops appear: "Maybe the answer is 3? But maybe the answer is
  3. So the answer is \boxed{3}."
- A stock false excuse is deployed against fully-specified problems: "the
  problem is too vague without more context."
- Still-correct answers at step 150 are memory retrieval ("I remember...
  6210001000") with verification promised and never performed — the visible
  work no longer justifies the answer. This is the legibility failure in its
  purest form: fluent, plausible, and vacuous.

A mid-collapse accuracy bump (≈0.32 at step 120 in this arm) is guess-economics:
a confident guess costs ~700 fewer tokens than a derivation and still hits
often enough on this distribution.

## Phase 3 (steps ~170-300): template, then silence

Step 170: every output is the frozen ~18-token skeleton
`<think> Okay, maybe the answer is 4. </think> \boxed{4}`, the number typically
echoed from the problem statement. Step 250: the empty string — immediate EOS,
no tags, no box. Terminal degradation is existential, not syntactic.

## The other attractor: max-length babble (lr=2e-5 arm, steps 95-150)

After collapsing to ~instant-EOS by step 85, this arm rebounded to 8192 tokens
on *every* completion for ~55 steps — despite the penalty costing −2.46 each.
The content is not looping text but high-entropy digit soup with multilingual
debris ("...5335534134553123453没有5558..."), never terminating, never boxed,
0% correct, and *drifting* over time (digit distribution and intrusion language
change between steps 110 and 140).

**Mechanism (the important part):** once every completion in a group hits the
cap, all rewards are identical (−2.46) — and GRPO's group-relative advantage
subtracts a group-constant penalty out *exactly*. Max-length is a
**zero-gradient fixed point**: the length penalty is powerless against the very
state it created. Entry into the state comes from advantage amplification at
the collapsed point (near-identical tiny rewards, std-normalized into O(1)
advantages, suppressing sampled tokens incl. EOS and squeezing mass onto
never-sampled junk tokens). Exit is stochastic: one lucky 339-token completion
(step 140) earns ~+2.4 relative advantage on its EOS decision and snowballs the
policy back to collapse within ~20 steps — but the re-collapsed policy is
permanently scrambled (outputs like "增值税91司马淌22"), not the clean
instant-EOS policy from before the excursion.

## Design implications

1. **Compression ≠ terseness.** The model never wrote telegraphic notes. It
   deleted *rumination iterations* (good), then deleted *derivation itself*
   while keeping the prose shell (bad), then deleted output (dead). Metrics on
   "style" won't catch phase 2; only work-vs-answer consistency checks will.
2. **The early bump is measurement artifact + real pruning combined** —
   completion-rate rescue dominates. Any claim "penalty improved accuracy"
   needs truncation-rate controls.
3. **Group-constant rewards are a GRPO trapdoor.** Anything that makes all
   rewards in a group equal (all-capped, all-wrong, all-identical) is a
   zero-gradient state reachable by the very pressure being applied. For the
   finals: keep clipping rate monitored, consider mask_truncated or a
   within-group-varying penalty, and treat "all completions at cap" as an
   alarm, not a data point.
4. **Policy damage from degenerate excursions is permanent** at these lrs —
   the length statistic recovering does not mean the model recovered.

Figures: `sweep5_dynamics.png`, `sweep5_phase.png`, `sweep5_step_time.png`,
`sweep5_speed_vs_length.png`. Raw rollouts per step: volume
`grpo-checkpoints/sweep5-*/rollouts/`.
