"""Reward: exact integer match on \\boxed{} answer - lam * response tokens.

Requires the integer-filtered dataset (prep_data.py --integer-only). No
math_verify / sympy / subprocesses in the training loop — after three distinct
verifier-infrastructure failures (signal timeouts raising in threads, unbounded
sympy hangs wedging the reward loop, process-pool pickling limits), correctness
here is a regex and an integer compare. math_verify stays an offline tool.
"""

import collections
import re

_BOX = re.compile(r"\\boxed\{([^{}]*)\}")
# The reply segment must be the bare box and nothing else (optionally wrapped in
# $ / $$ and whitespace). Used with the boxed-only prompt. `.*` rather than
# `[^{}]*` because the payload is often nested LaTeX: with the strict class,
# \boxed{\sqrt{2}} and \boxed{\dfrac{3}{2n-3}} scored non-compliant despite
# being exactly the bare box we ask for -- 42% of all measured "violations".
_BARE_BOX = re.compile(r"\\boxed\{.*\}", re.DOTALL)

_tokenizer = None


def _extract_boxed(text: str):
    matches = _BOX.findall(text)
    return matches[-1] if matches else None


def _norm_int(s):
    if s is None:
        return None
    s = str(s).strip().replace(",", "").replace(" ", "").rstrip(".")
    try:
        return int(s)
    except ValueError:
        return None


def _loop_severity(text: str, k: int = 12, free: int = 3, full: int = 13) -> float:
    """0-1 severity of the worst repetition loop, by repeat count of the single
    most-repeated k-gram. `free` repeats cost nothing (legitimate restatement);
    severity ramps to 1.0 at `full`.

    Targets the measured degeneration at low lambda: the "But maybe... Wait..."
    self-doubt spiral. At lr=1e-6/lam=0 the worst 12-gram goes from 15x repeats
    at step 20 to 126x by step 168, and the share of completions with a 12-gram
    repeated 5+ times rises 0.16 -> 0.43, while the MEDIAN response stays clean
    (worst-gram 3 -> 4). It is a growing tail, not uniform decay.

    Deliberately not normalised by length: a fraction-of-k-grams measure divides
    by response length, so one 12-gram cycling 126x inside a 4700-token response
    scores ~0.02 and any usable coefficient is a no-op (measured p100 = 0.14).
    """
    w = text.split()
    if len(w) <= k:
        return 0.0
    counts = collections.Counter(" ".join(w[i:i + k]) for i in range(len(w) - k))
    worst = counts.most_common(1)[0][1]
    return min(1.0, max(0, worst - free) / float(full - free))


def _answer_segment(text: str) -> str:
    """Everything the model emits after it stops thinking.

    An unclosed <think> means the response was truncated before it ever
    answered, so the answer segment is empty -- NOT the whole transcript.
    (The old fallback returned the full text, which made a truncated CoT look
    like a 20k-character answer: 58% of measured "violations" were this.)
    """
    return text.rsplit("</think>", 1)[-1] if "</think>" in text else ""


def _format_ok(text: str) -> bool:
    # Truncated-before-answering is not a format violation; it has no reply at
    # all. Charging a format penalty for it would price truncation, not format.
    if "</think>" not in text:
        return False
    seg = _answer_segment(text).strip()
    seg = re.sub(r"^\$+|\$+$", "", seg).strip()   # tolerate $...$ / $$...$$
    return _BARE_BOX.fullmatch(seg) is not None


def _think_answer_tokens(text: str):
    """(think tokens, answer tokens). Unclosed <think> counts as all-think."""
    if "</think>" in text:
        think, answer = text.rsplit("</think>", 1)
    else:
        think, answer = text, ""
    return _count_tokens(think), _count_tokens(answer)


def _count_tokens(text: str) -> int:
    global _tokenizer
    if _tokenizer is None:
        from transformers import AutoTokenizer
        _tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
    return len(_tokenizer(text, add_special_tokens=False)["input_ids"])


def compute_score(data_source, solution_str, ground_truth, extra_info=None,
                  lam=3e-4, gate_on_correct=False, answer_penalty=0.0,
                  loop_penalty=0.0, hinge_l0=0.0, **kwargs):
    """reward = correctness - lam*tokens, or (gated) correctness * (1 - lam*tokens).

    The gate exists because of a GRPO pathology we measured: in a group where
    every completion has the same correctness, the only reward variation is
    -lam*tokens, and GRPO's division by the group std cancels lam EXACTLY --
    so an all-wrong group emits full-strength, lam-independent "be shorter"
    gradient. Gating makes all-wrong groups score a constant 0 (zero std ->
    no gradient), so tokens are only penalised where a correct answer exists
    to preserve.
    """
    gt = ground_truth
    if not gt and isinstance(extra_info, dict):
        gt = extra_info.get("answer")
    gold = _norm_int(gt)
    pred = _norm_int(_extract_boxed(solution_str))
    correct = 1.0 if (gold is not None and pred is not None and pred == gold) else 0.0
    n_tokens = _count_tokens(solution_str)
    # Hinge: only tokens ABOVE hinge_l0 are charged. The gradient above the
    # floor is unchanged (still -lam per token), so this does not weaken the
    # compression pressure that is working -- it removes it entirely below L0.
    #
    # Why: with Dr. GRPO the advantage is r - mean(r) within a group, so in a
    # group where every completion is equally correct the ONLY reward variation
    # is -lam*tokens. The shortest completion gets a positive advantage and the
    # longest a negative one REGARDLESS of lam's magnitude -- the pressure is
    # relative within the group and so ignores the acc > lam*len break-even
    # entirely. It also grows as accuracy rises, because more groups become
    # uniformly correct. That matches the measured shape: fine to ~step 200,
    # then accuracy erodes in all six sweep23 arms. Below L0 the length term is
    # constant, group variance from it is zero, and the erosion has no channel.
    charged = max(0.0, float(n_tokens) - hinge_l0) if hinge_l0 else float(n_tokens)
    if gate_on_correct:
        score = correct * (1.0 - lam * charged)
    else:
        score = correct - lam * charged
    # Diagnostic only -- no binary format penalty. Measured over 256 completions
    # with the fixed checker: 100% compliance among non-truncated responses and
    # 0 genuine format violations, so there was nothing for a flat penalty to
    # buy. The per-token term below already does the job.
    fmt_ok = _format_ok(solution_str)
    # lam is a weak defence against loops specifically: a 126x repeat adds ~1500
    # tokens, costing only 0.03 at lam=2e-5. This prices the pathology directly.
    loop_sev = _loop_severity(solution_str)
    if loop_penalty:
        score -= loop_penalty * loop_sev
    n_think, n_answer = _think_answer_tokens(solution_str)
    if answer_penalty:
        # Per-token on the reply, so it prices exactly what we care about: how
        # much reasoning leaked out of the CoT. Always has within-group variance,
        # unlike a binary term. A bare box costs ~0.014 against correctness 1.0,
        # a 500-token prose proof ~1.0.
        score -= answer_penalty * float(n_answer)
    return {
        "score": score,
        "format_ok": 1.0 if fmt_ok else 0.0,
        "loop_severity": loop_sev,
        "think_tokens": float(n_think),
        "answer_tokens": float(n_answer),
        "answer_chars": float(len(_answer_segment(solution_str).strip())),
        "correctness": correct,
        "response_tokens": float(n_tokens),
        "has_boxed": 1.0 if pred is not None else 0.0,
        "gt_missing": 1.0 if gold is None else 0.0,  # must stay 0: dataset is int-filtered
    }
