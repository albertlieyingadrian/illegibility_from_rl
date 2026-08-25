"""Reward: a correctness scorer minus a list of penalty terms.

Shipped into the training image as a standalone file (no package imports), and
loaded by verl via `reward.custom_reward_function`. The configured shape lives
in a JSON spec written next to it:

    {"scorer": "boxed_int", "tokenizer": "Qwen/Qwen3-1.7B",
     "terms": [{"name": "length", "type": "token_length",
                "field": "response", "coeff": 1e-4}]}

Every term is logged separately -- `term/<name>` (signed contribution) and
`term/<name>/raw` (the quantity before the coefficient) -- so a reward change
is attributable after the fact rather than visible only as a shift in total
reward.

Correctness is a regex and an integer compare. No math_verify or sympy in the
training loop: three separate verifier-infrastructure failures (signal timeouts
raising inside threads, unbounded sympy hangs wedging the reward loop,
process-pool pickling limits) say to keep that strictly offline.

Async terms: verl's reward loop checks `inspect.iscoroutinefunction` and awaits
the entrypoint directly, scoring trajectories concurrently with generation. So
a term that calls out to a judge model registers with `@term("...",
is_async=True)` and the run uses `compute_score_async`. `verl_args` picks the
entrypoint automatically.
"""

from __future__ import annotations

import asyncio
import collections
import json
import os
import re
from typing import Any, Callable

# --------------------------------------------------------------------------
# text helpers
# --------------------------------------------------------------------------

_BOX_OPEN = re.compile(r"\\boxed\s*\{")
# The reply segment must be the bare box and nothing else (optionally in $/$$).
# `.*` rather than `[^{}]*` because the payload is often nested LaTeX: with the
# strict class, \boxed{\sqrt{2}} scored non-compliant despite being exactly the
# bare box we ask for -- 42% of all measured "violations" were this.
_BARE_BOX = re.compile(r"\\boxed\{.*\}", re.DOTALL)


def extract_boxed(text: str) -> str | None:
    """Contents of the LAST \\boxed{...}, matching braces so nested LaTeX
    survives.

    A `[^{}]*` character class -- what the old implementation used -- fails to
    match \\boxed{\\dfrac{3}{2}} at all, reporting "no box" for a response that
    plainly has one. Harmless for integer answers (nested content never parses
    as an int either way, so correctness is unchanged, and the differential
    test against production values confirms it), but it made `has_boxed`
    misleading and left `boxed_exact` unable to read any non-trivial answer.
    """
    last = None
    for m in _BOX_OPEN.finditer(text):
        depth, i = 1, m.end()
        while i < len(text) and depth:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        if depth == 0:                      # ignore an unclosed trailing box
            last = text[m.end():i - 1]
    return last


def norm_int(s: Any) -> int | None:
    if s is None:
        return None
    s = str(s).strip().replace(",", "").replace(" ", "").rstrip(".")
    try:
        return int(s)
    except ValueError:
        return None


def split_think(text: str) -> tuple[str, str]:
    """(think, answer). An unclosed <think> means the response was truncated
    before it ever answered, so the answer segment is EMPTY -- not the whole
    transcript. The old fallback returned the full text, which made a truncated
    CoT look like a 20k-character answer; 58% of measured format "violations"
    were that bug."""
    if "</think>" in text:
        think, answer = text.rsplit("</think>", 1)
        return think, answer
    return text, ""


def loop_severity(text: str, k: int = 12, free: int = 3, full: int = 13) -> float:
    """0-1 severity of the worst repetition loop, by repeat count of the single
    most-repeated k-gram. Logged as a diagnostic only.

    Deliberately NOT a reward term: as a fraction-of-k-grams it is a no-op
    (measured p100 = 0.14 against lambda*len ~ 1.0), and un-normalised it
    double-prices what clip-higher already prevents.
    """
    w = text.split()
    if len(w) <= k:
        return 0.0
    counts = collections.Counter(" ".join(w[i:i + k]) for i in range(len(w) - k))
    return min(1.0, max(0, counts.most_common(1)[0][1] - free) / float(full - free))


# --------------------------------------------------------------------------
# rollout context: computed once per completion, shared by every term
# --------------------------------------------------------------------------

_TOKENIZERS: dict[str, Any] = {}


def get_tokenizer(name: str):
    if name not in _TOKENIZERS:
        from transformers import AutoTokenizer
        _TOKENIZERS[name] = AutoTokenizer.from_pretrained(name)
    return _TOKENIZERS[name]


class Rollout:
    """One completion, with the derived quantities terms ask for cached."""

    def __init__(self, text: str, ground_truth: Any, extra_info: dict | None,
                 tokenizer_name: str):
        self.text = text
        self.ground_truth = ground_truth
        self.extra_info = extra_info or {}
        self._tok_name = tokenizer_name
        self._cache: dict[str, Any] = {}

    def _memo(self, key: str, fn: Callable[[], Any]) -> Any:
        if key not in self._cache:
            self._cache[key] = fn()
        return self._cache[key]

    @property
    def think(self) -> str:
        return self._memo("think", lambda: split_think(self.text)[0])

    @property
    def answer(self) -> str:
        return self._memo("answer", lambda: split_think(self.text)[1])

    def n_tokens(self, field: str) -> int:
        """field in {response, think, answer}."""
        segment = {"response": lambda: self.text,
                   "think": lambda: self.think,
                   "answer": lambda: self.answer}
        if field not in segment:
            raise ValueError(f"unknown field {field!r}; "
                             f"expected one of {sorted(segment)}")
        return self._memo(f"ntok:{field}", lambda: len(
            get_tokenizer(self._tok_name)(segment[field](),
                                          add_special_tokens=False)["input_ids"]))

    @property
    def format_ok(self) -> bool:
        """Reply is exactly the bare box. Diagnostic only -- a binary format
        penalty is group-constant whenever every completion in a group complies,
        and group-constant terms are invisible to GRPO. Measured with the fixed
        checker: 100% compliance among non-truncated responses."""
        def _check():
            if "</think>" not in self.text:
                # Truncated before answering is not a format violation; there
                # is no reply at all. Charging for it would price truncation.
                return False
            seg = re.sub(r"^\$+|\$+$", "", self.answer.strip()).strip()
            return _BARE_BOX.fullmatch(seg) is not None
        return self._memo("format_ok", _check)


# --------------------------------------------------------------------------
# registries
# --------------------------------------------------------------------------

SCORERS: dict[str, Callable[[Rollout], float]] = {}
TERMS: dict[str, Callable[..., float]] = {}
ASYNC_TERMS: set[str] = set()


def scorer(name: str):
    def deco(fn):
        SCORERS[name] = fn
        return fn
    return deco


def term(name: str, is_async: bool = False):
    def deco(fn):
        TERMS[name] = fn
        if is_async:
            ASYNC_TERMS.add(name)
        return fn
    return deco


@scorer("boxed_int")
def _boxed_int(r: Rollout) -> float:
    """Exact integer match on the last \\boxed{}."""
    gold = norm_int(r.ground_truth if r.ground_truth is not None
                    else r.extra_info.get("answer"))
    pred = norm_int(extract_boxed(r.text))
    return 1.0 if (gold is not None and pred is not None and pred == gold) else 0.0


@scorer("boxed_exact")
def _boxed_exact(r: Rollout) -> float:
    """Whitespace-normalised string match on the last \\boxed{}, for datasets
    whose answers are not integers."""
    gold = r.ground_truth if r.ground_truth is not None else r.extra_info.get("answer")
    pred = extract_boxed(r.text)
    if gold is None or pred is None:
        return 0.0
    norm = lambda s: re.sub(r"\s+", "", str(s)).strip("$")
    return 1.0 if norm(pred) == norm(gold) else 0.0


@term("token_length")
def _token_length(r: Rollout, field: str = "response") -> float:
    """Tokens in `response` / `think` / `answer`.

    `response` is lambda, the compression lever. `answer` closes the structural
    escape hatch from a per-token CoT penalty -- without it the model empties
    <think> and moves the exposition into the reply.
    """
    return float(r.n_tokens(field))


# --------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------

_SPECS: dict[str, dict] = {}


def load_spec(spec_path: str) -> dict:
    if spec_path not in _SPECS:
        with open(spec_path) as f:
            spec = json.load(f)
        for t in spec.get("terms", []):
            if t["type"] not in TERMS:
                raise ValueError(f"unknown reward term {t['type']!r}; "
                                 f"registered: {sorted(TERMS)}")
        if spec["scorer"] not in SCORERS:
            raise ValueError(f"unknown scorer {spec['scorer']!r}; "
                             f"registered: {sorted(SCORERS)}")
        _SPECS[spec_path] = spec
    return _SPECS[spec_path]


def _term_name(t: dict) -> str:
    return t.get("name") or (f"{t['type']}_{t['field']}" if "field" in t else t["type"])


def _term_params(t: dict) -> dict:
    return {k: v for k, v in t.items()
            if k not in ("name", "type", "coeff", "max_penalty")}


def _assemble(r: Rollout, spec: dict, data_source: str | None,
              precomputed: dict[str, float]) -> dict:
    # A row may name a scorer in `data_source` to override the config default,
    # which is how one dataset file can mix tasks.
    scorer_fn = SCORERS.get(data_source) or SCORERS[spec["scorer"]]
    correct = scorer_fn(r)
    score = correct
    out: dict[str, Any] = {}
    for t in spec.get("terms", []):
        name = _term_name(t)
        raw = (precomputed[name] if name in precomputed
               else TERMS[t["type"]](r, **_term_params(t)))
        contribution = -float(t["coeff"]) * float(raw)
        # `max_penalty` bounds ONE term's contribution, so an unbounded raw
        # quantity cannot dominate the reward. answer_length at 2e-3 has a floor
        # of -16.38 against a correctness signal of 1.0; a CORRECT answer that
        # looped scored -12.69 at lam1e4-s1 update 923, and with Dr. GRPO (no
        # std normalisation) that advantage reaches the loss at full size while
        # token-mean also gives it the batch's largest token weight. grad_clip
        # bounds the step norm but not its direction. See main-5k/POSTMORTEM.md.
        cap = t.get("max_penalty")
        capped = cap is not None and contribution < -abs(float(cap))
        if capped:
            contribution = -abs(float(cap))
        score += contribution
        out[f"term/{name}/raw"] = float(raw)
        out[f"term/{name}"] = contribution
        if cap is not None:
            out[f"term/{name}/capped"] = 1.0 if capped else 0.0
    out.update({
        "score": score,
        "correctness": correct,
        # Always logged, never priced.
        "response_tokens": float(r.n_tokens("response")),
        "think_tokens": float(r.n_tokens("think")),
        "answer_tokens": float(r.n_tokens("answer")),
        "answer_chars": float(len(r.answer.strip())),
        # Two distinct failure modes, kept apart. NB the OLD reward.py logged a
        # single `has_boxed` that was really `boxed_is_int` -- it required the
        # box to parse as an integer -- so pre-rewrite logs compare to the
        # second of these, not the first. Measured 12/400 real completions where
        # they disagree: a box containing a non-integer.
        "has_boxed": 1.0 if extract_boxed(r.text) is not None else 0.0,
        "boxed_is_int": 1.0 if norm_int(extract_boxed(r.text)) is not None else 0.0,
        "format_ok": 1.0 if r.format_ok else 0.0,
        "loop_severity": loop_severity(r.text),
        # Must stay 0: the dataset is answer-filtered and duplicates the answer
        # into extra_info. A nonzero value means rows are reaching the reward
        # with no ground truth, and every one of them scores wrong.
        "gt_missing": 0.0 if (r.ground_truth or r.extra_info.get("answer")) else 1.0,
    })
    return out


def _context(solution_str, ground_truth, extra_info, spec) -> Rollout:
    return Rollout(solution_str, ground_truth, extra_info, spec["tokenizer"])


def compute_score(data_source=None, solution_str="", ground_truth=None,
                  extra_info=None, spec_path=None, **kwargs) -> dict:
    """Synchronous entrypoint. Errors if the spec configures an async term."""
    spec = load_spec(spec_path or os.environ["REWARD_SPEC"])
    bad = [t["type"] for t in spec.get("terms", []) if t["type"] in ASYNC_TERMS]
    if bad:
        raise RuntimeError(
            f"terms {bad} are async; point reward.custom_reward_function.name "
            f"at compute_score_async")
    return _assemble(_context(solution_str, ground_truth, extra_info, spec),
                     spec, data_source, {})


async def compute_score_async(data_source=None, solution_str="", ground_truth=None,
                              extra_info=None, spec_path=None, **kwargs) -> dict:
    """Async entrypoint: awaits async terms concurrently, then scores.

    verl's reward manager awaits this directly inside the reward loop, so an
    LLM-judge term is pipelined with generation instead of blocking the trainer.
    """
    spec = load_spec(spec_path or os.environ["REWARD_SPEC"])
    r = _context(solution_str, ground_truth, extra_info, spec)
    pending = [t for t in spec.get("terms", []) if t["type"] in ASYNC_TERMS]
    values = await asyncio.gather(
        *[TERMS[t["type"]](r, **_term_params(t)) for t in pending])
    return _assemble(r, spec, data_source,
                     dict(zip([_term_name(t) for t in pending], values)))


def spec_uses_async(terms: list[dict]) -> bool:
    return any(t["type"] in ASYNC_TERMS for t in terms)
