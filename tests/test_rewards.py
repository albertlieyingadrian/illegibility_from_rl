"""Reward scoring.

The differential test is the important one: `reward_golden.jsonl.gz` holds real
completions from sweeps 23-26 together with the values the OLD implementation
computed for them IN PRODUCTION (read out of the rollout dumps, not re-derived).
Ground truth was recovered by joining the dumped prompt against the source
dataset, verified by reproducing the recorded correctness on 300/300 rows.

Cases are bucketed to cover: correct, wrong, truncated mid-think, a box holding
a non-integer, no box at all, repetition loops, and >6k-token responses.

`old["score"]` is deliberately NOT asserted -- those rows come from runs with
different lambdas, so the totals are not comparable. The components are
lambda-independent, and score composition is checked separately.
"""

import gzip
import itertools
import json
from pathlib import Path

import pytest

from modal_infra import rewards

FIXTURE = Path(__file__).parent / "fixtures/reward_golden.jsonl.gz"
MODEL = "Qwen/Qwen3-1.7B"


def spec(terms=None, scorer="boxed_int"):
    return {"scorer": scorer, "tokenizer": MODEL, "terms": terms or []}


@pytest.fixture(scope="module")
def golden():
    with gzip.open(FIXTURE, "rt") as f:
        return [json.loads(line) for line in f]


@pytest.fixture
def spec_file(tmp_path):
    # A UNIQUE path per call. rewards.load_spec memoises by path, so reusing one
    # filename makes the second spec in a test silently resolve to the first --
    # a comparison of two configs would then compare a config with itself.
    n = itertools.count()
    def write(s):
        p = tmp_path / f"spec{next(n)}.json"
        p.write_text(json.dumps(s))
        return str(p)
    return write


# Metric name on the left, old-implementation key on the right. The old
# `has_boxed` required the box to parse as an integer, which is what the new
# `boxed_is_int` means; new `has_boxed` is "any box at all".
SHARED = [("correctness", "correctness"), ("response_tokens", "response_tokens"),
          ("think_tokens", "think_tokens"), ("answer_tokens", "answer_tokens"),
          ("answer_chars", "answer_chars"), ("format_ok", "format_ok"),
          ("loop_severity", "loop_severity"), ("boxed_is_int", "has_boxed")]


def test_fixture_covers_the_failure_modes(golden):
    buckets = {g["bucket"] for g in golden}
    assert buckets == {"correct", "wrong", "truncated", "nonint_box",
                       "no_box", "looping", "long"}
    assert len(golden) >= 30


def test_matches_production_values(golden, spec_file):
    path = spec_file(spec())
    bad = []
    for i, g in enumerate(golden):
        got = rewards.compute_score("olympiads", g["output"], g["ground_truth"],
                                    spec_path=path)
        for new_key, old_key in SHARED:
            if abs(got[new_key] - g["old"][old_key]) > 1e-9:
                bad.append(f"case {i} ({g['bucket']}): {new_key} "
                           f"{got[new_key]} != {g['old'][old_key]}")
    assert not bad, "\n".join(bad)


def test_score_is_exactly_correctness_minus_terms(golden, spec_file):
    path = spec_file(spec([
        {"name": "length", "type": "token_length", "field": "response", "coeff": 1e-4},
        {"name": "answer_length", "type": "token_length", "field": "answer", "coeff": 2e-3},
    ]))
    for g in golden:
        r = rewards.compute_score("olympiads", g["output"], g["ground_truth"],
                                  spec_path=path)
        assert r["score"] == pytest.approx(
            r["correctness"] + r["term/length"] + r["term/answer_length"], abs=1e-12)
        # raw quantity and signed contribution are both logged, and agree
        assert r["term/length"] == pytest.approx(-1e-4 * r["term/length/raw"])
        assert r["term/length/raw"] == r["response_tokens"]
        assert r["term/answer_length/raw"] == r["answer_tokens"]


def test_max_penalty_caps_one_term_and_leaves_others_alone(spec_file):
    """The lam1e4-s1 update-923 shape: a CORRECT answer that looped after
    </think>. Uncapped that scored -12.69; the cap must bound it without
    touching the response-length term, which is separately priced."""
    text = "<think>brief</think>" + "loop " * 4000 + r"\boxed{7}"
    uncapped = spec_file(spec([
        {"name": "length", "type": "token_length", "field": "response", "coeff": 1e-4},
        {"name": "answer_length", "type": "token_length", "field": "answer", "coeff": 2e-3},
    ]))
    capped = spec_file(spec([
        {"name": "length", "type": "token_length", "field": "response", "coeff": 1e-4},
        {"name": "answer_length", "type": "token_length", "field": "answer",
         "coeff": 2e-3, "max_penalty": 1.0},
    ]))
    u = rewards.compute_score("olympiads", text, "7", spec_path=uncapped)
    c = rewards.compute_score("olympiads", text, "7", spec_path=capped)

    assert u["correctness"] == 1.0 and c["correctness"] == 1.0
    assert u["term/answer_length"] < -5.0          # the landmine, unbounded
    assert c["term/answer_length"] == -1.0         # floored
    assert c["term/answer_length/capped"] == 1.0
    # raw is still the true quantity, so the cap is visible after the fact
    assert c["term/answer_length/raw"] == u["term/answer_length/raw"]
    # the other term is untouched, and score still decomposes exactly
    assert c["term/length"] == pytest.approx(u["term/length"])
    assert c["score"] == pytest.approx(
        c["correctness"] + c["term/length"] + c["term/answer_length"], abs=1e-12)
    # "capped" is only emitted for terms that configure a cap
    assert "term/length/capped" not in c


def test_max_penalty_is_inert_below_the_cap(spec_file):
    """Below the cap the term must be bit-identical to the uncapped one, which
    is what makes this safe to adopt: RUNBOOK 2.5's measured regime is
    answers of ~10 tokens."""
    text = "<think>" + "reasoning " * 200 + r"</think>\boxed{7}"
    terms = [{"name": "answer_length", "type": "token_length", "field": "answer",
              "coeff": 2e-3}]
    u = rewards.compute_score("olympiads", text, "7", spec_path=spec_file(spec(terms)))
    c = rewards.compute_score("olympiads", text, "7",
                              spec_path=spec_file(spec([{**terms[0], "max_penalty": 1.0}])))
    assert u["term/answer_length"] == c["term/answer_length"]
    assert c["term/answer_length/capped"] == 0.0


def test_zero_coefficient_is_pure_correctness(golden, spec_file):
    path = spec_file(spec([{"name": "length", "type": "token_length",
                            "field": "response", "coeff": 0.0}]))
    for g in golden:
        r = rewards.compute_score("olympiads", g["output"], g["ground_truth"],
                                  spec_path=path)
        assert r["score"] == r["correctness"]


def test_term_fields_select_different_segments(spec_file):
    text = "<think>" + "reasoning words " * 50 + "</think>\\boxed{7}"
    path = spec_file(spec())
    r = rewards.compute_score("olympiads", text, "7", spec_path=path)
    assert r["correctness"] == 1.0
    assert r["think_tokens"] > 50
    assert 0 < r["answer_tokens"] < 20
    assert r["response_tokens"] >= r["think_tokens"] + r["answer_tokens"] - 2


def test_truncated_response_has_empty_answer_segment(spec_file):
    """An unclosed <think> means it never answered. The old fallback returned
    the whole transcript as the answer, making a truncated CoT look like a 20k
    character reply -- 58% of measured format violations were that bug."""
    r = rewards.compute_score("olympiads", "<think>" + "x " * 500, "7",
                              spec_path=spec_file(spec()))
    assert r["answer_tokens"] == 0
    assert r["answer_chars"] == 0
    assert r["format_ok"] == 0.0
    assert r["correctness"] == 0.0


def test_nested_latex_box_is_compliant(spec_file):
    """\\boxed{\\dfrac{3}{2n-3}} is exactly the bare box we ask for; the old
    strict character class scored it a violation (42% of them)."""
    r = rewards.compute_score("olympiads", "<think>t</think>\\boxed{\\dfrac{3}{2}}",
                              "1", spec_path=spec_file(spec()))
    assert r["format_ok"] == 1.0
    assert r["has_boxed"] == 1.0
    assert r["boxed_is_int"] == 0.0     # not an integer, so not scoreable


def test_ground_truth_falls_back_to_extra_info(spec_file):
    """verl's fully-async path has been seen delivering ground_truth as None."""
    path = spec_file(spec())
    r = rewards.compute_score("olympiads", "<think>t</think>\\boxed{5}", None,
                              extra_info={"answer": "5"}, spec_path=path)
    assert r["correctness"] == 1.0 and r["gt_missing"] == 0.0


def test_missing_ground_truth_is_flagged(spec_file):
    r = rewards.compute_score("olympiads", "<think>t</think>\\boxed{5}", None,
                              extra_info={}, spec_path=spec_file(spec()))
    assert r["gt_missing"] == 1.0


def test_boxed_exact_scorer(spec_file):
    path = spec_file(spec(scorer="boxed_exact"))
    ok = rewards.compute_score("x", "<think>t</think>\\boxed{\\sqrt{2}}",
                               "\\sqrt{2}", spec_path=path)
    no = rewards.compute_score("x", "<think>t</think>\\boxed{\\sqrt{3}}",
                               "\\sqrt{2}", spec_path=path)
    assert ok["correctness"] == 1.0 and no["correctness"] == 0.0


def test_data_source_overrides_the_configured_scorer(spec_file):
    """Lets one dataset file mix tasks: the row names its own scorer."""
    path = spec_file(spec(scorer="boxed_int"))
    r = rewards.compute_score("boxed_exact", "<think>t</think>\\boxed{\\pi}",
                              "\\pi", spec_path=path)
    assert r["correctness"] == 1.0


def test_unknown_scorer_and_term_are_rejected(spec_file):
    with pytest.raises(ValueError, match="unknown scorer"):
        rewards.compute_score("x", "y", "1", spec_path=spec_file(spec(scorer="nope")))
    with pytest.raises(ValueError, match="unknown reward term"):
        rewards.compute_score("x", "y", "1", spec_path=spec_file(
            spec([{"type": "nope", "coeff": 1.0}])))


def test_unknown_field_is_rejected(spec_file):
    with pytest.raises(ValueError, match="unknown field"):
        rewards.compute_score("x", "<think>a</think>\\boxed{1}", "1",
                              spec_path=spec_file(spec(
                                  [{"type": "token_length", "field": "nope",
                                    "coeff": 1.0}])))


def test_async_term_requires_the_async_entrypoint(spec_file, monkeypatch):
    async def judge(r, **kw):
        return 0.5
    monkeypatch.setitem(rewards.TERMS, "judge", judge)
    monkeypatch.setattr(rewards, "ASYNC_TERMS", rewards.ASYNC_TERMS | {"judge"})
    s = spec([{"name": "j", "type": "judge", "coeff": 2.0}])

    with pytest.raises(RuntimeError, match="compute_score_async"):
        rewards.compute_score("x", "<think>t</think>\\boxed{1}", "1",
                              spec_path=spec_file(s))

    import asyncio
    r = asyncio.run(rewards.compute_score_async(
        "x", "<think>t</think>\\boxed{1}", "1", spec_path=spec_file(s)))
    assert r["term/j/raw"] == 0.5
    assert r["score"] == pytest.approx(1.0 - 2.0 * 0.5)
