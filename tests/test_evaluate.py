"""Held-out eval summary statistics.

The one thing worth testing here without a GPU is that raw and conditional
accuracy are computed and reported separately, and that truncation is reported
next to them. Conflating the two overturned a headline result once: `cond_acc`
conditions on the non-truncated population, which GROWS as truncation falls and
absorbs exactly the long, hard problems that used to truncate, so it falls
while the model improves.
"""

from pathlib import Path

from modal_infra import config, evaluate

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "modal_infra/configs/base.yaml"


def rec(correct, truncated, i=0, n_tokens=1000):
    return {"prompt_index": i, "correct": float(correct), "score": -0.1,
            "n_tokens": n_tokens, "think_tokens": n_tokens - 10,
            "answer_tokens": 10, "truncated": truncated}


def test_raw_and_conditional_accuracy_are_both_reported():
    cfg = config.load(BASE)
    # 2 correct, 2 wrong; both wrong ones truncated.
    records = [rec(1, False, 0), rec(1, False, 1), rec(0, True, 2), rec(0, True, 3)]
    s = evaluate._summarise(records, "r", 100, cfg, "val")
    assert s["acc"] == 0.5           # truncated counts as wrong: what reward does
    assert s["cond_acc"] == 1.0      # conditioned away the failures
    assert s["trunc"] == 0.5
    assert s["n"] == 4 and s["n_prompts"] == 4


def test_conditional_accuracy_moves_with_truncation_at_fixed_capability():
    """Same underlying model, different truncation rate: raw is stable, cond
    is not. This is the bias, demonstrated."""
    cfg = config.load(BASE)
    early = [rec(1, False), rec(0, True), rec(0, False), rec(1, False)]
    late = [rec(1, False), rec(0, False), rec(0, False), rec(1, False)]
    a, b = (evaluate._summarise(r, "r", 1, cfg, "val") for r in (early, late))
    assert a["acc"] == b["acc"] == 0.5           # capability unchanged
    assert a["cond_acc"] > b["cond_acc"]         # cond_acc "declines"
    assert a["trunc"] > b["trunc"] == 0.0


def test_cond_acc_is_null_when_everything_truncates():
    """Undefined, not 0.0 -- and `null` rather than NaN, because `json.dump`
    writes a bare NaN that strict JSON parsers reject."""
    import json

    cfg = config.load(BASE)
    s = evaluate._summarise([rec(0, True), rec(0, True)], "r", 1, cfg, "val")
    assert s["acc"] == 0.0 and s["trunc"] == 1.0
    assert s["cond_acc"] is None
    assert json.loads(json.dumps(s, allow_nan=False))["cond_acc"] is None


def test_summary_is_strict_json():
    cfg = config.load(BASE)
    for records in ([rec(1, False), rec(0, True)], [rec(0, True)], [rec(1, False)]):
        import json
        json.dumps(evaluate._summarise(records, "r", 1, cfg, "val"),
                   allow_nan=False)


def test_length_and_reward_means():
    cfg = config.load(BASE)
    s = evaluate._summarise([rec(1, False, 0, 500), rec(0, False, 1, 1500)],
                            "r", 1, cfg, "val")
    assert s["mean_tokens"] == 1000
    assert s["mean_think_tokens"] == 990
    assert s["mean_answer_tokens"] == 10
    assert s["mean_reward"] == -0.1


def test_samples_per_prompt_are_counted_apart_from_prompts():
    cfg = config.load(BASE)
    records = [rec(1, False, 0), rec(0, False, 0), rec(1, False, 1)]
    s = evaluate._summarise(records, "r", 1, cfg, "val")
    assert s["n"] == 3 and s["n_prompts"] == 2
