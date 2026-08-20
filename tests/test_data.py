"""Dataset conversion.

Uses the real Qwen3 tokenizer (it is tiny to load and cached) rather than a
stub, because the prompt-length filter and the transformers-4-vs-5 return-shape
difference are exactly what these tests are for.
"""

import json

import pandas as pd
import pytest

from modal_infra import data

MODEL = "Qwen/Qwen3-1.7B"


def write(tmp_path, rows, name="train.jsonl"):
    p = tmp_path / "ds" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return p


def row(user="what is 2+2?", gt="4", **kw):
    return {"messages": [{"role": "user", "content": user}], "ground_truth": gt, **kw}


def test_builds_verl_schema(tmp_path):
    src = write(tmp_path, [row(), row("what is 3+3?", "6")])
    out = tmp_path / "out"
    stats = data.build(src, out, model_path=MODEL)
    assert stats.rows_in == 2 and stats.rows_out == 2

    df = pd.read_parquet(out / "train.parquet")
    assert set(df.columns) == {"data_source", "prompt", "ability",
                               "reward_model", "extra_info"}
    assert df.reward_model[0]["ground_truth"] == "4"
    # ground_truth is duplicated into extra_info: verl's fully-async path has
    # been seen delivering reward_model.ground_truth as None.
    assert df.extra_info[0]["answer"] == "4"
    assert df.extra_info[0]["index"] == 0
    assert df.data_source[0] == "ds/train"


def test_ground_truth_coerced_to_string(tmp_path):
    src = write(tmp_path, [row(gt=42)])
    df = pd.read_parquet(tmp_path / "out" / "train.parquet") if False else None
    data.build(src, tmp_path / "out", model_path=MODEL)
    df = pd.read_parquet(tmp_path / "out" / "train.parquet")
    assert df.reward_model[0]["ground_truth"] == "42"


def test_system_prompt_override_replaces(tmp_path):
    src = write(tmp_path, [{"messages": [{"role": "system", "content": "old"},
                                         {"role": "user", "content": "hi"}],
                            "ground_truth": "1"}])
    data.build(src, tmp_path / "out", model_path=MODEL, system_prompt="new")
    df = pd.read_parquet(tmp_path / "out" / "train.parquet")
    assert list(df.prompt[0]) == [{"role": "system", "content": "new"},
                                  {"role": "user", "content": "hi"}]


def test_system_prompt_override_inserts_when_absent(tmp_path):
    src = write(tmp_path, [row()])
    data.build(src, tmp_path / "out", model_path=MODEL, system_prompt="sys")
    df = pd.read_parquet(tmp_path / "out" / "train.parquet")
    assert df.prompt[0][0] == {"role": "system", "content": "sys"}


def test_empty_system_prompt_strips(tmp_path):
    src = write(tmp_path, [{"messages": [{"role": "system", "content": "old"},
                                         {"role": "user", "content": "hi"}],
                            "ground_truth": "1"}])
    data.build(src, tmp_path / "out", model_path=MODEL, system_prompt="")
    df = pd.read_parquet(tmp_path / "out" / "train.parquet")
    assert [m["role"] for m in df.prompt[0]] == ["user"]


def test_none_system_prompt_leaves_row_alone(tmp_path):
    src = write(tmp_path, [{"messages": [{"role": "system", "content": "keep"},
                                         {"role": "user", "content": "hi"}],
                            "ground_truth": "1"}])
    data.build(src, tmp_path / "out", model_path=MODEL, system_prompt=None)
    df = pd.read_parquet(tmp_path / "out" / "train.parquet")
    assert df.prompt[0][0]["content"] == "keep"


def test_overlong_prompts_are_dropped_and_counted(tmp_path):
    src = write(tmp_path, [row()] * 19 + [row("x " * 5000)])
    stats = data.build(src, tmp_path / "out", model_path=MODEL,
                       max_prompt_tokens=1024)
    assert stats.rows_in == 20 and stats.rows_out == 19
    assert stats.dropped_overlong == 1
    assert stats.max_prompt_tokens_seen > 1024


def test_too_many_drops_is_an_error(tmp_path):
    src = write(tmp_path, [row(), row("x " * 5000)])
    with pytest.raises(data.DatasetError, match="dropped 1/2"):
        data.build(src, tmp_path / "out", model_path=MODEL, max_prompt_tokens=1024)


def test_token_count_survives_transformers_5_batchencoding():
    """`len(apply_chat_template(tokenize=True))` is 2 on transformers 5.x --
    the key count, not the token count. Regression guard."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    n = data.n_prompt_tokens(tok, [{"role": "user", "content": "hello " * 50}], True)
    assert n > 50


@pytest.mark.parametrize("bad,match", [
    ({"messages": [{"role": "user", "content": "hi"}]}, "ground_truth"),
    ({"messages": [], "ground_truth": "1"}, "non-empty list"),
    ({"messages": [{"role": "user", "content": "hi"}], "ground_truth": "1",
      "answer": "1"}, "unknown keys"),
    ({"messages": [{"role": "bot", "content": "hi"}], "ground_truth": "1"}, "not in"),
    ({"messages": [{"role": "user", "content": "hi"},
                   {"role": "system", "content": "s"}], "ground_truth": "1"},
     "must be first"),
    ({"messages": [{"role": "user", "content": "hi"},
                   {"role": "assistant", "content": "4"}], "ground_truth": "1"},
     "last message must be"),
    ({"messages": [{"role": "user", "content": 42}], "ground_truth": "1"},
     "must be a string"),
])
def test_validation_rejects(tmp_path, bad, match):
    src = write(tmp_path, [bad])
    with pytest.raises(data.DatasetError, match=match):
        data.build(src, tmp_path / "out", model_path=MODEL)


def test_error_names_the_line(tmp_path):
    src = write(tmp_path, [row(), row(), {"messages": [], "ground_truth": "1"}])
    with pytest.raises(data.DatasetError, match=r"train\.jsonl:3"):
        data.build(src, tmp_path / "out", model_path=MODEL)


def test_fingerprint_tracks_content_and_params(tmp_path):
    a = write(tmp_path, [row()])
    b = write(tmp_path, [row("different")], name="other.jsonl")
    p = {"max_prompt_tokens": 1024}
    assert data.fingerprint(a, p) == data.fingerprint(a, p)
    assert data.fingerprint(a, p) != data.fingerprint(b, p)
    assert data.fingerprint(a, p) != data.fingerprint(a, {"max_prompt_tokens": 512})


def test_sidecar_records_provenance(tmp_path):
    src = write(tmp_path, [row()])
    data.build(src, tmp_path / "out", model_path=MODEL, system_prompt="sys")
    meta = json.loads((tmp_path / "out" / "dataset.json").read_text())
    assert meta["rows_out"] == 1
    assert meta["params"]["system_prompt"] == "sys"
    assert meta["fingerprint"] and len(meta["fingerprint"]) == 8
