"""Model reference parsing and merge caching (no Modal, no GPU)."""

import os

import pytest

from modal_infra import checkpoints as ckpt
from modal_infra import paths


@pytest.mark.parametrize("ref,expected", [
    ("s26-lam0:1600", ckpt.ModelRef(run="s26-lam0", step=1600)),
    ("s26-lam0:latest", ckpt.ModelRef(run="s26-lam0", step=None)),
    ("Qwen/Qwen3-1.7B", ckpt.ModelRef(model_id="Qwen/Qwen3-1.7B")),
    ("hf:org/model", ckpt.ModelRef(model_id="org/model")),
    ("/checkpoints/x", ckpt.ModelRef(model_id="/checkpoints/x")),
    ("./local", ckpt.ModelRef(model_id="./local")),
])
def test_parse_ref(ref, expected):
    assert ckpt.parse_ref(ref) == expected


def test_bare_hf_id_is_not_mistaken_for_a_checkpoint():
    r = ckpt.parse_ref("Qwen/Qwen3-1.7B")
    assert not r.is_checkpoint and r.model_id == "Qwen/Qwen3-1.7B"


def test_nonsense_step_is_rejected():
    with pytest.raises(ValueError, match="bad model ref"):
        ckpt.parse_ref("run:step7")


def test_list_steps_requires_an_actor_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "RUNS", str(tmp_path))
    (tmp_path / "r" / "global_step_200" / "actor").mkdir(parents=True)
    (tmp_path / "r" / "global_step_400" / "actor").mkdir(parents=True)
    (tmp_path / "r" / "global_step_600").mkdir(parents=True)   # no actor/ yet
    (tmp_path / "r" / "rollouts").mkdir(parents=True)
    assert ckpt.list_steps("r") == [200, 400]


def test_merge_is_skipped_when_already_done(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "RUNS", str(tmp_path))
    (tmp_path / "r" / "global_step_5" / "actor").mkdir(parents=True)
    merged = tmp_path / "r" / "hf" / "step_5"
    merged.mkdir(parents=True)
    (merged / ".done").write_text("x")

    def boom(*a, **k):
        raise AssertionError("should not re-merge a completed checkpoint")

    monkeypatch.setattr(ckpt.subprocess, "run", boom)
    assert ckpt.merge("r", 5) == str(merged)


def test_incomplete_merge_is_not_treated_as_done(tmp_path, monkeypatch):
    """A crashed merge leaves weights without `.done`; it must be redone."""
    monkeypatch.setattr(paths, "RUNS", str(tmp_path))
    (tmp_path / "r" / "global_step_5" / "actor").mkdir(parents=True)
    (tmp_path / "r" / "hf" / "step_5").mkdir(parents=True)

    calls = []
    monkeypatch.setattr(ckpt.subprocess, "run",
                        lambda *a, **k: calls.append(a) or None)
    ckpt.merge("r", 5)
    assert len(calls) == 1
    assert os.path.exists(tmp_path / "r" / "hf" / "step_5" / ".done")


def test_lock_is_released_when_the_merge_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "RUNS", str(tmp_path))
    (tmp_path / "r" / "global_step_5" / "actor").mkdir(parents=True)

    def fail(*a, **k):
        raise RuntimeError("merger blew up")

    monkeypatch.setattr(ckpt.subprocess, "run", fail)
    with pytest.raises(RuntimeError):
        ckpt.merge("r", 5)
    lock = str(tmp_path / "r" / "hf" / "step_5") + ".lock"
    assert not os.path.exists(lock), "a stale lock would wedge every later merge"
    # and the next attempt can proceed
    monkeypatch.setattr(ckpt.subprocess, "run", lambda *a, **k: None)
    ckpt.merge("r", 5)


def test_missing_checkpoint_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "RUNS", str(tmp_path))
    with pytest.raises(FileNotFoundError):
        ckpt.merge("nope", 100)


def test_latest_resolves_to_the_highest_step(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "RUNS", str(tmp_path))
    for s in (200, 1600, 800):
        (tmp_path / "r" / f"global_step_{s}" / "actor").mkdir(parents=True)
    monkeypatch.setattr(ckpt.subprocess, "run", lambda *a, **k: None)
    assert ckpt.resolve("r:latest").endswith("step_1600")


def test_plain_ids_resolve_without_touching_the_filesystem():
    assert ckpt.resolve("Qwen/Qwen3-1.7B") == "Qwen/Qwen3-1.7B"
    assert ckpt.resolve("/some/dir") == "/some/dir"
