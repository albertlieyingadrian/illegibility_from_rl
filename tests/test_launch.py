"""Launcher: dataset conversion, dedup and upload.

Uses a stub volume so nothing touches Modal. What matters here is that a fleet
uploads each distinct dataset exactly once -- concurrent runs writing the same
parquet is a failure mode this project has already hit, and re-uploading the
same 4,000 rows once per sweep arm is pure waste.
"""

import json
from pathlib import Path

import pytest

from modal_infra import config, data, launch

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "modal_infra/configs/base.yaml"
MODEL = "Qwen/Qwen3-1.7B"


class StubVolume:
    """Records uploads; reports whatever has been 'uploaded' so far."""

    def __init__(self):
        self.uploaded: list[str] = []

    def listdir(self, path):
        matches = [p for p in self.uploaded if p.startswith(path + "/")]
        if not matches:
            raise FileNotFoundError(path)
        return [type("E", (), {"path": p})() for p in matches]

    def batch_upload(self, force=False):
        vol = self

        class Batch:
            def __enter__(self_inner):
                return self_inner

            def __exit__(self_inner, *a):
                return False

            def put_file(self_inner, local, remote):
                assert Path(local).exists(), local
                vol.uploaded.append(remote)

        return Batch()


@pytest.fixture
def dataset(tmp_path):
    d = tmp_path / "ds"
    d.mkdir()
    for name in ("train.jsonl", "val.jsonl"):
        (d / name).write_text("\n".join(
            json.dumps({"messages": [{"role": "user", "content": f"what is {i}+1?"}],
                        "ground_truth": str(i + 1)})
            for i in range(3)) + "\n")
    return d


def _cfg(dataset, **over):
    kw = {"data.train_file": str(dataset / "train.jsonl"),
          "eval.eval_file": str(dataset / "val.jsonl")}
    kw.update(over)
    return config.load(BASE, kw)


def test_uploads_train_and_eval_once_each(dataset, tmp_path):
    vol = StubVolume()
    cfg = _cfg(dataset)
    out = launch._prepare_all_with_volume([cfg], Path("/"), vol)
    assert set(out[0]) == {"train", "eval"}
    assert sorted(p.rsplit("/", 1)[-1] for p in vol.uploaded) == \
        ["dataset.json", "dataset.json", "train.parquet", "train.parquet"]
    assert out[0]["train"][0].startswith("/checkpoints/datasets/ds-train-")
    assert out[0]["eval"][0].startswith("/checkpoints/datasets/ds-val-")


def test_a_sweep_uploads_the_shared_dataset_once(dataset):
    """Five lambda arms share one dataset -- upload it once, not five times."""
    vol = StubVolume()
    cfgs = [_cfg(dataset, **{"reward.terms.length.coeff": str(c), "name": f"a{i}"})
            for i, c in enumerate([0, 1e-5, 5e-5, 1e-4, 1.5e-4])]
    out = launch._prepare_all_with_volume(cfgs, Path("/"), vol)
    assert len(vol.uploaded) == 4          # train + eval, x2 files
    assert len({o["train"][0] for o in out}) == 1
    assert all(o["train"][1]["reused"] is False for o in out[:1])


def test_second_launch_reuses_the_uploaded_copy(dataset):
    vol = StubVolume()
    cfg = _cfg(dataset)
    launch._prepare_all_with_volume([cfg], Path("/"), vol)
    n = len(vol.uploaded)
    out = launch._prepare_all_with_volume([cfg], Path("/"), vol)
    assert len(vol.uploaded) == n          # nothing re-uploaded
    assert out[0]["train"][1]["reused"] is True


def test_a_different_system_prompt_is_a_different_dataset(dataset):
    vol = StubVolume()
    a = _cfg(dataset)
    b = _cfg(dataset, **{"data.system_prompt": "be terse"})
    out = launch._prepare_all_with_volume([a, b], Path("/"), vol)
    assert out[0]["train"][0] != out[1]["train"][0]
    assert len(vol.uploaded) == 8          # two distinct datasets, 2 files each


def test_editing_the_jsonl_changes_the_directory(dataset):
    vol = StubVolume()
    cfg = _cfg(dataset)
    first = launch._prepare_all_with_volume([cfg], Path("/"), vol)[0]["train"][0]
    (dataset / "train.jsonl").write_text(json.dumps(
        {"messages": [{"role": "user", "content": "new problem"}],
         "ground_truth": "9"}) + "\n")
    second = launch._prepare_all_with_volume([cfg], Path("/"), vol)[0]["train"][0]
    assert first != second, "content-addressing must notice an edited dataset"


def test_eval_disabled_skips_the_eval_upload(dataset):
    vol = StubVolume()
    cfg = _cfg(dataset, **{"eval.enabled": "false", "eval.eval_file": "null"})
    out = launch._prepare_all_with_volume([cfg], Path("/"), vol)
    assert set(out[0]) == {"train"}
    assert len(vol.uploaded) == 2
