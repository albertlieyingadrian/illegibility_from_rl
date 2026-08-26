"""Supervision logic in the training function.

Only the parts that run without Modal: checkpoint discovery, eval-path
resolution, and the resource layout the launcher sizes containers from.
"""

import json
from pathlib import Path

from modal_infra import config, paths, train

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "modal_infra/configs/base.yaml"


def test_saved_steps_reads_verl_checkpoint_dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "RUNS", str(tmp_path))
    d = tmp_path / "r"
    for name in ("global_step_200", "global_step_400", "rollouts",
                 "global_step_notanint", "train.log"):
        (d / name).mkdir(parents=True, exist_ok=True)
    assert train._saved_steps("r") == {200, 400}


def test_saved_steps_empty_before_the_run_starts(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "RUNS", str(tmp_path))
    assert train._saved_steps("nonexistent") == set()


def test_eval_data_dir_resolves_from_launcher_metadata():
    meta = {"train": {"dir": "ds-train-aaaa1111"},
            "eval": {"dir": "ds-val-bbbb2222"}}
    assert train.eval_data_dir(meta) == f"{paths.DATASETS}/ds-val-bbbb2222"
    assert train.eval_data_dir({"train": {"dir": "x"}}) is None
    assert train.eval_data_dir(None) is None


def test_eval_cadence_only_fires_on_saved_checkpoints():
    """save_freq 200 / every_steps 400 means eval sees 400, 800 -- never 200."""
    cfg = config.load(BASE, {"eval.every_steps": "400"})
    saved = [s for s in range(200, 1601, cfg.train.save_freq)]
    fired = [s for s in saved if s % cfg.eval.every_steps == 0]
    assert fired == [400, 800, 1200, 1600]


def test_container_sizing_matches_the_verl_layout():
    cfg = config.load(BASE)
    r = cfg.resources
    # what launch.py passes to with_options, and what verl is told
    assert r.gpu_spec == "H200:8" and r.nodes == 1
    kv = dict(x.split("=", 1) for x in
              __import__("modal_infra.verl_args", fromlist=["x"]).build(
                  cfg, "RUN", "/D") if "=" in x and not x.startswith("-"))
    assert int(kv["rollout.n_gpus_per_node"]) * int(kv["rollout.nnodes"]) \
        + int(kv["trainer.n_gpus_per_node"]) * int(kv["trainer.nnodes"]) \
        == r.nodes * r.gpus_per_node


def _row(**kw):
    base = {"correctness": 0.0, "response_tokens": 1000.0, "think_tokens": 900.0,
            "answer_tokens": 100.0, "score": -0.3, "format_ok": 1.0,
            "loop_severity": 0.0, "gt_missing": 0.0,
            "term/length": -0.1, "term/length/raw": 1000.0,
            "term/answer_length": -0.2, "term/answer_length/raw": 100.0}
    base.update(kw)
    return base


def test_digest_reports_terms_and_truncation():
    line = train._digest_line([_row(), _row(correctness=1.0, response_tokens=500.0)],
                              step=200, cap=1000)
    assert "step   200" in line and "n=2" in line
    assert "acc=0.500" in line
    assert "len=750" in line
    assert "trunc=0.500" in line              # one of two hit the cap
    assert "term/length=-0.1000" in line
    assert "term/answer_length=-0.2000" in line
    # /raw companions are not repeated in the line
    assert "term/length/raw" not in line


def test_digest_flags_missing_ground_truth():
    """Every such rollout scores wrong regardless of what the model wrote, so
    it must be impossible to miss."""
    assert "GT_MISSING" in train._digest_line([_row(gt_missing=1.0)], 1, 1000)
    assert "GT_MISSING" not in train._digest_line([_row()], 1, 1000)


def test_digest_survives_an_empty_step():
    assert "no rollouts" in train._digest_line([], 7, 1000)


def _mk_ckpt(root, run, step, world=2, complete=True):
    """A checkpoint as the eval watcher must see it: verl creates the directory
    and only then writes ~13.8GB of shards, so a bare directory means NOT READY.
    `complete=False` reproduces that window."""
    d = root / run / f"global_step_{step}" / "actor"
    d.mkdir(parents=True, exist_ok=True)
    if complete:
        (d / "fsdp_config.json").write_text(json.dumps({"world_size": world}))
        for r in range(world):
            (d / f"model_world_size_{world}_rank_{r}.pt").write_bytes(b"m")
    return d


def test_eval_sweep_spawns_once_per_checkpoint(tmp_path, monkeypatch):
    """The final checkpoint of a run is saved inside the last poll interval, so
    the watcher loop alone would never evaluate it -- and it is the one you most
    want scored. The sweep is factored out so shutdown can run it again."""
    from modal_infra import config

    monkeypatch.setattr(paths, "RUNS", str(tmp_path))
    monkeypatch.setattr(train.checkpoints, "commit", lambda: None)

    spawned = []

    class FakeFn:
        def spawn(self, **kw):
            spawned.append(kw["step"])
            return type("C", (), {"object_id": f"fc-{kw['step']}"})()

    monkeypatch.setattr(train.modal.Function, "from_name",
                        staticmethod(lambda *a, **k: FakeFn()))
    monkeypatch.setattr(train, "log", lambda m: None)

    cfg = config.load(ROOT / "modal_infra/configs/base.yaml",
                      {"eval.every_steps": "200"})
    seen: set = set()
    for s in (200, 400):
        _mk_ckpt(tmp_path, "r", s)
    train._eval_sweep(cfg, "r", "/data", seen)
    assert spawned == [200, 400]

    # a checkpoint appearing after the loop stopped is still picked up
    _mk_ckpt(tmp_path, "r", 600)
    train._eval_sweep(cfg, "r", "/data", seen)
    assert spawned == [200, 400, 600]

    # and nothing is evaluated twice
    train._eval_sweep(cfg, "r", "/data", seen)
    assert spawned == [200, 400, 600]


def test_eval_sweep_respects_the_cadence(tmp_path, monkeypatch):
    from modal_infra import config

    monkeypatch.setattr(paths, "RUNS", str(tmp_path))
    monkeypatch.setattr(train.checkpoints, "commit", lambda: None)
    spawned = []

    class FakeFn:
        def spawn(self, **kw):
            spawned.append(kw["step"])
            return type("C", (), {"object_id": "fc"})()

    monkeypatch.setattr(train.modal.Function, "from_name",
                        staticmethod(lambda *a, **k: FakeFn()))
    monkeypatch.setattr(train, "log", lambda m: None)

    # trigger pinned so param versions == updates; this test is about the
    # cadence gate, not about base.yaml's operating point.
    cfg = config.load(ROOT / "modal_infra/configs/base.yaml",
                      {"eval.every_steps": "400",
                       "async.trigger_parameter_sync_step": "1"})
    for s in (200, 400, 600, 800):
        _mk_ckpt(tmp_path, "r", s)
    train._eval_sweep(cfg, "r", "/data", set())
    assert spawned == [400, 800]


def test_a_spawn_failure_does_not_stop_later_checkpoints(tmp_path, monkeypatch):
    from modal_infra import config

    monkeypatch.setattr(paths, "RUNS", str(tmp_path))
    monkeypatch.setattr(train.checkpoints, "commit", lambda: None)
    logged, spawned = [], []

    class FakeFn:
        def spawn(self, **kw):
            if kw["step"] == 200:
                raise RuntimeError("modal is having a day")
            spawned.append(kw["step"])
            return type("C", (), {"object_id": "fc"})()

    monkeypatch.setattr(train.modal.Function, "from_name",
                        staticmethod(lambda *a, **k: FakeFn()))
    monkeypatch.setattr(train, "log", logged.append)

    cfg = config.load(ROOT / "modal_infra/configs/base.yaml",
                      {"eval.every_steps": "200"})
    for s in (200, 400):
        _mk_ckpt(tmp_path, "r", s)
    train._eval_sweep(cfg, "r", "/data", set())
    assert spawned == [400]
    assert any("could not launch global_step_200" in m for m in logged)


def test_digest_sweep_skips_the_newest_file_until_shutdown(tmp_path, monkeypatch):
    """The newest dump may still be being written, so it is skipped while the
    run is live and included in the final sweep."""
    import json as _json

    from modal_infra import config

    monkeypatch.setattr(paths, "RUNS", str(tmp_path))
    d = tmp_path / "r" / "rollouts"
    d.mkdir(parents=True)
    for step in (1, 2, 3):
        (d / f"{step}.jsonl").write_text(_json.dumps(_row()) + "\n")

    lines = []
    monkeypatch.setattr(train, "log", lines.append)
    cfg = config.load(ROOT / "modal_infra/configs/base.yaml")

    seen: set = set()
    train._digest_sweep(cfg, "r", seen, [])
    assert [l.split()[2] for l in lines] == ["1", "2"]      # 3 withheld

    train._digest_sweep(cfg, "r", seen, [], include_newest=True)
    assert [l.split()[2] for l in lines] == ["1", "2", "3"]


def test_digest_sweep_emits_pooled_lines_on_step_boundaries(tmp_path, monkeypatch):
    """A single dumped step is ~4 distinct problems (SE ~0.25 on accuracy), so
    the per-step line is not readable as a trend. Pooled lines land on absolute
    step boundaries so two runs' windows line up and can be compared."""
    import json as _json

    from modal_infra import config

    monkeypatch.setattr(paths, "RUNS", str(tmp_path))
    d = tmp_path / "r" / "rollouts"
    d.mkdir(parents=True)
    for step in range(1, 18):
        (d / f"{step}.jsonl").write_text(_json.dumps(_row()) + "\n")

    lines = []
    monkeypatch.setattr(train, "log", lines.append)
    cfg = config.load(ROOT / "modal_infra/configs/base.yaml")
    train._digest_sweep(cfg, "r", set(), [], include_newest=True)

    pooled = [l for l in lines if l.startswith("[pooled]")]
    assert [int(l.split()[2]) for l in pooled] == [1, 9]   # boundaries 8 and 16
    assert all("<-8dumps/8upd" in l for l in pooled)
    # every step still gets its own line
    assert len([l for l in lines if l.startswith("[digest]")]) == 17


def test_pool_survives_across_sweeps(tmp_path, monkeypatch):
    """The watcher sweeps every couple of minutes and usually sees one or two
    new steps. A pool local to _digest_sweep resets each call, so a step landing
    on the boundary flushed a `[pooled]` line covering ONE step -- which is what
    the `<-Nst` suffix caught in the first live run."""
    import json as _json

    from modal_infra import config

    monkeypatch.setattr(paths, "RUNS", str(tmp_path))
    d = tmp_path / "r" / "rollouts"
    d.mkdir(parents=True)
    lines = []
    monkeypatch.setattr(train, "log", lines.append)
    cfg = config.load(ROOT / "modal_infra/configs/base.yaml")

    seen: set = set()
    pool: list = []
    # one step arrives per sweep, exactly as it does live
    for step in range(1, 10):
        (d / f"{step}.jsonl").write_text(_json.dumps(_row()) + "\n")
        train._digest_sweep(cfg, "r", seen, pool, include_newest=True)

    pooled = [l for l in lines if l.startswith("[pooled]")]
    assert len(pooled) == 1, "expected one flush at step 8"
    assert "<-8dumps/8upd" in pooled[0], f"pooled only part of the window: {pooled[0]}"
    assert pooled[0].split()[2] == "1"          # window starts at step 1


def test_pool_flush_reports_a_short_window_honestly(tmp_path, monkeypatch):
    """If steps are missing the flush must say so rather than silently pooling
    fewer -- windows of different n are not comparable."""
    import json as _json

    from modal_infra import config

    monkeypatch.setattr(paths, "RUNS", str(tmp_path))
    d = tmp_path / "r" / "rollouts"
    d.mkdir(parents=True)
    for step in (5, 6, 7, 8):
        (d / f"{step}.jsonl").write_text(_json.dumps(_row()) + "\n")
    lines = []
    monkeypatch.setattr(train, "log", lines.append)
    cfg = config.load(ROOT / "modal_infra/configs/base.yaml")
    train._digest_sweep(cfg, "r", set(), [], include_newest=True)
    pooled = [l for l in lines if l.startswith("[pooled]")]
    assert len(pooled) == 1 and "<-4dumps/4upd" in pooled[0]


# --- verl's counters are not optimizer updates -------------------------------
#
# `save_freq` is compared against `current_param_version` and rollout dumps are
# named by the collection counter, so at require_batches or
# trigger_parameter_sync_step > 1 both drift away from the unit every config
# field and every past result is quoted in. These pin the conversion.

def test_save_freq_is_converted_to_param_versions():
    from modal_infra import verl_args

    cfg = config.load(ROOT / "modal_infra/configs/base.yaml",
                      {"async.require_batches": "4",
                       "async.trigger_parameter_sync_step": "2",
                       "train.updates": "800", "train.save_freq": "200",
                       "eval.every_steps": "200"})
    assert cfg.updates_per_collection == 4
    assert cfg.updates_per_version == 8
    argv = verl_args.build(cfg, "r", "/data")
    # 200 updates / 8 updates-per-sync = every 25th param version.
    assert "trainer.save_freq=25" in argv
    # The terminator is in prompts and is unaffected by either knob.
    assert f"rollout.total_rollout_steps={800 * cfg.actor.ppo_mini_batch_size}" in argv


def test_updates_must_divide_into_whole_weight_syncs():
    import pytest

    with pytest.raises(ValueError, match="whole weight syncs"):
        config.load(ROOT / "modal_infra/configs/base.yaml",
                    {"async.require_batches": "12", "train.updates": "250",
                     "train.save_freq": "120", "eval.every_steps": "120"})


def test_eval_cadence_counts_updates_not_checkpoints(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "RUNS", str(tmp_path))
    monkeypatch.setattr(train.checkpoints, "commit", lambda: None)
    logged, spawned = [], []

    class FakeFn:
        def spawn(self, **kw):
            spawned.append(kw["step"])
            return type("C", (), {"object_id": "fc"})()

    monkeypatch.setattr(train.modal.Function, "from_name",
                        staticmethod(lambda *a, **k: FakeFn()))
    monkeypatch.setattr(train, "log", logged.append)

    # trigger pinned to 1 so updates_per_version is exactly require_batches,
    # which is the conversion under test here.
    cfg = config.load(ROOT / "modal_infra/configs/base.yaml",
                      {"async.require_batches": "4",
                       "async.trigger_parameter_sync_step": "1",
                       "train.updates": "800",
                       "train.save_freq": "100", "eval.every_steps": "200"})
    # Versions 25 and 50 are updates 100 and 200; only the latter is on cadence.
    for v in (25, 50):
        _mk_ckpt(tmp_path, "r", v)
    train._eval_sweep(cfg, "r", "/data", set())
    assert spawned == [50], "gated on the checkpoint number instead of updates"
    assert any("update 200 (global_step_50)" in m for m in logged)


def test_digest_reports_updates_not_collections(tmp_path, monkeypatch):
    import json as _json

    monkeypatch.setattr(paths, "RUNS", str(tmp_path))
    d = tmp_path / "r" / "rollouts"
    d.mkdir(parents=True)
    for step in (1, 2, 3):
        (d / f"{step}.jsonl").write_text(_json.dumps(_row()) + "\n")
    lines = []
    monkeypatch.setattr(train, "log", lines.append)
    cfg = config.load(ROOT / "modal_infra/configs/base.yaml",
                      {"async.require_batches": "12", "train.updates": "240",
                       "train.save_freq": "120", "eval.every_steps": "120"})
    train._digest_sweep(cfg, "r", set(), [], include_newest=True)
    digests = [l for l in lines if l.startswith("[digest]")]
    assert [l.split()[2] for l in digests] == ["12", "24", "36"]
    # A single rb=12 collection already spans more than POOL_STEPS updates, so
    # it must flush on its own rather than sitting in the pool forever.
    assert len([l for l in lines if l.startswith("[pooled]")]) == 3


# --- ppo_kl alarm ------------------------------------------------------------

def _kl_line(step, kl):
    return (f"(FullyAsyncTrainer pid=1) step:{step} - training/epoch:0.0 - "
            f"actor/pg_clipfrac:0.01 - actor/ppo_kl:{kl} - "
            f"actor/grad_norm:0.3 - perf/time_per_step:14.0\n").encode()


def test_kl_alarm_fires_once_on_crossing_then_per_decade():
    st = {}
    # Healthy floor: silent.
    assert all(train._kl_alarm(_kl_line(s, 0.001), st) is None for s in range(1, 20))
    first = train._kl_alarm(_kl_line(120, 0.0121), st)
    assert first and "0.0121" in first and "step 120" in first
    # Same decade -> no repeat.
    assert train._kl_alarm(_kl_line(121, 0.05), st) is None
    # Next decade -> one more line.
    nxt = train._kl_alarm(_kl_line(139, 0.1411), st)
    assert nxt and "first crossed at 120" in nxt


def test_kl_alarm_ignores_lines_without_a_step():
    assert train._kl_alarm(b"some other actor/ppo_kl:5.0 log line\n", {}) is None


def test_kl_alarm_would_have_caught_both_observed_divergences():
    # stale-k23 and stale-k8-tis, real values at the update where each first
    # exceeded the threshold, and the grad_norm still healthy at that point.
    for step, kl in ((133, 0.0361), (192, 0.0354)):
        st = {}
        assert train._kl_alarm(_kl_line(step, kl), st) is not None


# --- optimizer-state janitor -------------------------------------------------

def _mk_ckpt_with_optim(root, run, step, optim=True):
    d = root / run / f"global_step_{step}" / "actor"
    d.mkdir(parents=True, exist_ok=True)
    for r in (0, 1):
        (d / f"model_world_size_2_rank_{r}.pt").write_bytes(b"m" * 100)
        (d / f"extra_state_world_size_2_rank_{r}.pt").write_bytes(b"e" * 10)
        if optim:
            (d / f"optim_world_size_2_rank_{r}.pt").write_bytes(b"o" * 1000)
    return d


def _optim_steps(root, run):
    out = []
    for p in sorted((root / run).glob("global_step_*/actor")):
        if any(f.name.startswith("optim_") for f in p.iterdir()):
            out.append(int(p.parent.name.rsplit("_", 1)[1]))
    return sorted(out)


def _cfg_prune(keep, save_optim=True):
    from modal_infra import config
    contents = "[model,optimizer,extra]" if save_optim else "[model,extra]"
    over = {"train.save_contents": contents}
    if keep is None:
        over["train.keep_optimizer_states"] = "null"
    else:
        over["train.keep_optimizer_states"] = str(keep)
    return config.load(ROOT / "modal_infra/configs/base.yaml", over)


def test_prune_keeps_the_newest_n_optimizers(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "RUNS", str(tmp_path))
    monkeypatch.setattr(train, "log", lambda *a: None)
    for s in (100, 200, 300, 400):
        _mk_ckpt_with_optim(tmp_path, "r", s)
    train._prune_optimizer_states(_cfg_prune(2), "r")
    # Weights survive everywhere; optimizer only on the newest two.
    assert _optim_steps(tmp_path, "r") == [300, 400]
    for s in (100, 200, 300, 400):
        d = tmp_path / "r" / f"global_step_{s}" / "actor"
        assert (d / "model_world_size_2_rank_0.pt").exists(), f"weights deleted at {s}"
        assert (d / "extra_state_world_size_2_rank_0.pt").exists()


def test_prune_is_a_noop_when_optimizer_is_not_saved(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "RUNS", str(tmp_path))
    monkeypatch.setattr(train, "log", lambda *a: None)
    for s in (100, 200, 300):
        _mk_ckpt_with_optim(tmp_path, "r", s)
    train._prune_optimizer_states(_cfg_prune(1, save_optim=False), "r")
    assert _optim_steps(tmp_path, "r") == [100, 200, 300]


def test_prune_disabled_by_none(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "RUNS", str(tmp_path))
    monkeypatch.setattr(train, "log", lambda *a: None)
    for s in (100, 200, 300):
        _mk_ckpt_with_optim(tmp_path, "r", s)
    train._prune_optimizer_states(_cfg_prune(None), "r")
    assert _optim_steps(tmp_path, "r") == [100, 200, 300]


def test_prune_never_leaves_zero_resumable_checkpoints(tmp_path, monkeypatch):
    """The safety property: however few checkpoints exist, the newest keeps
    its optimizer, so a crash mid-prune never costs the resume."""
    monkeypatch.setattr(paths, "RUNS", str(tmp_path))
    monkeypatch.setattr(train, "log", lambda *a: None)
    for n in (1, 2, 3, 5):
        run = f"r{n}"
        for i in range(n):
            _mk_ckpt_with_optim(tmp_path, run, (i + 1) * 100)
        train._prune_optimizer_states(_cfg_prune(2), run)
        kept = _optim_steps(tmp_path, run)
        assert kept, f"{run}: pruned every optimizer, run is unresumable"
        assert max(kept) == n * 100, f"{run}: newest checkpoint lost its optimizer"


# --- eval spawn race -------------------------------------------------------
# `_saved_steps` sees global_step_<N> when the DIRECTORY appears; verl then
# spends ~34s writing shards into it. Spawning eval in that window merges a
# partial checkpoint and model_merger exits 1. Cost, measured: 4 of 7 eval
# points lost on lam0-s2, silently, including the update-3500 control point.

def test_partial_checkpoint_is_not_complete(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "RUNS", str(tmp_path))
    _mk_ckpt(tmp_path, "r", 100, complete=False)
    assert train._checkpoint_complete("r", 100) is False

    d = _mk_ckpt(tmp_path, "r", 100)
    (d / "model_world_size_2_rank_1.pt").unlink()      # one shard still to come
    assert train._checkpoint_complete("r", 100) is False

    _mk_ckpt(tmp_path, "r", 100)
    assert train._checkpoint_complete("r", 100) is True


def test_incomplete_checkpoint_is_retried_not_dropped(tmp_path, monkeypatch):
    """It must NOT be marked seen while incomplete, or the eval point is lost
    for good rather than merely delayed until the next sweep."""
    from modal_infra import config

    monkeypatch.setattr(paths, "RUNS", str(tmp_path))
    monkeypatch.setattr(train.checkpoints, "commit", lambda: None)
    monkeypatch.setattr(train, "log", lambda m: None)
    spawned = []

    class FakeFn:
        def spawn(self, **kw):
            spawned.append(kw["step"])
            return type("C", (), {"object_id": "fc-x"})()

    monkeypatch.setattr(train.modal.Function, "from_name",
                        staticmethod(lambda *a, **k: FakeFn()))
    cfg = config.load(ROOT / "modal_infra/configs/base.yaml",
                      {"eval.every_steps": "200"})
    version = 200 // cfg.updates_per_version

    _mk_ckpt(tmp_path, "r", version, complete=False)
    seen: set = set()
    train._eval_sweep(cfg, "r", None, seen)
    assert spawned == [], "must not evaluate a half-written checkpoint"
    assert version not in seen, "must stay eligible for the next sweep"

    _mk_ckpt(tmp_path, "r", version)
    train._eval_sweep(cfg, "r", None, seen)
    assert spawned == [version] and version in seen
