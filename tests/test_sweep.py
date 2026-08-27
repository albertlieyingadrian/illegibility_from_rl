"""The sweep engine writes the experimental record, so the things that would
silently corrupt an arm get tests: label collisions, coupled keys arriving
together, and the generated config actually resolving to what was asked for."""

from pathlib import Path

import pytest

from modal_infra import config, sweep, verl_args

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "modal_infra" / "configs" / "base.yaml"


def test_expand_is_a_cartesian_product_with_joined_labels():
    arms = sweep.expand([
        [{"_label": "a", "actor.lr": 1e-6}, {"_label": "b", "actor.lr": 2e-6}],
        [{"_label": "s1", "train.seed": 1}, {"_label": "s2", "train.seed": 2}],
    ])
    assert [n for n, _ in arms] == ["a-s1", "a-s2", "b-s1", "b-s2"]
    assert arms[3][1] == {"actor.lr": 2e-6, "train.seed": 2}


def test_single_element_axis_applies_to_every_arm():
    arms = sweep.expand([
        [{"_label": "x", "actor.lr": 1e-6}, {"_label": "y", "actor.lr": 2e-6}],
        [{"_label": "", "train.updates": 480}],
    ])
    assert [n for n, _ in arms] == ["x", "y"]
    assert all(o["train.updates"] == 480 for _, o in arms)


def test_duplicate_labels_are_refused():
    """Two arms with one name would share a run directory, and the second would
    resume the first's checkpoints instead of starting clean."""
    with pytest.raises(SystemExit, match="duplicate arm name"):
        sweep.expand([[{"_label": "a", "actor.lr": 1e-6},
                       {"_label": "a", "actor.lr": 2e-6}]])


def test_nest_turns_dotted_keys_into_readable_yaml():
    assert sweep._nest({"actor.lr": 1e-6, "actor.loss_mode": "cispo",
                        "train.seed": 3}) == {
        "actor": {"lr": 1e-6, "loss_mode": "cispo"}, "train": {"seed": 3}}


def test_written_arm_resolves_to_the_requested_values(tmp_path):
    """The end-to-end property that matters: coupled keys survive the round trip
    through YAML and reach verl's argv together."""
    sweep_dir = tmp_path / "runs" / "sw"
    axes = [[{"_label": "dppotv", "actor.loss_mode": "dppo_tv",
              "actor.clip_ratio_low": 0.15, "actor.clip_ratio_high": 0.15,
              "verl_overrides": ["actor_rollout_ref.actor.clip_ratio_c=10000.0"]}],
            [{"_label": "s2", "train.seed": 2, "train.updates": 480,
              "train.save_freq": 120, "eval.every_steps": 120}]]
    paths = sweep.write_arms(sweep_dir, BASE, axes)
    assert [p.parent.name for p in paths] == ["dppotv-s2"]
    argv = verl_args.build(config.load(paths[0]), "RUN", "/DATA")
    kv = dict(a.split("=", 1) for a in argv if "=" in a and not a.startswith("+"))
    assert kv["actor_rollout_ref.actor.policy_loss.loss_mode"] == "dppo_tv"
    assert kv["actor_rollout_ref.actor.clip_ratio_low"] == "0.15"
    assert kv["actor_rollout_ref.actor.clip_ratio_high"] == "0.15"
    assert kv["actor_rollout_ref.actor.clip_ratio_c"] == "10000.0"
    assert kv["data.seed"] == "2"
    # base.yaml's settled operating point survives an arm that does not mention it
    assert kv["async_training.trigger_parameter_sync_step"] == "2"


def test_written_arm_extends_rather_than_duplicating_base(tmp_path):
    """An arm that copies base wholesale silently freezes the recipe at the
    moment the sweep was written."""
    sweep_dir = tmp_path / "runs" / "sw"
    paths = sweep.write_arms(sweep_dir, BASE, [[{"_label": "a", "actor.lr": 2e-6}]])
    text = paths[0].read_text()
    assert "extends:" in text
    assert "gradient_checkpointing" not in text, "arm duplicated base instead of extending it"


def test_list_valued_overrides_survive(tmp_path):
    sweep_dir = tmp_path / "runs" / "sw"
    paths = sweep.write_arms(
        sweep_dir, BASE,
        [[{"_label": "a", "reward.terms.length.coeff": 1.5e-4}]])
    cfg = config.load(paths[0])
    assert [t.coeff for t in cfg.reward.terms if t.name == "length"] == [1.5e-4]


def test_standalone_arm_inlines_base_and_keeps_its_comments(tmp_path):
    """A standalone arm has to be readable on its own. yaml.dump would strip
    base's comments, which are most of its value."""
    pytest.importorskip("ruamel.yaml")
    sweep_dir = tmp_path / "runs" / "sw"
    paths = sweep.write_arms(
        sweep_dir, BASE,
        [[{"_label": "lam0", "reward.terms.length.coeff": 0.0}]],
        standalone=True)
    text = paths[0].read_text()
    assert "extends" not in (__import__("yaml").safe_load(text) or {})
    # base's own rationale survived the round trip
    assert "lambda: the compression lever" in text
    assert "DO NOT RAISE IT TO 4" in text, "the async rationale did not survive"
    assert "THE batch size" in text
    cfg = config.load(paths[0])
    assert [t.coeff for t in cfg.reward.terms if t.name == "length"] == [0.0]
    # and the untouched sibling term is still there
    assert [t.coeff for t in cfg.reward.terms if t.name == "answer_length"] == [2.0e-3]


def test_standalone_arm_does_not_track_later_base_edits(tmp_path):
    """The tradeoff, pinned: extends-mode arms follow base, standalone ones do
    not. Getting this backwards silently changes a finished experiment."""
    pytest.importorskip("ruamel.yaml")
    fake_base = tmp_path / "base.yaml"
    fake_base.write_text(BASE.read_text())
    axes = [[{"_label": "a", "train.updates": 100}]]
    inlined = sweep.write_arms(tmp_path / "s1", fake_base, axes, standalone=True)[0]
    linked = sweep.write_arms(tmp_path / "s2", fake_base, axes, standalone=False)[0]
    fake_base.write_text(fake_base.read_text().replace("  lr: 1.0e-6", "  lr: 5.0e-6"))
    assert config.load(inlined).actor.lr == 1.0e-6, "standalone arm followed base"
    assert config.load(linked).actor.lr == 5.0e-6, "extends arm did not follow base"


def test_base_is_snapshotted_into_the_sweep_dir(tmp_path):
    """A sweep should say what base it was written against without anyone
    having to diff arm configs against each other to subtract the axes."""
    external = tmp_path / "configs"
    external.mkdir()
    base = external / "base.yaml"
    base.write_text((ROOT / "modal_infra/configs/base.yaml").read_text())
    sweep_dir = tmp_path / "my-sweep"
    sweep_dir.mkdir()
    sweep._snapshot_base(sweep_dir, base)

    snap = sweep_dir / "base.snapshot.yaml"
    assert snap.exists()
    text = snap.read_text()
    # the banner must say it is inert, or someone will edit it expecting effect
    assert "nothing reads this file" in text
    assert "SNAPSHOT of base.yaml" in text
    # and it must actually contain the base, not just the banner
    assert "ppo_mini_batch_size" in text
    assert "max_penalty" in text


def test_a_sweep_that_pins_its_own_base_is_not_snapshotted(tmp_path):
    """When BASE_CONFIG points inside the sweep directory the base is already
    pinned there. Copying it onto itself adds a redundant second file, and the
    snapshot banner ("nothing reads this file") would be false of the pinned
    copy that sweep.py does read."""
    base = tmp_path / "base.yaml"
    base.write_text((ROOT / "modal_infra/configs/base.yaml").read_text())
    sweep._snapshot_base(tmp_path, base)
    assert not (tmp_path / "base.snapshot.yaml").exists()
