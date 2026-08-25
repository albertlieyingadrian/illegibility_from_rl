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
