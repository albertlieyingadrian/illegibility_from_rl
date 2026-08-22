"""Config loading and validation.

The validators exist because each of these mistakes has actually cost a sweep:
a typo'd key silently ignored, an eval cadence that never lined up with a saved
checkpoint, a trajectory count that did not divide across trainer GPUs.
"""

from pathlib import Path

import pytest
from pydantic import ValidationError

from modal_infra import config

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "modal_infra/configs/base.yaml"


def test_base_loads_with_recipe_defaults():
    c = config.load(BASE)
    assert c.name == "base"
    assert c.actor.lr == 1e-6
    assert c.actor.loss_mode == "cispo"
    assert c.actor.norm_adv_by_std_in_grpo is False
    assert c.rollout.temperature == 1.0
    assert c.resources.rollout_gpus == 6 and c.resources.train_gpus == 2
    assert [t.coeff for t in c.reward.terms] == [1e-4, 2e-3]


def test_extends_merges_deeply(tmp_path):
    child = tmp_path / "child.yaml"
    child.write_text(
        f"extends: {BASE}\n"
        "actor:\n"
        "  lr: 2.0e-6\n"
        "rollout:\n"
        "  temperature: 1.5\n")
    c = config.load(child)
    assert c.actor.lr == 2e-6
    assert c.rollout.temperature == 1.5
    # untouched siblings survive the merge
    assert c.actor.loss_mode == "cispo"
    assert c.rollout.n_generations == 16
    assert c.name == "child"


def test_dotted_overrides_are_yaml_typed():
    c = config.load(BASE, {"actor.lr": "3e-6",
                           "actor.calculate_entropy": "false",
                           "rollout.n_generations": "8",
                           "name": "my-run"})
    assert c.actor.lr == 3e-6 and isinstance(c.actor.lr, float)
    assert c.actor.calculate_entropy is False
    assert c.rollout.n_generations == 8
    assert c.name == "my-run"


def test_async_block_uses_its_yaml_name():
    c = config.load(BASE, {"async.partial_rollout": "false"})
    assert c.async_.partial_rollout is False


def test_unknown_key_is_an_error():
    with pytest.raises(ValidationError, match="actor.lr_typo|Extra inputs"):
        config.load(BASE, {"actor.lr_typo": "1e-6"})




def test_layout_must_tile_into_whole_containers():
    # 5 + 2 = 7 GPUs is not a whole number of 8-GPU containers.
    with pytest.raises(ValidationError, match="multiple of gpus_per_node"):
        config.load(BASE, {"resources.rollout_gpus": "5"})


def test_container_count_is_derived():
    c = config.load(BASE)
    assert c.resources.nodes == 1 and c.resources.gpu_spec == "H200:8"
    multi = config.load(BASE, {"resources.rollout_nodes": "2",
                               "resources.rollout_gpus": "8",
                               "resources.train_gpus": "8"})
    assert multi.resources.total_gpus == 24
    assert multi.resources.nodes == 3          # 2 generator + 1 trainer
    assert multi.resources.gpu_spec == "H200:8"


def test_a_pool_node_cannot_exceed_container_size():
    with pytest.raises(ValidationError, match="cannot span containers"):
        config.load(BASE, {"resources.gpus_per_node": "4",
                           "resources.rollout_gpus": "6",
                           "resources.train_gpus": "2"})


def test_gpus_per_node_capped_at_container_limit():
    with pytest.raises(ValidationError, match="1-8 GPUs"):
        config.load(BASE, {"resources.gpus_per_node": "16",
                           "resources.rollout_gpus": "12"})


def test_total_must_tile_into_whole_containers():
    with pytest.raises(ValidationError, match="multiple of gpus_per_node"):
        config.load(BASE, {"resources.rollout_nodes": "2",
                           "resources.rollout_gpus": "6"})   # 12 + 2 = 14


def test_eval_cadence_must_hit_saved_checkpoints():
    with pytest.raises(ValidationError, match="multiple of train.save_freq"):
        config.load(BASE, {"eval.every_steps": "150"})


def test_eval_requires_an_eval_file():
    with pytest.raises(ValidationError, match="eval.eval_file"):
        config.load(BASE, {"eval.eval_file": "null"})


def test_batch_is_mini_batch_times_require_batches():
    """verl collects ppo_mini_batch_size * require_batches PROMPTS per update
    (fully_async_trainer.py:151), each with n_generations completions. There is
    no separate prompts-per-update knob -- a field named that used to exist and
    reached verl in no way at all."""
    c = config.load(BASE)
    assert c.actor.ppo_mini_batch_size * c.async_.require_batches == 4
    with pytest.raises(ValidationError, match="Extra inputs|prompts_per_update"):
        config.load(BASE, {"rollout.prompts_per_update": "16"})


def test_trajectory_divisibility_uses_the_real_batch():
    # 4 x 1 x 16 = 64 trajectories, which does not divide across 3 trainer GPUs
    with pytest.raises(ValidationError, match="divide evenly"):
        config.load(BASE, {"resources.train_gpus": "3", "resources.rollout_gpus": "5",
                           "resources.gpus_per_node": "8"})


def test_system_prompt_sources_are_exclusive():
    with pytest.raises(ValidationError, match="not both"):
        config.load(BASE, {"data.system_prompt": "hi",
                           "data.system_prompt_file": "p.txt"})


def test_empty_system_prompt_is_distinct_from_none():
    """`""` strips the dataset's system message; null leaves it alone."""
    assert config.load(BASE, {"data.system_prompt": "''"}).data.system_prompt == ""
    assert config.load(BASE).data.system_prompt is None


def test_dump_round_trips(tmp_path):
    c = config.load(BASE)
    p = tmp_path / "resolved.yaml"
    p.write_text(config.dump(c))
    assert config.load(p).model_dump() == c.model_dump()


def test_reward_terms_addressed_by_name():
    c = config.load(BASE, {"reward.terms.length.coeff": "1.5e-4"})
    by_name = {t.name: t.coeff for t in c.reward.terms}
    assert by_name["length"] == 1.5e-4
    assert by_name["answer_length"] == 2e-3   # untouched


def test_reward_terms_addressed_by_index():
    c = config.load(BASE, {"reward.terms.1.coeff": "0"})
    assert c.reward.terms[1].coeff == 0


def test_unknown_term_name_lists_the_options():
    with pytest.raises(ValueError, match="no list item named 'lenght'"):
        config.load(BASE, {"reward.terms.lenght.coeff": "0"})
