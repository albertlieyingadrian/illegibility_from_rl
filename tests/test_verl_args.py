"""The argv builder is the single point where a config becomes a training run,
so it gets a golden test.

`golden_base_argv.txt` was verified key-by-key against the command that
produced s26b -- the run behind the headline result (37% compression at zero
accuracy cost). Every training-semantics key matched exactly. The only
differences, all intentional:

  removed  reward_kwargs.{lam,answer_penalty,gate_on_correct,hinge_l0,loop_penalty}
           -> replaced by reward_kwargs.spec_path (the term list as JSON)
  added    rollout.top_p            (was left at verl's default, now explicit)
  added    reward.num_workers       (needed for async LLM-judge rewards later)
  changed  data.val_files           -> train.parquet; in-loop validation is
                                      disabled, eval runs out-of-band
  changed  default_local_dir        -> /checkpoints/runs/<name> (was /checkpoints/<name>)

If this test fails, either you changed the recipe on purpose -- regenerate the
golden and say so in the commit -- or you changed it by accident.
"""

from pathlib import Path

import pytest

from modal_infra import config, verl_args

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = Path(__file__).parent / "golden_base_argv.txt"


def _keyed(argv):
    return dict(x.split("=", 1) for x in argv if "=" in x and not x.startswith("-"))


def test_base_config_matches_golden():
    cfg = config.load(ROOT / "modal_infra/configs/base.yaml")
    argv = verl_args.build(cfg, "RUN", "/DATA")
    expected = GOLDEN.read_text().splitlines()
    assert argv == expected, (
        "argv drifted from the golden s26b-equivalent command:\n"
        + "\n".join(f"  -{x}" for x in expected if x not in argv)
        + "\n".join(f"  +{x}" for x in argv if x not in expected))


def test_recipe_invariants():
    """The settings that are load-bearing and easy to break silently."""
    cfg = config.load(ROOT / "modal_infra/configs/base.yaml")
    kv = _keyed(verl_args.build(cfg, "RUN", "/DATA"))
    # Dr. GRPO: dividing by the group std cancels the length coefficient
    # exactly in groups of uniform correctness.
    assert kv["algorithm.norm_adv_by_std_in_grpo"] == "False"
    # clip-higher and mb=4 are one knob; mb=4 with a symmetric clip scored 0.000.
    assert kv["actor_rollout_ref.actor.clip_ratio_high"] == "0.28"
    assert kv["actor_rollout_ref.actor.ppo_mini_batch_size"] == "4"
    assert kv["actor_rollout_ref.actor.policy_loss.loss_mode"] == "cispo"
    # Optimizer state is required: Modal caps timeout at 24h and preempts all
    # GPU functions, so a long run restarts, and a resume without it zeroes
    # Adam's moments. train.keep_optimizer_states bounds the disk cost.
    assert kv["actor_rollout_ref.actor.checkpoint.save_contents"] == "[model,optimizer,extra]"
    assert (kv["actor_rollout_ref.actor.checkpoint.load_contents"]
            == kv["actor_rollout_ref.actor.checkpoint.save_contents"])
    # The async operating point. C = mini * rb * (staleness+1) * trigger = 12,
    # so k = C/mini - 1 = 2. k=5 diverged 2 of 3 seeds; do not raise trigger.
    assert kv["async_training.staleness_threshold"] == "0.5"
    assert kv["async_training.trigger_parameter_sync_step"] == "2"
    assert kv["async_training.require_batches"] == "1"
    # In-loop validation must stay off; eval runs in its own container.
    assert kv["trainer.test_freq"] == "-1"
    assert kv["trainer.val_before_train"] == "False"


def test_overrides_win():
    cfg = config.load(ROOT / "modal_infra/configs/base.yaml",
                      {"verl_overrides": "['actor_rollout_ref.actor.optim.lr=9e-9']"})
    argv = verl_args.build(cfg, "RUN", "/DATA")
    assert argv[-1] == "actor_rollout_ref.actor.optim.lr=9e-9"


def test_reward_spec_round_trips_into_the_reward_module(tmp_path):
    """The spec verl_args writes must be exactly what rewards.py can load --
    they are separated by a container boundary, so nothing else checks this."""
    import json

    from modal_infra import rewards

    cfg = config.load(ROOT / "modal_infra/configs/base.yaml")
    p = tmp_path / "reward_spec.json"
    p.write_text(json.dumps(verl_args.reward_spec(cfg)))

    r = rewards.compute_score("olympiads", "<think>abc</think>\\boxed{4}", "4",
                              spec_path=str(p))
    assert r["correctness"] == 1.0
    assert r["term/length/raw"] == r["response_tokens"]
    assert r["score"] == pytest.approx(
        1.0 - 1e-4 * r["response_tokens"] - 2e-3 * r["answer_tokens"])


def test_async_term_switches_the_entrypoint(monkeypatch):
    async def judge(r, **kw):
        return 0.0

    from modal_infra import rewards
    monkeypatch.setitem(rewards.TERMS, "judge", judge)
    monkeypatch.setattr(rewards, "ASYNC_TERMS", rewards.ASYNC_TERMS | {"judge"})

    cfg = config.load(ROOT / "modal_infra/configs/base.yaml")
    assert verl_args.reward_entrypoint(cfg) == "compute_score"
    cfg.reward.terms.append(
        config.RewardTerm(name="j", type="judge", coeff=1.0))
    assert verl_args.reward_entrypoint(cfg) == "compute_score_async"
    kv = _keyed(verl_args.build(cfg, "RUN", "/DATA"))
    assert kv["reward.custom_reward_function.name"] == "compute_score_async"


def test_updates_are_expressed_in_verls_prompt_unit():
    """verl's `rollout.total_rollout_steps` counts PROMPTS and it consumes
    ppo_mini_batch_size of them per optimizer update. Getting this wrong is not
    cosmetic: the old launcher used prompts_per_update * steps, which at
    mb=4/ppu=16 made a nominal 1600-step run 6,400 updates.

    s26b -- the run behind the headline result -- ran total_rollout_steps=6400,
    which verl reported as 1600 `step:`s.
    """
    cfg = config.load(ROOT / "modal_infra/configs/base.yaml")
    kv = _keyed(verl_args.build(cfg, "RUN", "/D"))
    assert cfg.train.updates == 1600
    assert kv["rollout.total_rollout_steps"] == "6400"

    # and it tracks mini-batch size, not prompts_per_update
    c2 = config.load(ROOT / "modal_infra/configs/base.yaml",
                     {"train.updates": "100", "actor.ppo_mini_batch_size": "8"})
    assert _keyed(verl_args.build(c2, "R", "/D"))["rollout.total_rollout_steps"] == "800"
