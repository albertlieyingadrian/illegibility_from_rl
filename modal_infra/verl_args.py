"""Translate a RunConfig into the argv for verl's fully-async entrypoint.

Kept free of any modal import so it can be unit-tested locally, and so a
`--dry-run` prints the exact command a run would execute.

Architecture being driven (verl 0.8.0 `fully_async_policy`):
  - rollout GPUs run standalone vLLM replicas, streaming completed samples into
    a queue while training proceeds
  - trainer GPUs (FSDP2) consume mini-batches from that queue
  - rewards are scored by a pool of Ray actors CONCURRENTLY with generation
  - NCCL weight sync every `trigger_parameter_sync_step` updates; staleness
    bounded by `async_training.staleness_threshold`; interrupted generations
    resume after sync when `partial_rollout` is on
"""

from __future__ import annotations

from . import paths
from .config import RunConfig
from .rewards import spec_uses_async

ENTRYPOINT = ["python3", "-m",
              "verl.experimental.fully_async_policy.fully_async_main"]


def reward_spec(cfg: RunConfig) -> dict:
    """The JSON blob written to `paths.REWARD_SPEC` and read by rewards.py."""
    return {
        "scorer": cfg.reward.scorer,
        "tokenizer": cfg.model.tokenizer or cfg.model.path,
        "terms": [t.model_dump(exclude_none=True) for t in cfg.reward.terms],
    }


def reward_entrypoint(cfg: RunConfig) -> str:
    """`compute_score_async` when any configured term does I/O. verl's reward
    manager detects the coroutine and awaits it, so judge calls are pipelined
    with generation instead of blocking the trainer."""
    return ("compute_score_async"
            if spec_uses_async(reward_spec(cfg)["terms"]) else "compute_score")


def build(cfg: RunConfig, run_name: str, data_dir: str) -> list[str]:
    a, r, m, t, e = cfg.actor, cfg.rollout, cfg.model, cfg.train, cfg.eval
    train_parquet = f"{data_dir}/train.parquet"
    save_contents = "[" + ",".join(t.save_contents) + "]"

    argv = ENTRYPOINT + [
        "algorithm.adv_estimator=grpo",
        f"algorithm.norm_adv_by_std_in_grpo={a.norm_adv_by_std_in_grpo}",

        f"data.train_files={train_parquet}",
        # verl requires val_files to exist even with validation disabled below.
        # Held-out eval runs out-of-band (eval.py), so this is never read.
        f"data.val_files={train_parquet}",
        # fully-async streams one prompt at a time into the rollout queue; the
        # "batch" is assembled downstream from whatever has finished.
        "data.train_batch_size=0",
        "data.gen_batch_size=1",
        "data.return_raw_chat=True",
        f"data.max_prompt_length={cfg.data.max_prompt_tokens}",
        *([f"data.seed={t.seed}"] if t.seed is not None else []),
        f"data.max_response_length={r.max_response_length}",
        "data.filter_overlong_prompts=True",
        f"+data.apply_chat_template_kwargs.enable_thinking={m.enable_thinking}",

        f"actor_rollout_ref.model.path={m.path}",
        "actor_rollout_ref.model.use_remove_padding=True",
        f"actor_rollout_ref.model.enable_gradient_checkpointing={m.gradient_checkpointing}",
        f"actor_rollout_ref.model.enable_activation_offload={m.activation_offload}",
        f"actor_rollout_ref.actor.fsdp_config.offload_policy={m.fsdp_offload_policy}",
        # Rollout and training run on disjoint GPU sets, so no hybrid engine.
        "actor_rollout_ref.hybrid_engine=False",
        "actor_rollout_ref.actor.strategy=fsdp2",
        "critic.strategy=fsdp2",

        f"actor_rollout_ref.actor.optim.lr={a.lr}",
        f"actor_rollout_ref.actor.ppo_mini_batch_size={a.ppo_mini_batch_size}",
        f"actor_rollout_ref.actor.clip_ratio_low={a.clip_ratio_low}",
        f"actor_rollout_ref.actor.clip_ratio_high={a.clip_ratio_high}",
        f"actor_rollout_ref.actor.use_dynamic_bsz={a.use_dynamic_bsz}",
        f"actor_rollout_ref.actor.ppo_max_token_len_per_gpu={a.ppo_max_token_len_per_gpu}",
        f"actor_rollout_ref.actor.use_kl_loss={a.use_kl_loss}",
        f"actor_rollout_ref.actor.entropy_coeff={a.entropy_coeff}",
        f"actor_rollout_ref.actor.calculate_entropy={a.calculate_entropy}",
        f"actor_rollout_ref.actor.policy_loss.loss_mode={a.loss_mode}",
        f"actor_rollout_ref.actor.loss_agg_mode={a.loss_agg_mode}",

        "actor_rollout_ref.rollout.name=vllm",
        "actor_rollout_ref.rollout.mode=async",
        f"actor_rollout_ref.rollout.n={r.n_generations}",
        f"actor_rollout_ref.rollout.temperature={r.temperature}",
        f"actor_rollout_ref.rollout.top_p={r.top_p}",
        f"actor_rollout_ref.rollout.tensor_model_parallel_size={r.tensor_parallel_size}",
        f"actor_rollout_ref.rollout.gpu_memory_utilization={r.gpu_memory_utilization}",
        # verl leaves this null, so vLLM falls back to the model's full context
        # (40,960 for Qwen3) and sizes its KV cache for sequences we will never
        # generate. At an 8k cap that wastes most of the cache -- fewer
        # concurrent sequences, slower rollout, which is the bottleneck -- and
        # on a small GPU allocation it fails outright: "4.38 GiB KV cache is
        # needed, which is larger than the available KV cache memory (2.54 GiB)".
        f"actor_rollout_ref.rollout.max_model_len="
        f"{cfg.data.max_prompt_tokens + r.max_response_length}",
        "actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True",
        # cupy + pyzmq must be installed or this registration silently no-ops
        # and weight sync fails with "nccl not registered".
        "actor_rollout_ref.rollout.checkpoint_engine.backend=nccl",

        f"reward.custom_reward_function.path={paths.REWARD_PY}",
        f"reward.custom_reward_function.name={reward_entrypoint(cfg)}",
        # The whole reward spec goes via a JSON file rather than one hydra
        # override per parameter: terms are a list of dicts, which does not
        # survive hydra's command-line grammar intact.
        f"+reward.custom_reward_function.reward_kwargs.spec_path={paths.REWARD_SPEC}",
        f"reward.num_workers={cfg.reward.num_workers}",

        f"trainer.nnodes={cfg.resources.train_nodes}",
        f"trainer.n_gpus_per_node={cfg.resources.train_gpus}",
        f"rollout.nnodes={cfg.resources.rollout_nodes}",
        f"rollout.n_gpus_per_node={cfg.resources.rollout_gpus}",
        # verl counts PROMPTS here and consumes ppo_mini_batch_size per
        # optimizer update, so this is `updates` expressed in verl's unit.
        f"rollout.total_rollout_steps={t.updates * a.ppo_mini_batch_size}",

        f"async_training.staleness_threshold={cfg.async_.staleness_threshold}",
        f"async_training.trigger_parameter_sync_step={cfg.async_.trigger_parameter_sync_step}",
        f"async_training.require_batches={cfg.async_.require_batches}",
        f"async_training.partial_rollout={cfg.async_.partial_rollout}",

        'trainer.logger=["console"]',
        "trainer.project_name=illegibility",
        f"trainer.experiment_name={run_name}",
        f"trainer.default_local_dir={paths.run_dir(run_name)}",
        # save_freq is compared against `current_param_version`, not against
        # optimizer updates -- see RunConfig.updates_per_version.
        f"trainer.save_freq="
        f"{t.save_freq // cfg.updates_per_version if t.save_freq > 0 else t.save_freq}",
        # load_contents must match save_contents or an auto-resume looks for
        # optimizer shards that were never written.
        f"actor_rollout_ref.actor.checkpoint.save_contents={save_contents}",
        f"actor_rollout_ref.actor.checkpoint.load_contents={save_contents}",
        # In-loop validation is off: eval runs in a separate container so it
        # cannot slow the trainer.
        "trainer.test_freq=-1",
        "trainer.val_before_train=False",
        "trainer.total_epochs=100",
        f"trainer.resume_mode={t.resume}",
    ]
    if t.dump_rollouts:
        argv.append(f"trainer.rollout_data_dir={paths.rollout_dir(run_name)}")
    # Raw overrides last so they win over anything above.
    argv += list(cfg.verl_overrides)
    return argv


def as_command(argv: list[str]) -> str:
    """Shell-quoted single line, for logging and `--dry-run`."""
    import shlex
    return " \\\n  ".join(shlex.quote(x) for x in argv)
