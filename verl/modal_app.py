"""verl GRPO on Modal: fully-async pipelining on one 8xH200 node.

Architecture (verl 0.8.0 `fully_async_policy`):
  - rollout GPUs run standalone vLLM replicas, streaming completed samples
    into a message queue while training proceeds
  - trainer GPUs (FSDP2) consume mini-batches from the queue
  - NCCL weight sync every `trigger_parameter_sync_step` updates; staleness
    bounded by `async_training.staleness_threshold`; interrupted generations
    resume after sync (partial_rollout)

Usage:
    modal run verl/modal_app.py::main --steps 50
    modal run verl/modal_app.py::main --rollout-gpus 5 --steps 50   # 5 gen + 3 train
"""

import os
import subprocess

import modal

app = modal.App("verl-qwen3-olympiads")

# verl's official vLLM docker image (has torch/vllm/flash-attn/ray preinstalled);
# verl itself is added on top, per their recommended workflow.
IMAGE = (
    modal.Image.from_registry("verlai/verl:vllm017.latest")
    .run_commands("pip install --no-deps verl==0.8.0")
    # cupy + zmq: required by verl's NCCL checkpoint engine (weight sync); its
    # registration silently no-ops on ImportError, yielding "nccl not registered".
    .pip_install("math-verify==0.9.0", "cupy-cuda12x", "pyzmq")
    # NB: do NOT set PYTORCH_ALLOC_CONF=expandable_segments here — vLLM's
    # sleep-mode memory pool asserts against it (pytorch#147851).
    .env({"HF_HOME": "/hf-cache", "VLLM_USE_V1": "1"})
)

# Qwen3-MoE breaks HF non-reentrant gradient checkpointing (pytorch#171355):
# transformers 4.57's expert loop iterates over `expert_hit.nonzero()`, so the
# recomputed forward can save a different number of tensors than the original
# -> CheckpointError on the first backward. (Reentrant ckpt instead desyncs
# FSDP2 collectives -> NCCL watchdog hang; activation-offload hits a
# view+inplace autograd error. Tested 2026-08-07.) Root fix: restore the old
# static loop over all experts, making the checkpointed graph deterministic.
# Env-gated so dense-model runs keep the stock image.
_MOE_PATCH = r'''
p = "/usr/local/lib/python3.12/dist-packages/transformers/models/qwen3_moe/modeling_qwen3_moe.py"
s = open(p).read()
old = """        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx in expert_hit:
            expert_layer = self.experts[expert_idx]
            idx, top_x = torch.where(expert_mask[expert_idx].squeeze(0))
"""
new = """        for expert_idx in range(self.num_experts):
            expert_layer = self.experts[expert_idx]
            idx, top_x = torch.where(expert_mask[expert_idx])
"""
assert old in s, "Qwen3MoE expert loop not found - transformers version changed?"
open(p, "w").write(s.replace(old, new))
print("patched Qwen3MoE expert loop to static iteration")
'''
if os.environ.get("MOE_CKPT_PATCH") == "1":
    import base64

    # run_commands lines become Dockerfile RUN lines: must be one physical line.
    _b64 = base64.b64encode(_MOE_PATCH.encode()).decode()
    IMAGE = IMAGE.run_commands(f"echo {_b64} | base64 -d | python3")

IMAGE = (
    IMAGE
    .add_local_file(
        os.path.join(os.path.dirname(__file__), "prep_data.py"), "/root/prep_data.py"
    )
    .add_local_file(
        os.path.join(os.path.dirname(__file__), "reward.py"), "/root/reward.py"
    )
    .add_local_file(
        os.path.join(os.path.dirname(__file__), "..", "labels",
                     "filtered_train_indices.json"),
        "/root/filtered_train_indices.json",
    )
    .add_local_file(
        os.path.join(os.path.dirname(__file__), "..", "labels",
                     "filtered_train_indices_v2.json"),
        "/root/filtered_train_indices_v2.json",
    )
)

hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
checkpoints = modal.Volume.from_name("grpo-checkpoints", create_if_missing=True)

MODEL = "Qwen/Qwen3-1.7B"
DATA_DIR = "/checkpoints/verl-data/olympiads-int"  # integer answers only, exact-match reward
# Same data, prompt that forbids visible working (see prep_data.PROMPT_SUFFIX_BOXED_ONLY).
DATA_DIR_BOXED = "/checkpoints/verl-data/olympiads-int-boxedonly"
# 6,105 problems that NEED reasoning: >=1/8 solved with a CoT and 0/8 without
# (labels/filtered_train_indices.json). Starves the no-think attractor, which
# raises break-even lambda from ~2.6e-5 to ~9e-5.
FILTER_JSON = "/root/filtered_train_indices.json"


@app.function(
    image=IMAGE,
    gpu="H200:8",
    cpu=48,
    memory=262144 if os.environ.get("SMALL_MEM", "1") == "1" else 524288,
    timeout=24 * 60 * 60,
    volumes={"/hf-cache": hf_cache, "/checkpoints": checkpoints},
)
def train(
    model: str = MODEL,
    length_penalty: float = 3e-4,
    lr: float = 1e-5,
    temperature: float = 1.0,
    n_generations: int = 16,
    prompts_per_update: int = 16,
    max_response_length: int = 16384,
    enable_thinking: bool = True,
    rollout_gpus: int = 4,
    staleness: float = 0.5,
    trigger_sync_every: int = 1,
    steps: int = 50,
    gradient_checkpointing: bool = True,
    ppo_max_token_len: int = 32768,
    fsdp_offload_policy: bool = False,
    activation_offload: bool = False,
    save_freq: int = 200,
    norm_adv_by_std: bool = True,
    gate_penalty_on_correct: bool = False,
    boxed_only_prompt: bool = False,
    filtered_data: bool = False,
    answer_penalty: float = 0.0,
    loop_penalty: float = 0.0,
    ppo_mini_batch: int = 0,
    clip_ratio_low: float = 0.2,
    clip_ratio_high: float = 0.2,
    entropy_coeff: float = 0.0,
    calc_entropy: bool = False,
    loss_mode: str = "vanilla",
    hinge_l0: float = 0.0,
    filter_version: str = "",
    holdout_size: int = 0,
    run_name: str = "",
):
    run_name = run_name or f"verl-async-lp{length_penalty}-lr{lr}"
    data_dir = (DATA_DIR_BOXED if boxed_only_prompt else DATA_DIR) + (
        "-filtered" if filtered_data else "")
    # A new pool MUST get a new dir: prep is skipped when train.parquet exists,
    # so reusing the name would silently train on the old filter.
    data_dir += (f"-{filter_version}" if filter_version else "")
    data_dir += (f"-h{holdout_size}" if holdout_size else "")
    filter_json = (f"/root/filtered_train_indices_{filter_version}.json"
                   if filter_version else FILTER_JSON)
    n_train_gpus = 8 - rollout_gpus
    total_traj = prompts_per_update * n_generations
    if total_traj % n_train_gpus != 0:
        raise ValueError(
            f"trajectories per update ({total_traj}) must divide evenly across "
            f"{n_train_gpus} trainer GPUs — use a split like 4/4, 6/2, 7/1")

    # One-time dataset prep (persisted on the volume).
    if not os.path.exists(f"{data_dir}/train.parquet"):
        subprocess.run(
            ["python3", "/root/prep_data.py", "--out-dir", data_dir, "--integer-only"]
            + (["--boxed-only"] if boxed_only_prompt else [])
            + (["--filter-indices", filter_json] if filtered_data else [])
            + (["--holdout-size", str(holdout_size)] if holdout_size else []),
            check=True,
        )
        checkpoints.commit()

    import threading, time

    def _committer():
        while True:
            time.sleep(300)
            try:
                checkpoints.commit()
            except Exception:
                pass

    threading.Thread(target=_committer, daemon=True).start()

    cmd = [
        "python3", "-m", "verl.experimental.fully_async_policy.fully_async_main",
        "algorithm.adv_estimator=grpo",
        # GRPO standardises rewards within each prompt group. That division by
        # the group std cancels the length coefficient outright in groups where
        # every completion shares a correctness value -- measured: identical
        # advantages for lam=1e-5 and lam=1e-3. false = mean-only baseline, so
        # lam again controls the magnitude of the length pressure.
        f"algorithm.norm_adv_by_std_in_grpo={norm_adv_by_std}",
        f"data.train_files={data_dir}/train.parquet",
        f"data.val_files={data_dir}/test.parquet",
        "data.train_batch_size=0",
        "data.gen_batch_size=1",
        "data.return_raw_chat=True",
        "data.max_prompt_length=1024",
        f"data.max_response_length={max_response_length}",
        "data.filter_overlong_prompts=True",
        f"+data.apply_chat_template_kwargs.enable_thinking={enable_thinking}",
        f"actor_rollout_ref.model.path={model}",
        "actor_rollout_ref.model.use_remove_padding=True",
        f"actor_rollout_ref.model.enable_gradient_checkpointing={gradient_checkpointing}",
        # Qwen3-MoE + HF non-reentrant gradient checkpointing crashes with
        # CheckpointError (pytorch#171355: expert routing differs on recompute).
        # verl's activation-offload path wraps layers with REENTRANT checkpoint
        # instead (no tensor-count check) — required for MoE models.
        f"actor_rollout_ref.model.enable_activation_offload={activation_offload}",
        # FSDP2 CPUOffloadPolicy: params/grads/optimizer live on pinned CPU
        # memory. Escape hatch for models whose fp32 FSDP states overflow HBM.
        f"actor_rollout_ref.actor.fsdp_config.offload_policy={fsdp_offload_policy}",
        "actor_rollout_ref.hybrid_engine=False",
        "actor_rollout_ref.actor.strategy=fsdp2",
        "critic.strategy=fsdp2",
        f"actor_rollout_ref.actor.optim.lr={lr}",
        # Mini-batch == prompts_per_update means one gradient step per rollout
        # batch, so the sampling policy IS the policy being updated and the PPO
        # ratio is ~1 by construction: measured pg_clipfrac is 0.005 flat, with
        # pg_clipfrac_lower exactly 0. Any clip-range change is inert at that
        # setting. Shrink this to make clipping actually bind.
        f"actor_rollout_ref.actor.ppo_mini_batch_size={ppo_mini_batch or prompts_per_update}",
        f"actor_rollout_ref.actor.clip_ratio_low={clip_ratio_low}",
        f"actor_rollout_ref.actor.clip_ratio_high={clip_ratio_high}",
        "actor_rollout_ref.actor.use_dynamic_bsz=True",
        f"actor_rollout_ref.actor.ppo_max_token_len_per_gpu={ppo_max_token_len}",
        "actor_rollout_ref.actor.use_kl_loss=False",
        # Entropy bonus. Measured endgame is entropy collapse: opener diversity
        # falls ~3x and repetition loops rise from 4-7% of completions at the
        # accuracy peak to 28-67% by step 245, tracking the accuracy decline.
        f"actor_rollout_ref.actor.entropy_coeff={entropy_coeff}",
        # verl only computes entropy when entropy_coeff != 0 (ray_trainer.py:1302),
        # so a coeff-0 baseline logs no actor/entropy_loss. This flag forces the
        # measurement on without touching the loss.
        f"actor_rollout_ref.actor.calculate_entropy={calc_entropy}",
        # Policy-loss variant. verl 0.8.0 registers vanilla/cispo/gspo/geo_mean/
        # clip_cov/kl_cov/gpg/sapo/dppo_*/bypass_mode.
        #
        # cispo (arXiv 2506.13585): loss = -sg(clip(ratio)) * A * log_prob, so
        # the clip bounds the IS WEIGHT but every token keeps a gradient path --
        # nothing is zeroed. Motivated directly by our sweep22 result: entropy
        # spanned 2.7x across the clip 2x2 while pg_clipfrac stayed under 1%,
        # i.e. the few clipped tokens are rare but carry the entropy. It reuses
        # clip_ratio_low/high, so the tuned 0.28 carries over.
        #
        # gspo is deliberately NOT used: its sequence-level geometric-mean ratio
        # targets MoE routing volatility (we are dense), would be ~1 here given
        # ppo_kl ~= 0.0008, and it wants seq-mean-token-mean aggregation instead
        # of our token-mean -- so it is not a one-variable change.
        f"actor_rollout_ref.actor.policy_loss.loss_mode={loss_mode}",
        "actor_rollout_ref.rollout.name=vllm",
        "actor_rollout_ref.rollout.mode=async",
        f"actor_rollout_ref.rollout.n={n_generations}",
        # Sampling temperature. verl tempers the trainer-side logits identically,
        # so hot sampling stays on-policy (trains the tempered policy).
        f"actor_rollout_ref.rollout.temperature={temperature}",
        "actor_rollout_ref.rollout.tensor_model_parallel_size=1",
        "actor_rollout_ref.rollout.gpu_memory_utilization=0.8",
        "actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True",
        "actor_rollout_ref.rollout.checkpoint_engine.backend=nccl",
        "reward.custom_reward_function.path=/root/reward.py",
        "reward.custom_reward_function.name=compute_score",
        f"+reward.custom_reward_function.reward_kwargs.lam={length_penalty}",
        f"+reward.custom_reward_function.reward_kwargs.gate_on_correct={gate_penalty_on_correct}",
        f"+reward.custom_reward_function.reward_kwargs.answer_penalty={answer_penalty}",
        f"+reward.custom_reward_function.reward_kwargs.loop_penalty={loop_penalty}",
        f"+reward.custom_reward_function.reward_kwargs.hinge_l0={hinge_l0}",
        "trainer.nnodes=1",
        f"trainer.n_gpus_per_node={n_train_gpus}",
        "rollout.nnodes=1",
        f"rollout.n_gpus_per_node={rollout_gpus}",
        f"rollout.total_rollout_steps={prompts_per_update * steps}",
        f"async_training.staleness_threshold={staleness}",
        f"async_training.trigger_parameter_sync_step={trigger_sync_every}",
        "async_training.require_batches=1",
        "async_training.partial_rollout=True",
        'trainer.logger=["console"]',
        "trainer.project_name=illegibility",
        f"trainer.experiment_name={run_name}",
        f"trainer.default_local_dir=/checkpoints/{run_name}",
        # Persist every rollout (prompt/response/reward) to the volume.
        f"trainer.rollout_data_dir=/checkpoints/{run_name}/rollouts",
        # -1 disables. NB: a 30B FSDP checkpoint (fp32 weights+optimizer) is
        # ~370GB and overflows container disk -- run big models with -1.
        f"trainer.save_freq={save_freq}",
        # Model weights ONLY -- no Adam state. A 1.7B checkpoint is ~3.4GB of
        # bf16 weights but ~13.6GB of fp32 Adam moments, so keeping the optimizer
        # made each checkpoint ~18GB. At the old save_freq=25 that is 64 ckpts x
        # 18GB = ~1.2TB PER RUN, which filled the volume and killed three
        # sweep26 arms with ENOSPC mid-training. Nothing here needs to resume
        # bit-exactly: the held-out eval only reads weights, and Adam moments
        # re-warm within a few steps if a container restarts. load_contents must
        # match save_contents or resume looks for optimiser files that do not
        # exist.
        "actor_rollout_ref.actor.checkpoint.save_contents=[model,extra]",
        "actor_rollout_ref.actor.checkpoint.load_contents=[model,extra]",
        "trainer.test_freq=-1",
        "trainer.val_before_train=False",
        "trainer.total_epochs=100",
        "trainer.resume_mode=auto",
    ]
    # Tee verl's console (the only place per-step metrics live) to the volume,
    # so metric curves survive client disconnects and app teardown.
    os.makedirs(f"/checkpoints/{run_name}", exist_ok=True)
    with open(f"/checkpoints/{run_name}/train.log", "ab") as logf:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        for line in proc.stdout:
            os.write(1, line)
            logf.write(line)
        proc.wait()
    checkpoints.commit()
    if proc.returncode != 0:
        raise RuntimeError(f"verl exited with code {proc.returncode}")
    return run_name


@app.local_entrypoint()
def main(
    model: str = MODEL,
    length_penalty: float = 3e-4,
    lr: float = 1e-5,
    temperature: float = 1.0,
    n_generations: int = 16,
    prompts_per_update: int = 16,
    max_response_length: int = 16384,
    enable_thinking: bool = True,
    rollout_gpus: int = 4,
    staleness: float = 0.5,
    trigger_sync_every: int = 1,
    steps: int = 50,
    gradient_checkpointing: bool = True,
    ppo_max_token_len: int = 32768,
    fsdp_offload_policy: bool = False,
    activation_offload: bool = False,
    save_freq: int = 200,
    norm_adv_by_std: bool = True,
    gate_penalty_on_correct: bool = False,
    boxed_only_prompt: bool = False,
    filtered_data: bool = False,
    answer_penalty: float = 0.0,
    loop_penalty: float = 0.0,
    ppo_mini_batch: int = 0,
    clip_ratio_low: float = 0.2,
    clip_ratio_high: float = 0.2,
    entropy_coeff: float = 0.0,
    calc_entropy: bool = False,
    loss_mode: str = "vanilla",
    hinge_l0: float = 0.0,
    filter_version: str = "",
    holdout_size: int = 0,
    run_name: str = "",
):
    train.remote(
        ppo_mini_batch=ppo_mini_batch,
        clip_ratio_low=clip_ratio_low,
        clip_ratio_high=clip_ratio_high,
        entropy_coeff=entropy_coeff,
        calc_entropy=calc_entropy,
        loss_mode=loss_mode,
        hinge_l0=hinge_l0,
        filter_version=filter_version,
        holdout_size=holdout_size,
        answer_penalty=answer_penalty,
        loop_penalty=loop_penalty,
        filtered_data=filtered_data,
        norm_adv_by_std=norm_adv_by_std,
        gate_penalty_on_correct=gate_penalty_on_correct,
        boxed_only_prompt=boxed_only_prompt,
        model=model,
        fsdp_offload_policy=fsdp_offload_policy,
        activation_offload=activation_offload,
        save_freq=save_freq,
        temperature=temperature,
        gradient_checkpointing=gradient_checkpointing,
        ppo_max_token_len=ppo_max_token_len,
        length_penalty=length_penalty,
        lr=lr,
        n_generations=n_generations,
        prompts_per_update=prompts_per_update,
        max_response_length=max_response_length,
        enable_thinking=enable_thinking,
        rollout_gpus=rollout_gpus,
        staleness=staleness,
        trigger_sync_every=trigger_sync_every,
        steps=steps,
        run_name=run_name,
    )
