"""Modal app for fast GRPO on Qwen3-1.7B with TRL.

Layout: one container with 2 GPUs.
  - GPU 0: `trl vllm-serve` (vLLM inference server, generates rollouts)
  - GPU 1: GRPOTrainer doing full-weight training

After every optimizer step the trainer pushes updated weights to the vLLM
server over NCCL (localhost, same node), so sync takes well under a second
for a 1.7B model.

Usage:
    modal run grpo/modal_app.py::main                 # defaults (1 vLLM GPU + 1 train GPU)
    modal run grpo/modal_app.py::main --length-penalty 0.2 --temperature 1.1
    INFERENCE_GPUS=3 modal run grpo/modal_app.py::main  # 3 vLLM DP replicas + 1 train GPU
    modal run grpo/modal_app.py::sweep                # parallel length-penalty sweep
"""

import os
import subprocess
import time

import modal

app = modal.App("grpo-qwen3-olympiads")

IMAGE = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12"
    )
    .apt_install("git")
    # trl's [vllm] extra pins a compatible vllm (<=0.25.1), which pins torch.
    .pip_install(
        "trl[vllm]==1.9.2", "math-verify==0.9.0", "datasets", "wandb",
        "liger-kernel",  # chunked GRPO loss: avoids materializing full logits
    )
    .env({"HF_HOME": "/hf-cache"})
    .add_local_file(
        os.path.join(os.path.dirname(__file__), "train_grpo.py"),
        "/root/train_grpo.py",
    )
    .add_local_file(
        os.path.join(os.path.dirname(__file__), "rewards.py"),
        "/root/rewards.py",
    )
)

hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
checkpoints = modal.Volume.from_name("grpo-checkpoints", create_if_missing=True)

MODEL = "Qwen/Qwen3-1.7B"
VLLM_PORT = 8000

# Number of GPUs running vLLM data-parallel replicas (plus 1 more for training).
# GPU count must be fixed at function-definition time, so this is an env var:
#   INFERENCE_GPUS=3 TRAINER_GPUS=2 modal run grpo/modal_app.py::main ...
INFERENCE_GPUS = int(os.environ.get("INFERENCE_GPUS", "1"))
TRAINER_GPUS = int(os.environ.get("TRAINER_GPUS", "1"))
N_GPUS = INFERENCE_GPUS + TRAINER_GPUS


@app.function(
    image=IMAGE,
    gpu=f"H200:{N_GPUS}",
    cpu=8 + 6 * N_GPUS,
    memory=32768 + 16384 * N_GPUS,
    timeout=24 * 60 * 60,
    volumes={"/hf-cache": hf_cache, "/checkpoints": checkpoints},
    # For wandb logging: create the secret, uncomment, and pass --report-to wandb.
    # secrets=[modal.Secret.from_name("wandb")],
)
def train(
    length_penalty: float = 0.0,
    temperature: float = 1.0,
    top_p: float = 1.0,
    lr: float = 1e-6,
    num_generations: int = 16,
    prompts_per_step: int = 16,
    micro_batch_size: int = 32,
    max_completion_length: int = 2048,
    max_steps: int = 300,
    enable_thinking: bool = False,
    gradient_checkpointing: bool = True,
    inference_gpus: int = 1,
    speculative_config: str = "",
    optim_steps_per_generation: int = 1,
    profile: bool = False,
    kv_cache_dtype: str = "auto",
    tis_mode: str = "sequence_mask",
    run_name: str = "",
    report_to: str = "none",
):
    """Run one GRPO training job: vLLM TP on GPUs [0, inference_gpus),
    DDP trainer on the rest.

    speculative_config: vLLM speculative-decoding JSON, e.g.
      '{"method": "ngram", "num_speculative_tokens": 5, "prompt_lookup_max": 4, "prompt_lookup_min": 2}'
    Speeds up per-sequence decode (the serial tail) 2-4x on predictable CoT text.
    """
    run_name = run_name or f"lp{length_penalty}_t{temperature}_lr{lr}"
    output_dir = f"/checkpoints/{run_name}"

    # Env vars don't survive into the container (Modal re-imports this module
    # there), so the split arrives as a function argument; sanity-check it
    # against the GPUs actually attached.
    n_gpus = len(
        subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True)
        .stdout.strip().splitlines()
    )
    n_infer = inference_gpus
    n_train = n_gpus - n_infer
    if n_train < 1:
        raise ValueError(f"{n_gpus} GPUs attached but inference_gpus={n_infer}")
    print(f"{n_gpus} GPUs: vLLM TP={n_infer} + {n_train} trainer GPU(s)", flush=True)

    # --- 1. vLLM inference server on GPU 0 -------------------------------
    server = subprocess.Popen(
        [
            "trl", "vllm-serve",
            "--model", MODEL,
            "--port", str(VLLM_PORT),
            "--gpu_memory_utilization", "0.9",
            "--max_model_len", str(max_completion_length + 2048),
            # Tensor parallelism, not data parallelism: vLLM rejects offline DP
            # for dense models, and TP additionally pools KV cache across GPUs,
            # which is the binding constraint at long completion lengths.
            "--tensor_parallel_size", str(n_infer),
            "--kv_cache_dtype", kv_cache_dtype,
        ]
        + (["--speculative_config", speculative_config] if speculative_config else []),
        env=os.environ
        | {"CUDA_VISIBLE_DEVICES": ",".join(str(i) for i in range(n_infer))},
    )

    # Wait for the server to come up (first run also downloads weights).
    import urllib.request

    deadline = time.time() + 30 * 60
    while True:
        if server.poll() is not None:
            raise RuntimeError(f"vLLM server died with code {server.returncode}")
        try:
            urllib.request.urlopen(
                f"http://127.0.0.1:{VLLM_PORT}/health/", timeout=2
            )
            break
        except Exception:
            if time.time() > deadline:
                server.kill()
                raise TimeoutError("vLLM server never became healthy")
            time.sleep(3)
    print("vLLM server is up", flush=True)
    hf_cache.commit()  # persist downloaded model weights for future runs

    # Commit volumes every 5 min so a preemption loses minutes, not hours;
    # combined with resume_from_checkpoint this makes long runs preemption-safe.
    import threading

    def _committer():
        while True:
            time.sleep(300)
            try:
                checkpoints.commit()
            except Exception:
                pass

    threading.Thread(target=_committer, daemon=True).start()

    # --- 2. GRPO trainer on the remaining GPUs ---------------------------
    if n_train == 1:
        launcher = ["python"]
        # Plain (non-torchrun) launch leaves Accelerate's device as bare
        # "cuda", which fails an index-equality assert in vLLM's NCCL
        # communicator during weight-sync init. Force an indexed device.
        launch_env = {"ACCELERATE_TORCH_DEVICE": "cuda:0"}
    else:
        launcher = [
            "accelerate", "launch",
            "--num_processes", str(n_train),
            "--num_machines", "1",
            "--mixed_precision", "no",
            "--dynamo_backend", "no",
        ]
        launch_env = {}
    cmd = launcher + [
        "/root/train_grpo.py",
        "--model", MODEL,
        "--vllm-port", str(VLLM_PORT),
        "--length-penalty", str(length_penalty),
        "--temperature", str(temperature),
        "--top-p", str(top_p),
        "--lr", str(lr),
        "--num-generations", str(num_generations),
        "--prompts-per-step", str(prompts_per_step),
        "--micro-batch-size", str(micro_batch_size),
        "--max-completion-length", str(max_completion_length),
        "--max-steps", str(max_steps),
        "--optim-steps-per-generation", str(optim_steps_per_generation),
        "--tis-mode", tis_mode,
        "--output-dir", output_dir,
        "--run-name", run_name,
        "--report-to", report_to,
    ]
    if enable_thinking:
        cmd.append("--enable-thinking")
    if not gradient_checkpointing:
        cmd.append("--no-gradient-checkpointing")
    if profile:
        cmd.append("--profile")
    trainer = subprocess.run(
        cmd,
        env=os.environ
        | launch_env
        | {
            "CUDA_VISIBLE_DEVICES": ",".join(str(i) for i in range(n_infer, n_gpus)),
            # Long variable-length sequences fragment the allocator badly.
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        },
    )

    server.terminate()
    checkpoints.commit()
    if trainer.returncode != 0:
        raise RuntimeError(f"training exited with code {trainer.returncode}")
    return run_name


@app.local_entrypoint()
def main(
    length_penalty: float = 0.0,
    temperature: float = 1.0,
    top_p: float = 1.0,
    lr: float = 1e-6,
    num_generations: int = 16,
    prompts_per_step: int = 16,
    micro_batch_size: int = 32,
    max_completion_length: int = 2048,
    max_steps: int = 300,
    enable_thinking: bool = False,
    gradient_checkpointing: bool = True,
    speculative_config: str = "",
    optim_steps_per_generation: int = 1,
    profile: bool = False,
    kv_cache_dtype: str = "auto",
    tis_mode: str = "sequence_mask",
    run_name: str = "",
    report_to: str = "none",
):
    train.remote(
        profile=profile,
        kv_cache_dtype=kv_cache_dtype,
        tis_mode=tis_mode,
        inference_gpus=INFERENCE_GPUS,
        gradient_checkpointing=gradient_checkpointing,
        speculative_config=speculative_config,
        optim_steps_per_generation=optim_steps_per_generation,
        length_penalty=length_penalty,
        temperature=temperature,
        top_p=top_p,
        lr=lr,
        num_generations=num_generations,
        prompts_per_step=prompts_per_step,
        micro_batch_size=micro_batch_size,
        max_completion_length=max_completion_length,
        max_steps=max_steps,
        enable_thinking=enable_thinking,
        run_name=run_name,
        report_to=report_to,
    )


@app.local_entrypoint()
def sweep(temperature: float = 1.0, max_steps: int = 300):
    """Sweep length-penalty strength: one 2-GPU container per value, in parallel."""
    penalties = [0.0, 0.05, 0.1, 0.2, 0.5]
    calls = [
        train.spawn(
            length_penalty=lp,
            temperature=temperature,
            max_steps=max_steps,
            inference_gpus=INFERENCE_GPUS,
            run_name=f"sweep_lp{lp}_t{temperature}",
        )
        for lp in penalties
    ]
    for lp, call in zip(penalties, calls):
        print(f"length_penalty={lp}: finished run {call.get()}")
