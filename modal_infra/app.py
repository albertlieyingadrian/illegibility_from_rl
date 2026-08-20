"""The Modal app: images and volumes, shared by training, eval and inference.

One app, three images. Training needs verl + FSDP + vLLM; eval and inference
need only vLLM, so they do not pay for the training image.
"""

import modal

APP_NAME = "illegibility"
app = modal.App(APP_NAME)

# Checkpoints, datasets and rollouts. A fresh volume rather than the old
# `grpo-checkpoints`, so the pre-rewrite runs stay readable and that volume can
# be deleted wholesale when you no longer want them.
checkpoints = modal.Volume.from_name("illegibility", create_if_missing=True)
# Reused: it already holds the Qwen3 weights.
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)

VOLUMES = {"/checkpoints": checkpoints, "/hf-cache": hf_cache}

# Qwen3-MoE breaks HF non-reentrant gradient checkpointing (pytorch#171355):
# transformers 4.57's expert loop iterates over `expert_hit.nonzero()`, so the
# recomputed forward can save a different number of tensors than the original
# -> CheckpointError on the first backward. (Reentrant checkpointing instead
# desyncs FSDP2 collectives into an NCCL watchdog hang; activation-offload hits
# a view+inplace autograd error. Tested 2026-08-07.) Restoring the static loop
# over all experts makes the checkpointed graph deterministic.
#
# Applied unconditionally but non-fatally: it only rewrites the qwen3_moe
# module, which a dense model never imports, so it is a no-op for Qwen3-1.7B
# and there if we ever train an MoE.
_MOE_PATCH = r'''
import glob
hits = glob.glob("/usr/local/lib/python3*/dist-packages/transformers/models/qwen3_moe/modeling_qwen3_moe.py")
old = """        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx in expert_hit:
            expert_layer = self.experts[expert_idx]
            idx, top_x = torch.where(expert_mask[expert_idx].squeeze(0))
"""
new = """        for expert_idx in range(self.num_experts):
            expert_layer = self.experts[expert_idx]
            idx, top_x = torch.where(expert_mask[expert_idx])
"""
for p in hits:
    s = open(p).read()
    if old in s:
        open(p, "w").write(s.replace(old, new))
        print("patched Qwen3MoE expert loop to static iteration")
    else:
        print("Qwen3MoE expert loop not found (transformers changed?) - skipping")
if not hits:
    print("no qwen3_moe module - skipping MoE patch")
'''

_B64_MOE_PATCH = __import__("base64").b64encode(_MOE_PATCH.encode()).decode()

TRAIN_IMAGE = (
    # verl's official vLLM image: torch / vllm / flash-attn / ray preinstalled.
    modal.Image.from_registry("verlai/verl:vllm017.latest")
    .run_commands("pip install --no-deps verl==0.8.0")
    # cupy + pyzmq back verl's NCCL checkpoint engine (weight sync). Its
    # registration silently no-ops on ImportError, giving "nccl not registered".
    .pip_install("math-verify==0.9.0", "cupy-cuda12x", "pyzmq", "pydantic>=2", "pyyaml")
    # NB: do NOT set PYTORCH_ALLOC_CONF=expandable_segments -- vLLM's sleep-mode
    # memory pool asserts against it (pytorch#147851).
    .env({"HF_HOME": "/hf-cache", "VLLM_USE_V1": "1"})
    # run_commands lines become Dockerfile RUN lines, so this must be one line.
    .run_commands(f"echo {_B64_MOE_PATCH} | base64 -d | python3")
    .add_local_python_source("modal_infra")
)

# Eval and inference: vLLM only, plus verl for its FSDP checkpoint merger.
INFER_IMAGE = (
    modal.Image.from_registry("verlai/verl:vllm017.latest")
    .run_commands("pip install --no-deps verl==0.8.0")
    .pip_install("pydantic>=2", "pyyaml")
    .env({"HF_HOME": "/hf-cache", "VLLM_USE_V1": "1"})
    .add_local_python_source("modal_infra")
)
