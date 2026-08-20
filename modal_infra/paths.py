"""Container-side paths on the Modal volumes. One place, so training, eval and
inference cannot disagree about where a run's artifacts live."""

HF_CACHE = "/hf-cache"
VOLUME = "/checkpoints"

RUNS = f"{VOLUME}/runs"          # {VOLUME}/runs/<run_name>/...
DATASETS = f"{VOLUME}/datasets"  # {VOLUME}/datasets/<name>-<sha8>/train.parquet

# Written into the training image.
REWARD_PY = "/root/reward_impl.py"
REWARD_SPEC = "/root/reward_spec.json"


def run_dir(run_name: str) -> str:
    return f"{RUNS}/{run_name}"


def rollout_dir(run_name: str) -> str:
    return f"{RUNS}/{run_name}/rollouts"


def checkpoint_dir(run_name: str, step: int) -> str:
    """verl's FSDP shard directory for one saved step."""
    return f"{RUNS}/{run_name}/global_step_{step}/actor"


def merged_dir(run_name: str, step: int) -> str:
    """HF-format weights merged from the FSDP shards, cached on the volume so
    repeated evals / inference on one checkpoint merge only once."""
    return f"{RUNS}/{run_name}/hf/step_{step}"


def eval_dir(run_name: str) -> str:
    return f"{RUNS}/{run_name}/eval"
