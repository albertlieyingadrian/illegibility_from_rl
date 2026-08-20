"""Reward functions for GRPO on Metaskepsis/Olympiads.

TRL calls each reward function as
    reward_func(prompts=..., completions=..., completion_ids=..., **extra_cols)
where every extra dataset column (e.g. `answer`) arrives as a kwarg holding one
value per completion. Each function returns one float per completion.

To add your own reward: write a function with the same signature, add it to
`reward_funcs` in train_grpo.py with a matching entry in `reward_weights`.
"""

import json
import os

from math_verify import LatexExtractionConfig, parse, verify


def _persist_rollouts(prompts, completions, answer, rewards, completion_ids, trainer_state):
    """Append this batch's rollouts to jsonl (one file per DDP rank)."""
    rollout_dir = os.environ.get("ROLLOUT_DIR")
    if not rollout_dir:
        return
    os.makedirs(rollout_dir, exist_ok=True)
    step = trainer_state.global_step if trainer_state is not None else -1
    path = os.path.join(rollout_dir, f"rank{os.environ.get('RANK', '0')}.jsonl")
    with open(path, "a") as f:
        for p, c, a, r, ids in zip(prompts, completions, answer, rewards, completion_ids):
            f.write(json.dumps({
                "step": step,
                "prompt": p[-1]["content"] if isinstance(p, list) else p,
                "completion": _completion_text(c),
                "answer": a,
                "correctness_reward": r,
                "completion_tokens": len(ids),
            }) + "\n")


def _completion_text(completion) -> str:
    # Conversational datasets give completions as [{"role": ..., "content": ...}].
    if isinstance(completion, list):
        return completion[-1]["content"]
    return completion


def _verify_one(args) -> float:
    text, gold = args
    try:
        gold_parsed = parse(f"${gold}$", extraction_config=[LatexExtractionConfig()])
        pred_parsed = parse(text)
        return 1.0 if verify(gold_parsed, pred_parsed) else 0.0
    except Exception:
        return 0.0


_POOL = None


def correctness_reward(prompts, completions, completion_ids, answer, **kwargs) -> list[float]:
    """1.0 if the final answer matches the dataset's `answer` column, else 0.0.

    math_verify's sympy parsing costs 10-50ms per completion; run it in a
    process pool so a full batch takes ~1s instead of many seconds serial.
    """
    global _POOL
    if _POOL is None:
        from concurrent.futures import ProcessPoolExecutor
        _POOL = ProcessPoolExecutor(max_workers=16)
    pairs = [(_completion_text(c), g) for c, g in zip(completions, answer)]
    try:
        rewards = list(_POOL.map(_verify_one, pairs, chunksize=8))
    except Exception:  # e.g. worker crash: fall back to serial
        rewards = [_verify_one(p) for p in pairs]
    try:
        _persist_rollouts(prompts, completions, answer, rewards, completion_ids,
                          kwargs.get("trainer_state"))
    except Exception as e:  # persistence must never kill a training step
        print(f"rollout persistence failed: {e}", flush=True)
    return rewards


def length_reward(completions, completion_ids, **kwargs) -> list[float]:
    """Raw negative token count. With reward_weights=[1.0, lam] the total
    reward is exactly: correctness - lam * num_tokens."""
    return [-float(len(ids)) for ids in completion_ids]
