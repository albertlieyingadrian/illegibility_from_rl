"""Held-out eval, out of band.

Its own Modal function, its own GPU, its own vLLM. It only READS the checkpoint
volume, so it never pauses, slows or shares memory with the trainer. The
training container spawns it as checkpoints appear and never waits on it.

Why this matters: every accuracy number this project produced before the
rewrite came from TRAINING rollouts. At 1,600 updates that is ~1 epoch and
roughly honest; at 10,000 it is 6.6 epochs and measures memorisation. For long
runs a held-out set is the only trustworthy signal.

Two rules the metrics here encode, both learned the hard way:

  RAW accuracy is primary. `cond_acc` (accuracy given not truncated) conditions
  on a population that GROWS as truncation falls, absorbing exactly the long,
  hard problems that used to truncate, so it drops while the model improves.
  It is reported alongside `trunc` and is only comparable at equal truncation.

  The eval set must be distribution-matched to the training pool, or its
  absolute numbers mean nothing next to training rollouts (measured mismatch:
  0.39-0.44 held out against 0.59-0.76 on training rollouts at the same step,
  purely because the old test split was taken before the difficulty filter).
"""

from __future__ import annotations

import json
import os

from . import checkpoints as ckpt
from . import paths, rewards, verl_args
from .app import INFER_IMAGE, VOLUMES, app, checkpoints as ckpt_volume
from .config import RunConfig


def _summarise(records: list[dict], run_name: str, step: int,
               cfg: RunConfig, eval_set: str) -> dict:
    n = len(records)
    n_trunc = sum(r["truncated"] for r in records)
    kept = [r for r in records if not r["truncated"]]
    return {
        "run": run_name,
        "step": step,
        "n": n,
        "n_prompts": len({r["prompt_index"] for r in records}),
        "n_samples": cfg.eval.n_samples,
        "temperature": cfg.eval.temperature,
        "max_tokens": cfg.eval.max_tokens,
        # PRIMARY. Truncated counts as wrong, which is what the reward does.
        "acc": sum(r["correct"] for r in records) / n,
        # Comparable to another window ONLY at the same truncation rate.
        # null, not NaN, when everything truncated: `json.dump` happily writes
        # a bare NaN, which is a Python-ism that strict JSON parsers (jq, JS,
        # Go) reject outright -- observed on the first real eval summary.
        "cond_acc": (sum(r["correct"] for r in kept) / len(kept)) if kept else None,
        "trunc": n_trunc / n,
        "mean_tokens": sum(r["n_tokens"] for r in records) / n,
        "mean_think_tokens": sum(r["think_tokens"] for r in records) / n,
        "mean_answer_tokens": sum(r["answer_tokens"] for r in records) / n,
        "mean_reward": sum(r["score"] for r in records) / n,
        "eval_set": eval_set,
    }


@app.function(
    image=INFER_IMAGE,
    volumes=VOLUMES,
    gpu="H200:1",
    cpu=8,
    memory=65536,
    timeout=4 * 60 * 60,
)
def eval_checkpoint(run_name: str, step: int, cfg_json: dict,
                    data_dir: str | None = None) -> dict:
    """Score one checkpoint on the held-out set. Saves every completion."""
    import pandas as pd

    from . import infer

    cfg = RunConfig.model_validate(cfg_json)
    ckpt_volume.reload()

    parquet = os.path.join(data_dir or "", "train.parquet")
    if not data_dir or not os.path.exists(parquet):
        return {"run": run_name, "step": step,
                "error": f"no eval parquet at {parquet!r}"}

    model_path = ckpt.resolve(ckpt.ModelRef(run=run_name, step=step),
                              commit=ckpt_volume.commit)
    df = pd.read_parquet(parquet)
    messages = [list(p) for p in df["prompt"]]
    answers = [e["answer"] for e in df["extra_info"]]

    llm = infer.build_llm(model_path,
                          max_model_len=cfg.data.max_prompt_tokens + cfg.eval.max_tokens)
    outs = infer.chat_generate(
        llm, messages, max_tokens=cfg.eval.max_tokens,
        temperature=cfg.eval.temperature, top_p=cfg.rollout.top_p,
        n=cfg.eval.n_samples, enable_thinking=cfg.model.enable_thinking)

    # Score with the run's own reward spec, so `mean_reward` is the quantity the
    # run is optimising and `correct` is the capability signal, side by side.
    # One file per (run, step). This was a FIXED /tmp path, and it silently
    # scored six eval points with another arm's lambda: Modal reuses warm
    # containers across evals, and rewards.load_spec caches by path, so every
    # eval after the first in a given container kept the FIRST arm's spec no
    # matter what was written here. tv-lam0-s2 at update 3000 reported
    # mean_reward 0.245 against an accuracy of 0.737, having been scored at
    # lambda=1.2e-4. `correct` never reads the spec, so accuracy was unharmed
    # and only mean_reward was wrong -- which is exactly why it went unnoticed.
    spec_path = f"/tmp/eval_reward_spec_{run_name}_{step}.json"
    with open(spec_path, "w") as f:
        json.dump(verl_args.reward_spec(cfg), f)

    records = []
    for i, (per_prompt, gt) in enumerate(zip(outs, answers)):
        for cand in per_prompt:
            sc = rewards.compute_score("olympiads", cand["text"], gt,
                                       spec_path=spec_path)
            records.append({
                "prompt_index": i,
                "gt": gt,
                "correct": sc["correctness"],
                "score": sc["score"],
                "n_tokens": cand["n_tokens"],
                "think_tokens": sc["think_tokens"],
                "answer_tokens": sc["answer_tokens"],
                # vLLM's own stop reason, not a length comparison: the model can
                # legitimately end exactly at the cap.
                "truncated": cand["finish_reason"] == "length",
                "finish_reason": cand["finish_reason"],
                "output": cand["text"],
            })

    summary = _summarise(records, run_name, step, cfg,
                         os.path.basename(data_dir.rstrip("/")))
    outdir = paths.eval_dir(run_name)
    os.makedirs(outdir, exist_ok=True)
    with open(f"{outdir}/{step}.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    with open(f"{outdir}/{step}_summary.json", "w") as f:
        # allow_nan=False turns any future non-finite value into a loud error
        # here rather than an unparseable file discovered weeks later.
        json.dump(summary, f, indent=2, allow_nan=False)
    ckpt_volume.commit()
    print(json.dumps(summary), flush=True)
    return summary


@app.function(image=INFER_IMAGE, volumes=VOLUMES, timeout=60 * 60)
def eval_run(run_name: str, steps: list[int] | None = None) -> list[dict]:
    """Backfill: evaluate saved checkpoints of a finished run, one container
    each, in parallel. Reads the run's own archived config so the eval matches
    how it was trained."""
    import yaml

    ckpt_volume.reload()
    cfg_path = f"{paths.run_dir(run_name)}/config.yaml"
    cfg = RunConfig.model_validate(yaml.safe_load(open(cfg_path)))
    meta = json.load(open(f"{paths.run_dir(run_name)}/meta.json"))
    from .train import eval_data_dir

    data_dir = eval_data_dir(meta.get("dataset"))
    want = steps or ckpt.list_steps(run_name)
    print(f"{run_name}: evaluating {want} against {data_dir}", flush=True)
    args = [(run_name, s, cfg.model_dump(by_alias=True, mode="json"), data_dir)
            for s in want]
    return list(eval_checkpoint.starmap(args))
