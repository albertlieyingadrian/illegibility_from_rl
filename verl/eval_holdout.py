"""Held-out eval for RL checkpoints, in its own container.

Runs entirely separately from training: its own Modal function, its own GPU, its
own vLLM. It only READS the checkpoint volume, so it never pauses, slows, or
shares memory with the trainer. Fire it whenever; the run does not notice.

Why held-out matters here: every accuracy number in this project so far is
measured on TRAINING rollouts. At 1,600 updates that is ~1.05 epochs over the
6,105-problem train split, so it is roughly honest. At 10,000 updates it is 6.6
epochs and at 50,000 it is 33 -- past a couple of epochs, training-rollout
accuracy measures memorisation, and can hold flat or rise while capability rots.
For the long runs this is the only trustworthy signal.

Two eval sets exist and they are NOT interchangeable:

  holdout.parquet  carved from the FILTERED train pool (prep_data
                   --holdout-size N). Distribution-matched and unseen, so its
                   absolute accuracy IS comparable to training rollouts. Use it.
  test.parquet     train_test_split(test_size=256, seed=0), taken BEFORE
                   --filter-indices is applied. Never trained on, but it keeps
                   the memorisable and the unsolvable problems that the train
                   filter removes, so it is a harder, different distribution.
                   Only arm-vs-arm comparisons on it mean anything.

Measured size of that mismatch at step 800: held-out cond-acc 0.391 (s24-cispo)
and 0.443 (s23-l1e4-t10) against 0.592 and 0.755 on training rollouts at the
same step. Read naively that looks like severe capability rot at half an epoch;
it is the split.

    modal run --detach verl/eval_holdout.py::main --run-name s25-gate
    modal run --detach verl/eval_holdout.py::main --run-name s25-gate --steps 100,200,300
"""

import json
import os
import subprocess

import modal

app = modal.App("qwen3-holdout-eval")

IMAGE = (
    modal.Image.from_registry("verlai/verl:vllm017.latest")
    .env({"HF_HOME": "/hf-cache", "VLLM_USE_V1": "1"})
    .run_commands("pip install --no-deps verl==0.8.0")
    .add_local_file(os.path.join(os.path.dirname(__file__), "reward.py"),
                    "/root/reward.py")
)

hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
checkpoints = modal.Volume.from_name("grpo-checkpoints", create_if_missing=True)

MODEL = "Qwen/Qwen3-1.7B"
DATA = "/checkpoints/verl-data/olympiads-int-boxedonly-filtered"
DATA_V2 = "/checkpoints/verl-data/olympiads-int-boxedonly-filtered-v2-h500"
# Prefer the distribution-matched holdout (carved from the FILTERED pool by
# prep_data --holdout-size). Fall back to test.parquet, which is split BEFORE
# the filter and is therefore a harder, differently-distributed set: measured
# 0.39-0.44 held-out against 0.59-0.76 on training rollouts at the same step.
# On test.parquet, only ARM-VS-ARM differences are meaningful; the absolute
# number is not comparable to any training-rollout accuracy.
EVAL_SETS = [f"{DATA_V2}/holdout.parquet", f"{DATA}/holdout.parquet",
             f"{DATA}/test.parquet"]


@app.function(
    image=IMAGE,
    gpu="H200:1",
    cpu=8,
    memory=65536,
    timeout=2 * 60 * 60,
    volumes={"/hf-cache": hf_cache, "/checkpoints": checkpoints},
)
def eval_step(run_name: str, step: int, n_samples: int = 4,
              temperature: float = 1.0, max_tokens: int = 8192):
    """Merge one FSDP checkpoint, generate on the held-out split, score it."""
    import sys
    sys.path.insert(0, "/root")
    import pandas as pd
    from reward import compute_score
    from vllm import LLM, SamplingParams

    ckpt = f"/checkpoints/{run_name}/global_step_{step}/actor"
    merged = f"/tmp/merged_{run_name}_{step}"
    if not os.path.exists(ckpt):
        return {"run": run_name, "step": step, "error": "no such checkpoint"}

    # verl saves FSDP shards (model_world_size_2_rank_*.pt); vLLM needs HF
    # format. The merger is the supported path -- do not hand-roll DTensor
    # reassembly.
    subprocess.run(
        ["python", "-m", "verl.model_merger", "merge", "--backend", "fsdp",
         "--local_dir", ckpt, "--target_dir", merged],
        check=True,
    )

    eval_set = next((p for p in EVAL_SETS if os.path.exists(p)), None)
    if eval_set is None:
        return {"run": run_name, "step": step, "error": "no eval parquet"}
    matched = eval_set.endswith("holdout.parquet")
    df = pd.read_parquet(eval_set)
    prompts = [r[0]["content"] for r in df["prompt"]]
    answers = [e["answer"] for e in df["extra_info"]]

    llm = LLM(model=merged, tokenizer=MODEL, gpu_memory_utilization=0.85,
              max_model_len=max_tokens + 1024, enforce_eager=False)
    tok = llm.get_tokenizer()
    chats = [tok.apply_chat_template([{"role": "user", "content": p}],
                                     add_generation_prompt=True, tokenize=False)
             for p in prompts]
    sp = SamplingParams(n=n_samples, temperature=temperature, top_p=1.0,
                        max_tokens=max_tokens)
    outs = llm.generate(chats, sp)

    # Save every completion: the point of a held-out eval is to be able to go
    # back and look at what the model actually wrote, not just the scalar.
    recs, n_ok, n_trunc, n_cond, cond_ok = [], 0, 0, 0, 0
    for out, gt in zip(outs, answers):
        for cand in out.outputs:
            text = cand.text
            sc = compute_score("olympiads", text, gt, lam=0.0)
            truncated = len(cand.token_ids) >= max_tokens
            n_ok += sc["correctness"]
            n_trunc += truncated
            if not truncated:
                n_cond += 1
                cond_ok += sc["correctness"]
            recs.append({"gt": gt, "correct": sc["correctness"],
                         "tokens": sc["response_tokens"], "truncated": truncated,
                         "think_tokens": sc["think_tokens"], "output": text})
    n = len(recs)
    res = {
        "run": run_name, "step": step, "n": n, "n_samples": n_samples,
        "temperature": temperature,
        "acc": n_ok / n,
        "cond_acc": (cond_ok / n_cond) if n_cond else float("nan"),
        "trunc": n_trunc / n,
        "mean_tokens": sum(r["tokens"] for r in recs) / n,
        "eval_set": os.path.basename(eval_set),
        # False => absolute numbers are NOT comparable to training rollouts.
        "distribution_matched": matched,
    }
    outdir = f"/checkpoints/{run_name}/holdout"
    os.makedirs(outdir, exist_ok=True)
    with open(f"{outdir}/{step}.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    with open(f"{outdir}/{step}_summary.json", "w") as f:
        json.dump(res, f, indent=2)
    checkpoints.commit()
    print(json.dumps(res))
    return res


@app.local_entrypoint()
def main(run_name: str, steps: str = "", n_samples: int = 4,
         temperature: float = 1.0):
    """Evaluate the listed steps (default: every saved checkpoint), in parallel
    containers -- one GPU each, all independent of the training job."""
    import modal as _m
    vol = _m.Volume.from_name("grpo-checkpoints")
    if steps:
        want = [int(s) for s in steps.split(",")]
    else:
        want = sorted(
            int(e.path.rsplit("_", 1)[1]) for e in vol.listdir(run_name)
            if "global_step_" in e.path
        )
    print(f"{run_name}: evaluating steps {want}")
    args = [(run_name, s, n_samples, temperature) for s in want]
    for res in eval_step.starmap(args):
        print(res)
