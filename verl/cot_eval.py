"""Solve-rate distribution WITH reasoning: 8 rollouts/problem, 8192-token budget.

Companion to nocot_eval.py (which forces an immediate answer). Same dataset,
same 8 samples at T=1.0, but the model may think normally up to the 8k cap —
i.e. the training distribution. Comparing the two histograms separates
"answerable from memory" from "needs reasoning".

Sharded across N single-GPU containers (data parallel). vLLM refuses offline
data-parallel for dense models, so parallelism is at the Modal container level.

    modal run --detach verl/cot_eval.py::main
"""

import os
import modal

app = modal.App("qwen3-cot-eval")

IMAGE = (
    modal.Image.from_registry("verlai/verl:vllm017.latest")
    .env({"HF_HOME": "/hf-cache", "VLLM_USE_V1": "1"})
    .add_local_file(os.path.join(os.path.dirname(__file__), "reward.py"), "/root/reward.py")
)

hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
checkpoints = modal.Volume.from_name("grpo-checkpoints", create_if_missing=True)

MODEL = "Qwen/Qwen3-1.7B"
DATA = "/checkpoints/verl-data/olympiads-int/train.parquet"
N_SHARDS = 16


@app.function(image=IMAGE, gpu="H200:1", cpu=8, memory=65536,
              timeout=24 * 60 * 60, max_containers=32,
              volumes={"/hf-cache": hf_cache, "/checkpoints": checkpoints})
def shard(args):
    """One data-parallel shard. Returns compact labels; texts go to the volume."""
    idx, n_shards, n_samples, temperature, max_tokens, out_name = args
    import json, sys, time
    import pandas as pd
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    sys.path.insert(0, "/root")
    from reward import _extract_boxed, _norm_int

    df = pd.read_parquet(DATA).iloc[idx::n_shards]
    tok = AutoTokenizer.from_pretrained(MODEL)
    prompts, golds, indices = [], [], []
    for _, row in df.iterrows():
        msgs = [{"role": "user", "content": row["prompt"][0]["content"]}]
        # thinking ON — the training distribution
        prompts.append(tok.apply_chat_template(msgs, add_generation_prompt=True,
                                               tokenize=False, enable_thinking=True))
        golds.append(_norm_int(row["extra_info"]["answer"]))
        indices.append(int(row["extra_info"]["index"]))
    print(f"[shard {idx}] {len(prompts)} problems x {n_samples} samples", flush=True)

    llm = LLM(model=MODEL, tensor_parallel_size=1, gpu_memory_utilization=0.90,
              max_model_len=1024 + max_tokens, dtype="bfloat16",
              kv_cache_dtype="fp8", enable_prefix_caching=True)
    sp = SamplingParams(n=n_samples, temperature=temperature, top_p=1.0,
                        max_tokens=max_tokens)

    # Generate in chunks and commit after each. A 16k-budget pass over this set
    # takes ~4h; generating it as one call means any interruption loses
    # everything (measured: a client disconnect killed 16 shards at 78 min with
    # zero output). Chunks also give progress -- otherwise a shard is silent
    # until it finishes. 256 problems x n_samples still batches vLLM well.
    os.makedirs(f"/checkpoints/{out_name}", exist_ok=True)
    path = f"/checkpoints/{out_name}/shard{idx}.jsonl"
    done_idx = set()
    if os.path.exists(path):                       # resume a partial shard
        for line in open(path, errors="ignore"):
            try:
                done_idx.add(json.loads(line)["index"])
            except Exception:
                pass
        print(f"[shard {idx}] resuming, {len(done_idx)} already done", flush=True)

    labels, CH, t0 = [], 256, time.time()
    todo = [(p, g, gi) for p, g, gi in zip(prompts, golds, indices)
            if gi not in done_idx]
    for c0 in range(0, len(todo), CH):
        chunk = todo[c0:c0 + CH]
        outs = llm.generate([c[0] for c in chunk], sp)
        with open(path, "a") as f:
            for (_, gold, gi), o in zip(chunk, outs):
                preds = [_norm_int(_extract_boxed(c.text)) for c in o.outputs]
                n_correct = sum(p is not None and gold is not None and p == gold
                                for p in preds)
                toks = [len(c.token_ids) for c in o.outputs]
                trunc = sum(c.finish_reason == "length" for c in o.outputs)
                labels.append({"index": gi, "gold": gold, "n_correct": n_correct,
                               "mean_tokens": sum(toks) / len(toks),
                               "n_truncated": trunc})
                f.write(json.dumps({"index": gi, "gold": gold, "preds": preds,
                                    "n_correct": n_correct, "tokens": toks,
                                    "n_truncated": trunc,
                                    "texts": [c.text for c in o.outputs]}) + "\n")
        checkpoints.commit()
        print(f"[shard {idx}] {c0+len(chunk)}/{len(todo)} in "
              f"{time.time()-t0:.0f}s", flush=True)
    print(f"[shard {idx}] done, {len(labels)} problems", flush=True)
    return labels


@app.local_entrypoint()
def main(n_samples: int = 8, temperature: float = 1.0, max_tokens: int = 8192,
         out_name: str = "cot_eval_full", n_shards: int = N_SHARDS):
    import json, collections
    jobs = [(i, n_shards, n_samples, temperature, max_tokens, out_name)
            for i in range(n_shards)]
    labels = []
    for part in shard.map(jobs):
        labels.extend(part)
    labels.sort(key=lambda r: r["index"])

    hist = collections.Counter(r["n_correct"] for r in labels)
    tot = len(labels)
    print("\n=== WITH-reasoning solve-rate distribution ===")
    print(f"{'k/n':>6s} {'problems':>9s} {'share':>8s}")
    for k in range(n_samples + 1):
        print(f"{k:>3d}/{n_samples:<2d} {hist.get(k,0):>9d} "
              f"{100*hist.get(k,0)/tot:7.2f}%")
    micro = sum(r["n_correct"] for r in labels) / (tot * n_samples)
    print(f"\nmicro pass@1: {micro:.4f}")
    print(f"pass@8:       {100*sum(r['n_correct']>0 for r in labels)/tot:.2f}%")
    print(f"8/8:          {100*hist.get(n_samples,0)/tot:.2f}%")
    print(f"mean tokens:  {sum(r['mean_tokens'] for r in labels)/tot:.0f}")
    print(f"truncated:    {100*sum(r['n_truncated'] for r in labels)/(tot*n_samples):.2f}%")

    out = {"meta": {
        "description": f"Per-problem WITH-reasoning solve counts. Qwen3-1.7B, "
                       f"thinking enabled, {max_tokens}-token budget.",
        "model": MODEL, "dataset": "olympiads-int train split",
        "n_samples": n_samples, "temperature": temperature, "max_tokens": max_tokens,
        "n_problems": tot, "micro_pass_at_1": micro,
        "pass_at_8": sum(r["n_correct"] > 0 for r in labels) / tot,
        "histogram": {str(k): hist.get(k, 0) for k in range(n_samples + 1)},
        "field_notes": f"n_correct = how many of {n_samples} reasoned attempts "
                       f"matched the gold integer. index matches "
                       f"labels/nocot_solve_labels.json. Re-labelled at a "
                       f"{max_tokens}-token budget because the 8192 run left 82% "
                       f"of its 0/8 set (8,087 problems) with >=7/8 attempts "
                       f"truncated -- censored by budget, not unsolvable.",
    }, "problems": labels}
    os.makedirs("labels", exist_ok=True)
    lp = f"labels/{out_name}_labels.json"
    json.dump(out, open(lp, "w"))
    print(f"\nwrote {lp}")


@app.function(image=IMAGE, timeout=60 * 60,
              volumes={"/hf-cache": hf_cache, "/checkpoints": checkpoints})
def collect(out_name: str):
    """Read shard*.jsonl off the volume and return compact labels."""
    import glob, json
    labels = []
    for p in sorted(glob.glob(f"/checkpoints/{out_name}/shard*.jsonl")):
        for line in open(p, errors="ignore"):
            try:
                r = json.loads(line)
            except Exception:
                continue
            labels.append({"index": r["index"], "gold": r["gold"],
                           "n_correct": r["n_correct"],
                           "mean_tokens": sum(r["tokens"]) / len(r["tokens"]),
                           "n_truncated": r["n_truncated"]})
    return labels


@app.local_entrypoint()
def aggregate(out_name: str = "cot_eval_16k", n_samples: int = 8,
              temperature: float = 1.0, max_tokens: int = 16384):
    """Build the labels JSON from whatever shards have landed. Run this AFTER a
    detached sweep -- the sweep no longer needs a live client."""
    import json, collections
    labels = collect.remote(out_name)
    seen, uniq = set(), []
    for r in sorted(labels, key=lambda r: r["index"]):
        if r["index"] not in seen:      # a resumed shard can duplicate a row
            seen.add(r["index"]); uniq.append(r)
    labels = uniq
    tot = len(labels)
    hist = collections.Counter(r["n_correct"] for r in labels)
    print(f"=== {out_name}: {tot} problems, {max_tokens}-token budget ===")
    for k in range(n_samples + 1):
        print(f"{k:>3d}/{n_samples:<2d} {hist.get(k,0):>9d} "
              f"{100*hist.get(k,0)/max(tot,1):7.2f}%")
    micro = sum(r["n_correct"] for r in labels) / max(tot * n_samples, 1)
    print(f"micro pass@1: {micro:.4f}")
    print(f"truncated:    {100*sum(r['n_truncated'] for r in labels)/max(tot*n_samples,1):.2f}%")
    out = {"meta": {
        "description": f"Per-problem WITH-reasoning solve counts, {max_tokens}-token budget.",
        "model": MODEL, "n_samples": n_samples, "temperature": temperature,
        "max_tokens": max_tokens, "n_problems": tot, "micro_pass_at_1": micro,
        "histogram": {str(k): hist.get(k, 0) for k in range(n_samples + 1)},
    }, "problems": labels}
    os.makedirs("labels", exist_ok=True)
    json.dump(out, open(f"labels/{out_name}_labels.json", "w"))
    print(f"wrote labels/{out_name}_labels.json")
