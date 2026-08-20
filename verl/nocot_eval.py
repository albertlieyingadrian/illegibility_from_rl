"""How much of the training set can Qwen3-1.7B answer with NO chain of thought?

Motivation: with the boxed-only prompt, RL sometimes collapses to
`</think>\n\n\boxed{1}` — it stops reasoning entirely and still scores ~0.05.
That policy is only viable because some problems are answerable (or guessable)
without reasoning. This measures how many, and how reliably.

Sampling matches training (temperature 1.0, 8 samples/problem) but with the
Qwen3 chat template's thinking mode OFF, which prefills an empty <think></think>
and forces an immediate answer — the same state the collapsed policy reaches.

    modal run --detach verl/nocot_eval.py::main
"""

import os
import modal

app = modal.App("qwen3-nocot-eval")

IMAGE = (
    modal.Image.from_registry("verlai/verl:vllm017.latest")
    .env({"HF_HOME": "/hf-cache", "VLLM_USE_V1": "1"})
    .add_local_file(os.path.join(os.path.dirname(__file__), "reward.py"), "/root/reward.py")
)

hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
checkpoints = modal.Volume.from_name("grpo-checkpoints", create_if_missing=True)

MODEL = "Qwen/Qwen3-1.7B"
DATA = "/checkpoints/verl-data/olympiads-int/train.parquet"
STOCK_SUFFIX = "\n\nPut your final answer in \\boxed{}."
# enable_thinking=False alone is NOT enough: the model skips the <think> block
# but still writes a full step-by-step exposition in the answer and never
# reaches the box inside a short budget (measured: 1.2% of completions emitted
# a box at 256 tokens). It has to be told to answer immediately.
IMMEDIATE_SUFFIX = ("\n\nRespond immediately with only \\boxed{answer}. "
                    "Give no reasoning, no explanation, and no working.")


@app.function(image=IMAGE, gpu="H200:2", cpu=32, memory=131072,
              timeout=6 * 60 * 60,
              volumes={"/hf-cache": hf_cache, "/checkpoints": checkpoints})
def evaluate(n_samples: int = 8, temperature: float = 1.0, max_tokens: int = 16,
             limit: int = 0, out_name: str = "nocot_eval"):  # noqa: C901
    import json, sys, collections
    import pandas as pd
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    sys.path.insert(0, "/root")
    from reward import _extract_boxed, _norm_int   # same scorer as training

    df = pd.read_parquet(DATA)
    if limit:
        df = df.head(limit)
    print(f"{len(df)} problems, {n_samples} samples each = {len(df)*n_samples} completions",
          flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL)
    prompts, golds = [], []
    for _, row in df.iterrows():
        content = row["prompt"][0]["content"]
        if content.endswith(STOCK_SUFFIX):
            content = content[: -len(STOCK_SUFFIX)]
        msgs = [{"role": "user", "content": content + IMMEDIATE_SUFFIX}]
        # enable_thinking=False -> template prefills <think>\n\n</think>, so the
        # model must answer immediately. This is the collapsed policy's state.
        base = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                       tokenize=False, enable_thinking=False)
        # Prefill the answer opening. Instruction + enable_thinking=False still
        # leaves the model writing a preamble it never finishes (7.4% emitted a
        # box at 32 tokens), which measures truncation rather than ability.
        # Starting generation inside \boxed{ forces the immediate answer.
        prompts.append(base + "\\boxed{")
        golds.append(_norm_int(row["extra_info"]["answer"]))

    llm = LLM(model=MODEL, tensor_parallel_size=2, gpu_memory_utilization=0.85,
              max_model_len=2048, dtype="bfloat16")
    outs = llm.generate(prompts, SamplingParams(n=n_samples, temperature=temperature,
                                                top_p=1.0, max_tokens=max_tokens,
                                                stop=["}"]))

    hist = collections.Counter()
    os.makedirs(f"/checkpoints/{out_name}", exist_ok=True)
    path = f"/checkpoints/{out_name}/per_problem.jsonl"
    n_boxed_tot = n_comp = 0
    with open(path, "w") as f:
        for i, (o, gold) in enumerate(zip(outs, golds)):
            # generation begins inside the box, so the completion IS the answer
            preds = [_norm_int(c.text) for c in o.outputs]
            n_correct = sum(p is not None and gold is not None and p == gold for p in preds)
            n_boxed_tot += sum(p is not None for p in preds); n_comp += len(preds)
            hist[n_correct] += 1
            f.write(json.dumps({
                "index": int(df.iloc[i]["extra_info"]["index"]),
                "problem": df.iloc[i]["prompt"][0]["content"],
                "gold": gold, "preds": preds, "n_correct": n_correct,
                "texts": [c.text for c in o.outputs],
            }) + "\n")

    total = len(golds)
    print("\n=== no-CoT solve-rate distribution ===", flush=True)
    print(f"{'k/8 correct':>12s} {'problems':>9s} {'share':>7s}")
    for k in range(n_samples + 1):
        print(f"{k:>10d}/8 {hist[k]:>9d} {100*hist[k]/total:6.2f}%")
    micro = sum(k * v for k, v in hist.items()) / (total * n_samples)
    print(f"\nmicro-average pass@1 (no CoT): {micro:.4f}")
    print(f"solved at least once (pass@8):  {100*(total-hist[0])/total:.2f}%")
    print(f"solved every time (8/8):        {100*hist[8]/total:.2f}%")
    print(f"completions giving a parseable integer: {100*n_boxed_tot/n_comp:.2f}%")
    summary = {"hist": dict(hist), "total": total, "n_samples": n_samples,
               "micro_pass1": micro, "temperature": temperature}
    json.dump(summary, open(f"/checkpoints/{out_name}/summary.json", "w"), indent=2)
    checkpoints.commit()
    print(f"\nwrote /checkpoints/{out_name}/per_problem.jsonl", flush=True)
    return summary


@app.local_entrypoint()
def main(n_samples: int = 8, temperature: float = 1.0, max_tokens: int = 16,
         limit: int = 0, out_name: str = "nocot_eval"):
    print(evaluate.remote(n_samples=n_samples, temperature=temperature,
                          max_tokens=max_tokens, limit=limit, out_name=out_name))
