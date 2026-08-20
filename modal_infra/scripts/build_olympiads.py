#!/usr/bin/env python3
"""Build the olympiads prompt dataset as JSONL.

Run once; the output is a plain file that `data.train_file` points at. Nothing
about this script is registered anywhere -- a different dataset is a different
script emitting the same row format.

    python modal_infra/scripts/build_olympiads.py --out datasets/olympiads_int_v2

Writes `train.jsonl`, `val.jsonl` and `build.json` (provenance).

On the val split: Metaskepsis/Olympiads ships only a `train` split, so val is
carved here from the SAME filtered pool, disjoint and seeded. That is
deliberate. An eval set drawn from a different distribution is not comparable
to training numbers -- measured 0.39-0.44 held-out against 0.59-0.76 on
training rollouts at the same step, purely because the old `test.parquet` was
split before the difficulty filter was applied. It read as capability rot for
weeks and was just a harder split. Pass `--val-unfiltered` if you deliberately
want the harder, unmatched set as well; it is only good for arm-vs-arm
comparison.
"""

import argparse
import json
import random
import re
from pathlib import Path

# Forbids visible working. Without it a per-token CoT penalty has a structural
# escape hatch: the model empties <think> and moves the exposition into the
# reply (measured: empty think in 256/256 rollouts by step 295).
BOXED_ONLY = (
    "\n\nDo all of your reasoning inside your thinking block. After thinking, "
    "your reply must contain nothing except \\boxed{answer} — no explanation, "
    "no derivation, no words."
)
PLAIN = "\n\nPut your final answer in \\boxed{}."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="datasets/olympiads_int_v2")
    ap.add_argument("--filter-indices", default="labels/filtered_train_indices_v2.json",
                    help="JSON {'indices': [...]} of problems that NEED reasoning: "
                         "solved 1-7/8 with a CoT at 16k, 0/8 without. Banding to "
                         "1-7/8 drops expected all-correct (dead-gradient) groups "
                         "from 0.298 to 0.021.")
    ap.add_argument("--val-size", type=int, default=500)
    ap.add_argument("--val-unfiltered", action="store_true",
                    help="ALSO emit val_unfiltered.jsonl from problems the "
                         "difficulty filter rejected (not distribution-matched)")
    ap.add_argument("--prompt", choices=["boxed_only", "plain"], default="boxed_only")
    ap.add_argument("--prompt-style", choices=["suffix", "system"], default="suffix",
                    help="suffix appends the instruction to the user turn, which "
                         "is how every run through sweep26 was rendered; system "
                         "puts it in a system message (a different distribution, "
                         "so not comparable to those runs)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from datasets import load_dataset

    ds = load_dataset("Metaskepsis/Olympiads", split="train")
    # Integer answers only: correctness is then a regex and an integer compare,
    # with no sympy in the training loop. Three separate verifier-infrastructure
    # failures (signal timeouts in threads, unbounded sympy hangs, process-pool
    # pickling limits) motivate keeping math_verify strictly offline.
    ds = ds.filter(lambda ex: bool(re.fullmatch(r"-?\d+", ex["answer"].strip())))
    print(f"{len(ds)} integer-answer problems")

    keep = set(json.load(open(args.filter_indices))["indices"])
    suffix = BOXED_ONLY if args.prompt == "boxed_only" else PLAIN

    def to_row(ex, idx):
        if args.prompt_style == "system":
            messages = [{"role": "system", "content": suffix.strip()},
                        {"role": "user", "content": ex["problem"]}]
        else:
            messages = [{"role": "user", "content": ex["problem"] + suffix}]
        return {"messages": messages,
                "ground_truth": ex["answer"].strip(),
                "extra_info": {"index": idx, "id": ex["id"], "source": ex["source"]}}

    matched, rejected = [], []
    for idx, ex in enumerate(ds):
        (matched if idx in keep else rejected).append(to_row(ex, idx))
    print(f"{len(matched)} in the filtered pool, {len(rejected)} rejected by it")

    rng = random.Random(args.seed)
    rng.shuffle(matched)
    val, train = matched[:args.val_size], matched[args.val_size:]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    written = {}
    for name, rows in [("train", train), ("val", val)]:
        write_jsonl(out / f"{name}.jsonl", rows)
        written[name] = len(rows)
    if args.val_unfiltered:
        rng.shuffle(rejected)
        sample = rejected[:args.val_size]
        write_jsonl(out / "val_unfiltered.jsonl", sample)
        written["val_unfiltered"] = len(sample)

    (out / "build.json").write_text(json.dumps({
        "source": "Metaskepsis/Olympiads:train",
        "filters": ["integer answer", f"index in {args.filter_indices}"],
        "prompt": args.prompt, "prompt_style": args.prompt_style,
        "seed": args.seed, "counts": written,
    }, indent=2))
    for name, n in written.items():
        print(f"wrote {out}/{name}.jsonl ({n} rows)")


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
