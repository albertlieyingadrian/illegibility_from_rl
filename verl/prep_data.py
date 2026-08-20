"""Convert Metaskepsis/Olympiads to verl's parquet schema.

Runs inside the Modal container; writes train/test parquet to /data.
"""

import argparse
import json

from datasets import load_dataset
from transformers import AutoTokenizer

PROMPT_SUFFIX = "\n\nPut your final answer in \\boxed{}."

# Variant that forbids visible working. The default prompt leaves a structural
# escape hatch from a per-token penalty: the model empties its <think> block and
# moves the exposition into the answer (measured: empty <think> in 256/256
# rollouts by step 295, answer chars doubling). Requiring the reply to be the
# bare box means deleting the CoT deletes the reasoning outright, so the penalty
# has to bite on the reasoning itself.
PROMPT_SUFFIX_BOXED_ONLY = (
    "\n\nDo all of your reasoning inside your thinking block. After thinking, "
    "your reply must contain nothing except \\boxed{answer} — no explanation, "
    "no derivation, no words."
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--max-prompt-tokens", type=int, default=1024)
    ap.add_argument("--out-dir", default="/data/olympiads")
    ap.add_argument("--test-size", type=int, default=256)
    ap.add_argument("--filter-indices", default=None,
                    help="JSON file with {'indices': [...]}; keeps only those "
                         "extra_info.index values in the TRAIN split")
    ap.add_argument("--boxed-only", action="store_true",
                    help="use the prompt that forbids any visible working")
    ap.add_argument("--integer-only", action="store_true",
                    help="keep only problems whose answer is a pure integer "
                         "(enables exact-match reward, no sympy)")
    ap.add_argument("--holdout-size", type=int, default=0,
                    help="carve N problems out of the FILTERED train pool into "
                         "holdout.parquet. Necessary because test.parquet is "
                         "split before --filter-indices is applied, so it is "
                         "NOT distribution-matched: train is filtered to "
                         "problems that need reasoning (>=1/8 with CoT, 0/8 "
                         "without) while test keeps the memorisable and the "
                         "unsolvable. Measured effect of that mismatch: "
                         "held-out cond-acc 0.39-0.44 against 0.59-0.76 on "
                         "training rollouts at the same step, which reads as "
                         "capability rot and is really just a harder split.")
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    ds = load_dataset("Metaskepsis/Olympiads", split="train")
    if args.integer_only:
        import re as _re
        ds = ds.filter(lambda ex: bool(_re.fullmatch(r"-?\d+", ex["answer"].strip())))
        print(f"{len(ds)} rows after integer-answer filter")

    suffix = PROMPT_SUFFIX_BOXED_ONLY if args.boxed_only else PROMPT_SUFFIX

    def to_row(ex, idx):
        return {
            "data_source": "olympiads",
            "prompt": [{"role": "user", "content": ex["problem"] + suffix}],
            "ability": "math",
            "reward_model": {"style": "rule", "ground_truth": ex["answer"]},
            # Duplicate the answer here: verl's fully-async agent-loop path has
            # been observed delivering reward_model.ground_truth as None; the
            # reward function falls back to extra_info["answer"].
            "extra_info": {"index": idx, "id": ex["id"], "answer": ex["answer"]},
        }

    ds = ds.map(to_row, with_indices=True,
                remove_columns=["id", "problem", "solution", "source", "answer"])
    ds = ds.filter(
        lambda ex: len(tokenizer.apply_chat_template(
            ex["prompt"], add_generation_prompt=True)) <= args.max_prompt_tokens
    )
    print(f"{len(ds)} rows after prompt-length filter")

    split = ds.train_test_split(test_size=args.test_size, seed=0)
    train = split["train"]
    if args.filter_indices:
        keep = set(json.load(open(args.filter_indices))["indices"])
        train = train.filter(lambda ex: ex["extra_info"]["index"] in keep)
        print(f"{len(train)} rows after index filter (from {len(keep)} requested)")
    if args.holdout_size:
        # seed=1, distinct from the seed=0 used for the train/test split above,
        # so holdout is not a subset of test.
        sp = train.train_test_split(test_size=args.holdout_size, seed=1)
        train, holdout = sp["train"], sp["test"]
        holdout.to_parquet(f"{args.out_dir}/holdout.parquet")
        print(f"wrote {args.out_dir}/holdout.parquet ({len(holdout)}) "
              f"from the filtered pool; train now {len(train)}")
    train.to_parquet(f"{args.out_dir}/train.parquet")
    split["test"].to_parquet(f"{args.out_dir}/test.parquet")
    print(f"wrote {args.out_dir}/train.parquet ({len(train)}) and test.parquet")


if __name__ == "__main__":
    main()
