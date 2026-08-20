"""GRPO training process (runs on the training GPU; vLLM server runs separately).

Written against trl==1.9.2. Notable 1.x defaults this relies on:
  - loss_type="dapo", beta=0.0 (no reference model), gradient_checkpointing=True
  - vllm_importance_sampling_correction=True (truncated importance sampling,
    "sequence_mask") — this is what makes sampling at temperatures away from 1.0
    principled: the off-policy mismatch between the vLLM sampler and the
    trainer's policy is corrected/clipped instead of ignored.
"""

import argparse

from datasets import load_dataset
from transformers import AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from rewards import correctness_reward, length_reward

PROMPT_SUFFIX = "\n\nPut your final answer in \\boxed{}."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--vllm-port", type=int, default=8000)
    ap.add_argument("--length-penalty", type=float, default=0.0,
                    help="lambda in: reward = correctness - lambda * num_tokens")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--num-generations", type=int, default=16,
                    help="group size G: completions per prompt")
    ap.add_argument("--prompts-per-step", type=int, default=16,
                    help="distinct prompts per optimizer step")
    ap.add_argument("--micro-batch-size", type=int, default=32,
                    help="completions per backward pass. Memory scales as "
                         "micro_batch * max_completion_length * vocab (152k) "
                         "in the TIS logps forward, which Liger does not cover:"
                         " 32 is fine at 2k tokens, use 1 at 32k")
    ap.add_argument("--max-completion-length", type=int, default=2048)
    ap.add_argument("--max-prompt-tokens", type=int, default=1024,
                    help="drop dataset rows with longer prompts (trl no longer truncates)")
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--tis-mode", default="sequence_mask",
                    choices=["token_truncate", "token_mask", "sequence_truncate", "sequence_mask"],
                    help="vLLM importance-sampling correction mode. sequence_* "
                         "compounds per-token logp mismatch over the sequence — "
                         "at 10k+ tokens that crushes gradients; use token_* there")
    ap.add_argument("--profile", action="store_true",
                    help="print TRL's per-block timings to stdout each step")
    ap.add_argument("--optim-steps-per-generation", type=int, default=1,
                    help="optimizer steps per generation round (>1 = amortized, "
                         "slightly off-policy generation; TIS corrects for it)")
    ap.add_argument("--no-gradient-checkpointing", action="store_true",
                    help="~25-30%% faster training pass; needs activation memory "
                         "headroom (fine at 2k caps, risky at 32k)")
    ap.add_argument("--enable-thinking", action="store_true",
                    help="leave Qwen3 thinking mode on (default off: with a "
                         "2k completion cap, thinking traces mostly truncate)")
    ap.add_argument("--output-dir", default="/checkpoints/run")
    ap.add_argument("--run-name", default="grpo")
    ap.add_argument("--report-to", default="none")
    args = ap.parse_args()

    import os
    world_size = int(os.environ.get("WORLD_SIZE", "1"))  # set by accelerate launch
    total = args.prompts_per_step * args.num_generations
    micro = min(args.micro_batch_size, total // world_size)
    if total % (micro * world_size) != 0:
        raise ValueError(f"prompts_per_step*num_generations={total} must be divisible "
                         f"by micro_batch_size*world_size={micro}*{world_size}")
    grad_accum = total // (micro * world_size)

    if args.profile:
        # TRL times every major block (generate, rewards, logps, training_step,
        # sync_weights) but only reports to wandb/mlflow; mirror to stdout.
        from trl.extras import profiling

        _orig_log = profiling.ProfilingContext._log_metrics

        def _log_metrics(self, duration):
            if self.is_main_process and duration > 0.02:
                print(f"[prof] {self.name}: {duration:.3f}s", flush=True)
            _orig_log(self, duration)

        profiling.ProfilingContext._log_metrics = _log_metrics

    tokenizer = AutoTokenizer.from_pretrained(args.model)

    dataset = load_dataset("Metaskepsis/Olympiads", split="train")
    dataset = dataset.map(
        lambda ex: {
            "prompt": [{"role": "user", "content": ex["problem"] + PROMPT_SUFFIX}]
        },
        remove_columns=["id", "solution", "source"],  # keep `answer` for the reward fn
    )
    dataset = dataset.filter(
        lambda ex: len(tokenizer.apply_chat_template(
            ex["prompt"], add_generation_prompt=True)) <= args.max_prompt_tokens
    )
    print(f"dataset after prompt-length filter: {len(dataset)} rows", flush=True)

    config = GRPOConfig(
        output_dir=args.output_dir,
        run_name=args.run_name,
        # Pure bf16 (no autocast): parts of the trainer (e.g. the Liger loss
        # path) call the model outside Accelerate's autocast wrapper, and an
        # fp32 forward makes SDPA fall back to materializing the full L x L
        # attention matrix (64 GiB at 33k tokens). A bf16 model always takes
        # the memory-efficient attention kernel.
        bf16=False,
        model_init_kwargs={"dtype": "bfloat16"},
        gradient_checkpointing=not args.no_gradient_checkpointing,
        learning_rate=args.lr,
        lr_scheduler_type="constant",
        max_steps=args.max_steps,
        per_device_train_batch_size=micro,
        gradient_accumulation_steps=grad_accum,
        # generation round size = micro * world_size * steps_per_generation;
        # with optim_steps_per_generation=1 that's one optimizer step (and one
        # weight sync) per generation round, i.e. fully on-policy.
        steps_per_generation=grad_accum * args.optim_steps_per_generation,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        # sampling — all of this is sent per-request to the vLLM server
        temperature=args.temperature,
        top_p=args.top_p,
        chat_template_kwargs={"enable_thinking": args.enable_thinking},
        # vLLM server mode ("colocate" is the 1.x default, so be explicit)
        use_vllm=True,
        vllm_mode="server",
        vllm_importance_sampling_mode=args.tis_mode,
        vllm_server_base_url=f"http://127.0.0.1:{args.vllm_port}",
        # rewards: total = correctness + length_penalty * length_reward
        reward_weights=[1.0, args.length_penalty],
        # Fused chunked loss (LigerFusedLinearGRPOLoss). Without it the loss
        # forward materializes a [batch, seq, 152k-vocab] fp32 logits tensor,
        # which OOMs at long completion lengths (74 GiB at 4 x 32k tokens).
        use_liger_kernel=True,
        # logging / saving
        logging_steps=1,
        log_completions=True,
        num_completions_to_print=2,
        save_strategy="steps",
        save_steps=25,
        save_total_limit=2,
        report_to=args.report_to,
    )

    # Rollout persistence: rewards.py appends every (prompt, completion, answer,
    # reward) to jsonl files under this dir, keyed by global step.
    os.environ.setdefault("ROLLOUT_DIR", f"{args.output_dir}/rollouts")

    trainer = GRPOTrainer(
        model=args.model,
        reward_funcs=[correctness_reward, length_reward],
        args=config,
        train_dataset=dataset,
    )

    # Survive Modal preemptions on long runs: pick up from the last checkpoint.
    from transformers.trainer_utils import get_last_checkpoint
    last_ckpt = get_last_checkpoint(args.output_dir) if os.path.isdir(args.output_dir) else None
    if last_ckpt:
        print(f"resuming from {last_ckpt}", flush=True)
    trainer.train(resume_from_checkpoint=last_ckpt)
    trainer.save_model(f"{args.output_dir}/final")


if __name__ == "__main__":
    main()
