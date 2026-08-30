"""Run configuration: one YAML file fully determines an RL run.

Every default here is a measured result from sweeps 1-26 (see RUNBOOK.md); the
comment on each field is the evidence, because several of them look arbitrary
and are not. Fields are grouped to mirror the YAML, and the schema is closed
(`extra="forbid"`) so a typo in a config is an error rather than a silently
ignored key -- the failure mode that makes a sweep arm quietly not be the arm
you thought it was.

Escape hatch: `verl_overrides` is a list of raw hydra strings appended last, so
poking any verl knob never requires editing code.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class ModelConfig(_Base):
    path: str = "Qwen/Qwen3-1.7B"
    # Where to load the TOKENIZER from, when `path` is not somewhere the
    # launcher can reach. A warm-started arm points `path` at merged weights on
    # the volume (`/checkpoints/runs/<arm>/hf/step_N`), which exists in the
    # container and not on the machine doing the launching -- and the dataset is
    # tokenized LOCALLY, before anything is spawned. transformers reads the path
    # as a hub repo id and dies with "Repo id must be in the form ...".
    #
    # Splitting it out rather than special-casing container paths also keeps the
    # dataset fingerprint stable: an RL checkpoint has the base model's
    # tokenizer, so the parquet is byte-identical and folding `path` into the
    # fingerprint would rebuild and re-upload it for every warm start.
    tokenizer: str | None = None
    # Chat-template kwarg (Qwen3). False makes the model answer without a
    # <think> block at all, which is a different task, not a shorter one.
    enable_thinking: bool = True
    gradient_checkpointing: bool = True
    # Qwen3-MoE only: verl's activation-offload path wraps layers in REENTRANT
    # checkpointing, which is the only variant that survives MoE expert routing
    # differing on recompute (pytorch#171355). Leave off for dense models.
    activation_offload: bool = False
    # FSDP2 CPUOffloadPolicy. Escape hatch for models whose fp32 states overflow
    # HBM; costs throughput, so off unless a run actually OOMs.
    fsdp_offload_policy: bool = False


class DataConfig(_Base):
    """Datasets are built offline and referenced by path.

    A row is `{"messages": [...], "ground_truth": ..., "extra_info": {...}}`.
    `messages` carries its own system prompt; `system_prompt` /
    `system_prompt_file` below override it for every row at conversion time.
    """

    train_file: str
    # Rows whose rendered prompt exceeds this are dropped at conversion time,
    # loudly (verl also enforces it via data.filter_overlong_prompts).
    max_prompt_tokens: int = 1024
    # Override the dataset's system prompt. Exactly one of these, or neither.
    # `""` is meaningful and distinct from None: it strips the system message.
    system_prompt: str | None = None
    system_prompt_file: str | None = None

    @model_validator(mode="after")
    def _one_system_prompt_source(self) -> DataConfig:
        if self.system_prompt is not None and self.system_prompt_file is not None:
            raise ValueError("set system_prompt or system_prompt_file, not both")
        return self


class RolloutConfig(_Base):
    n_generations: int = 16          # group size for GRPO
    # verl tempers the trainer-side logits identically, so hot sampling trains
    # the tempered policy rather than exploring off-policy. Measured: no
    # consistent effect on length or accuracy at matched steps.
    temperature: float = 1.0
    top_p: float = 1.0
    max_response_length: int = 8192
    gpu_memory_utilization: float = 0.8
    tensor_parallel_size: int = 1


class ActorConfig(_Base):
    # Sets the ONSET of degeneration, not instantaneous quality: at step 60
    # everything 1e-6..5e-6 was indistinguishable; by step 165 the ladder had
    # separated and 5e-6 was dead. That ladder predates CISPO and used a biased
    # accuracy metric, so 2e-6 is worth re-testing (RUNBOOK 6.1).
    lr: float = 1.0e-6
    # THE BATCH SIZE, and inseparable from clip_ratio_high.
    #
    # verl's fully-async trainer collects
    #   required_samples = ppo_mini_batch_size * async.require_batches
    # PROMPTS per optimizer update (fully_async_trainer.py:151), each with
    # n_generations completions. At the defaults that is 4 prompts = 64
    # trajectories per update -- small: ScaleRL uses 48 prompts / 768
    # completions and finds larger batches raise the asymptote.
    #
    # Raising it is NOT a one-variable change. mb=4 exists to make the PPO
    # ratio depart from 1 so the clip bound binds at all; sweep22 measured
    # clip-higher at mb=4 = 0.804 against an mb=16 baseline of 0.029, and mb=4
    # with a SYMMETRIC clip = 0.000 (99% looping). Changing it moves batch size
    # and on-policyness together.
    ppo_mini_batch_size: int = 4
    # WARNING: these mean different things under different loss_modes, and 0.28
    # was tuned under `vanilla`, not under cispo.
    #
    # verl parameterises BOTH as PPO-style bounds: clamp(ratio, 1-low, 1+high).
    # Under vanilla that is the standard clip and 0.28 is DAPO's clip-higher,
    # which we replicated (sweep22: 0.804 vs 0.499/0.562/0.000).
    #
    # Under cispo the same numbers bound the IS WEIGHT, and the reference
    # formulation is sg(min(rho, eps_max)) with NO lower bound and eps_max in
    # {4, 5, 8} (ScaleRL, arXiv 2510.13786 Eq. 4 / App. A.17.2). Our 1.28 is
    # therefore a 3-6x tighter truncation than intended, plus a floor at 0.80
    # that the reference does not have at all. To reproduce reference CISPO:
    # clip_ratio_low=1.0 (floor at 0) and clip_ratio_high=4.0 (cap at 5).
    #
    # Left at the measured values because every result we have used them.
    clip_ratio_low: float = 0.2
    clip_ratio_high: float = 0.28
    # cispo: loss = -sg(clip(ratio)) * A * log_prob. Bounds the importance
    # weight but every token keeps a gradient path. +0.047 raw accuracy over a
    # simultaneous matched control AND shorter, at no new hyperparameters.
    #
    # cispo has NO trust region: the weight is clamped into [1-low, 1+high] and
    # is never zero, so a token at ratio 100 is weighted like one at 1.28 and
    # nothing restores the ratio. Fine at k~0.5 where the ratio sits at 1.001;
    # it is what diverged both high-staleness arms (see runs/SWEEP-async.md).
    # `dppo_tv` is cispo plus a hard 0/1 mask on per-token TV divergence
    # |p - p_old| (arXiv 2602.04879, shipped in verl). Under dppo_tv the clip
    # fields are REPURPOSED as divergence thresholds in probability units;
    # verl's reference script uses 0.15/0.15 with clip_ratio_c=10000.
    loss_mode: str = "cispo"
    # Dr. GRPO. GRPO's division by the group reward std CANCELS the length
    # coefficient outright in groups of uniform correctness -- measured
    # identical advantages for lam=1e-5 and lam=1e-3. Leave this False or the
    # length penalty controls nothing.
    norm_adv_by_std_in_grpo: bool = False
    entropy_coeff: float = 0.0
    # verl only computes entropy when entropy_coeff != 0, so a coeff-0 baseline
    # logs nothing. This forces the measurement without touching the loss.
    calculate_entropy: bool = True
    use_kl_loss: bool = False
    ppo_max_token_len_per_gpu: int = 32768
    use_dynamic_bsz: bool = True
    # How the per-token loss matrix collapses to a scalar. Explicit because it
    # is load-bearing for a length-penalty project and easy to inherit blindly:
    #
    #   token-mean            sum(loss)/total_tokens_in_batch. Every TOKEN
    #                         weighted equally, so a 4k-token completion
    #                         contributes 4x the gradient of a 1k one. verl's
    #                         default and what every result through sweep26
    #                         used. DAPO's choice.
    #   seq-mean-token-mean   per-sequence token-mean, then averaged over
    #                         sequences. Every SEQUENCE weighted equally --
    #                         this is the "prompt-level" option. The 1/|o_i|
    #                         that Dr. GRPO argues is biased.
    #   seq-mean-token-sum    per-sequence sum, averaged over sequences.
    #                         Equals token-mean x mean_length.
    #   seq-mean-token-sum-norm  the above over a CONSTANT normaliser, which is
    #                         Dr. GRPO's actual unbiased estimator.
    #
    # Do not change this without re-baselining: it silently rescales the
    # effective learning rate relative to every measured number we have.
    loss_agg_mode: Literal["token-mean", "seq-mean-token-mean",
                           "seq-mean-token-sum",
                           "seq-mean-token-sum-norm"] = "token-mean"


class RewardTerm(_Base):
    """A penalty subtracted from correctness. Every term is logged separately as
    `term/<name>` so a reward change is attributable after the fact."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    type: str
    coeff: float
    name: str | None = None      # defaults to `type` (+ field) in rewards.py
    # Floor on this term's contribution, in reward units. Unbounded penalties
    # are the thing that turned a recoverable ppo_kl wobble into two dead runs:
    # answer_length at 2e-3 bottoms out at -16.38 against a correctness signal
    # of 1.0. Set it wherever a term prices an unbounded quantity.
    max_penalty: float | None = None


class RewardConfig(_Base):
    scorer: str = "boxed_int"
    terms: list[RewardTerm] = Field(default_factory=list)
    # Ray actors scoring trajectories concurrently with generation. Raise this
    # if a term does network I/O (an async LLM-judge reward).
    num_workers: int = 8


class AsyncConfig(_Base):
    """Generator/trainer pipelining.

    THESE SET ROLLOUT CONCURRENCY (fully_async_rollouter.py:531-542):

        required_samples       = ppo_mini_batch_size * require_batches
        max_required_samples   = required_samples * (staleness_threshold + 1)
                                                  * trigger_parameter_sync_step
        max_concurrent_samples = min(n_vllm_replicas * 16, max_required_samples)

    and since the trainer consumes ppo_mini_batch_size prompts per update, they
    also set max sample age: k = C / ppo_mini_batch_size - 1.

    Settled at C=12, k=2. Per optimizer update, measured:

        t=1  C=6   gen_wait 20.28s  train 8.20s  total 29.46s  122 upd/h
        t=2  C=12  gen_wait  6.65s  train 8.54s  total 15.71s  284 upd/h
        t=4  C=24  gen_wait  1.93s  train 8.61s  total 10.84s  332 upd/h  <- DIVERGES

    Training cost is flat; the whole gain is generator wait collapsing. But t=4
    is k=5 and diverged 2 of 3 seeds, at updates 284 and 372. Divergence by k:
    k<=2 is 1/14, k=5 is 2/3, k=23 is 4/4.

    `trigger_parameter_sync_step` is COLLECTIONS PER SYNC -- higher means
    syncing LESS often, and at fixed k that is worth 1.34x, because verl aborts
    in-flight requests on sync, wipes the prefix cache, re-prefills
    prompt+partial, and sleeps 1s per interrupted request.

    Raising `ppo_mini_batch_size` is the only lever that raises C at FIXED k
    (they cancel), but it costs updates/hour proportionally and buys nothing in
    gradient noise beyond the completion count -- see runs/BATCH-SHAPE.md, where
    64 completions gave grad_norm 0.278 as 4x16 and 0.292 as 8x8, while 128 gave
    0.197 (1/sqrt(N) in completions, independent of the split across problems).
    """

    staleness_threshold: float = 0.5
    trigger_parameter_sync_step: int = 1
    # On a weight-sync abort the rollouter resumes interrupted generations.
    # Supported by single_turn_agent; turn OFF before trying a custom agent
    # loop, whose abort/resume semantics are not covered.
    partial_rollout: bool = True
    require_batches: int = 1


MAX_GPUS_PER_CONTAINER = 8


class ResourcesConfig(_Base):
    """GPU layout, in verl's terms plus the Modal container size.

    verl wants four numbers -- generator nodes x GPUs, trainer nodes x GPUs --
    and Modal wants a cluster of identical containers. The number of containers
    is DERIVED: total GPUs / gpus_per_node, which must divide evenly.

      single container (the tested path):
        gpus_per_node 8, rollout_nodes 1, rollout_gpus 6,
                         train_nodes 1,   train_gpus 2      -> 1 container
        Generators and trainers share one machine and talk over NVLink.

      multi-container (schema only, untested):
        gpus_per_node 8, rollout_nodes 2, rollout_gpus 8,
                         train_nodes 1,   train_gpus 8      -> 3 containers
        Requires modal.experimental.clustered with rdma=True: weight sync
        broadcasts the full policy every `trigger_parameter_sync_step` updates
        (~3.4GB for a 1.7B model), which is free over NVLink and painful over
        plain TCP.
    """

    gpu: str = "H200"
    gpus_per_node: int = 8
    rollout_nodes: int = 1
    rollout_gpus: int = 6      # generator GPUs PER rollout node
    train_nodes: int = 1
    train_gpus: int = 2        # trainer GPUs PER train node
    cpu: int = 48
    memory_mb: int = 262144
    # Modal's hard ceiling is 24h ("timeout durations between 1 second and 24
    # hours"), and a 10k-update run does not fit under it at any speed we have
    # measured below ~420 upd/h. Retries DO fire on a timeout (verified: three
    # attempts, each with a fresh clock, then FunctionTimeoutError), and each
    # retry resumes from the last checkpoint, so the cap is a restart boundary
    # rather than a wall -- provided resume actually works. Float so a resume
    # test can force the boundary in minutes instead of a day.
    timeout_hours: float = 24

    @property
    def total_rollout_gpus(self) -> int:
        return self.rollout_nodes * self.rollout_gpus

    @property
    def total_train_gpus(self) -> int:
        return self.train_nodes * self.train_gpus

    @property
    def total_gpus(self) -> int:
        return self.total_rollout_gpus + self.total_train_gpus

    @property
    def nodes(self) -> int:
        """Modal containers to provision."""
        return self.total_gpus // self.gpus_per_node

    @property
    def gpu_spec(self) -> str:
        """Per-container GPU request."""
        return f"{self.gpu}:{self.gpus_per_node}"

    @model_validator(mode="after")
    def _check_layout(self) -> ResourcesConfig:
        if not 1 <= self.gpus_per_node <= MAX_GPUS_PER_CONTAINER:
            raise ValueError(
                f"gpus_per_node={self.gpus_per_node}; a Modal container holds "
                f"1-{MAX_GPUS_PER_CONTAINER} GPUs")
        for name in ("rollout_nodes", "rollout_gpus", "train_nodes", "train_gpus"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1")
        if self.total_gpus % self.gpus_per_node:
            raise ValueError(
                f"total GPUs ({self.total_gpus} = {self.rollout_nodes}x"
                f"{self.rollout_gpus} generators + {self.train_nodes}x"
                f"{self.train_gpus} trainers) must be a multiple of "
                f"gpus_per_node={self.gpus_per_node}")
        # A single node of either pool cannot ask for more GPUs than a
        # container has. Beyond this, whether Ray can pack the placement groups
        # is a bin-packing question that depends on verl's placement strategy,
        # so it is left to fail loudly at launch rather than guessed at here.
        for name in ("rollout_gpus", "train_gpus"):
            if getattr(self, name) > self.gpus_per_node:
                raise ValueError(
                    f"{name}={getattr(self, name)} exceeds gpus_per_node="
                    f"{self.gpus_per_node}; one node of a pool cannot span "
                    f"containers")
        return self


class TrainConfig(_Base):
    # Optimizer updates -- the same unit the RUNBOOK and every past result are
    # quoted in ("1,600 updates"), and the same unit verl prints as `step:`.
    #
    # verl actually wants `rollout.total_rollout_steps`, a count of PROMPTS,
    # and consumes ppo_mini_batch_size of them per update, so verl_args derives
    # total_rollout_steps = updates * ppo_mini_batch_size. The old launcher set
    # it to prompts_per_update * steps, which is neither prompts nor updates:
    # at mb=4 / ppu=16 that made "1600 steps" mean 6,400 updates, 4x the run it
    # claimed to reproduce.
    updates: int = 1600
    # verl's dataloader seed (`data.seed`). Changes prompt order, which is the
    # only seed knob that matters here: the async pipeline is nondeterministic
    # regardless -- sample arrival order depends on generation timing -- so
    # replicates differ even at a fixed seed. Set it anyway so a replicate is
    # labelled rather than anonymous.
    seed: int | None = None
    # Model weights ONLY. Adding the optimizer makes a 1.7B checkpoint ~18GB
    # instead of ~3.4GB; at save_freq 25 that is ~1.2TB per 1,600-step run.
    save_freq: int = 200
    save_contents: list[str] = Field(default_factory=lambda: ["model", "extra"])
    # Every rollout (prompt/response/per-term reward) to the volume. This is
    # the only record of what the model actually wrote; keep it on.
    dump_rollouts: bool = True
    resume: Literal["auto", "disable", "resume_path"] = "auto"
    # How many of the NEWEST checkpoints keep their optimizer shards. A resume
    # only ever loads the latest, so older optimizer state is dead weight the
    # moment a newer checkpoint lands: 13.8GB of it per checkpoint for a 1.7B
    # actor against 3.4GB for the weights. Keeping every checkpoint's WEIGHTS
    # (the scientific record -- one eval point each) and only the newest few
    # optimizers turns a 10k-update run at save_freq 120 from ~1.4TB to ~300GB,
    # at a measured cost of ~0% (a volume delete is a metadata op, 1.5s for a
    # 1.7GB shard, and it runs off the training path).
    #
    # Default 2, not 1, so there is always one older checkpoint you can roll
    # BACK to with its optimizer intact -- the divergences in this project were
    # only visible ~20 updates after they started. None disables pruning.
    keep_optimizer_states: int | None = 2
    # Modal-level retries of the whole training function. Safe because
    # resume=auto picks up from the last checkpoint, so a retry costs at most
    # save_freq steps of work.
    #
    # Needed for real: six vLLM servers start simultaneously on one node and
    # each picks its own port for the worker rendezvous, so they can collide
    # (observed: "DistNetworkError ... port: 36772 ... EADDRINUSE"). verl
    # reserves its OWN ports with live sockets, but not vLLM's internal ones.
    # Also covers container preemption on long runs.
    max_retries: int = 3


class EvalConfig(_Base):
    """Out-of-band eval: its own container, own GPU, own vLLM, reads the
    checkpoint volume only. It never pauses or slows the trainer."""

    enabled: bool = True
    # Held-out set, built offline like the train set. A separate dataset (e.g.
    # an olympiads val split), NOT a carve-out of train.
    eval_file: str | None = None
    # Must be a multiple of train.save_freq -- eval can only read checkpoints
    # that exist.
    every_steps: int = 200
    n_samples: int = 4
    temperature: float = 1.0
    max_tokens: int = 8192
    gpu: str = "H200:1"


class RunConfig(_Base):
    # Defaults to the config file stem; sweeps append the varied axis.
    name: str | None = None
    model: ModelConfig = Field(default_factory=ModelConfig)
    data: DataConfig
    rollout: RolloutConfig = Field(default_factory=RolloutConfig)
    actor: ActorConfig = Field(default_factory=ActorConfig)
    reward: RewardConfig = Field(default_factory=RewardConfig)
    async_: AsyncConfig = Field(default_factory=AsyncConfig, alias="async")
    resources: ResourcesConfig = Field(default_factory=ResourcesConfig)
    train: TrainConfig = Field(default_factory=TrainConfig)
    eval: EvalConfig = Field(default_factory=EvalConfig)
    # Raw hydra override strings, appended last so they win. The escape hatch
    # for any verl knob this schema does not name.
    #
    # Worth knowing about, untested here:
    #   actor_rollout_ref.rollout.engine_kwargs.vllm.distributed_executor_backend=uniproc
    # verl hardcodes the vLLM executor to "mp", but engine_kwargs is splatted
    # last and so overrides it. At tensor_parallel_size=1 the multi-process
    # executor buys nothing and costs a torch.distributed rendezvous port per
    # server -- six servers racing for ports is what produced the EADDRINUSE
    # that killed a run (see train.max_retries). `uniproc` removes the port
    # entirely and skips an IPC hop. NOT enabled because verl's NCCL weight
    # sync goes through worker_extension_cls, whose behaviour under uniproc is
    # unverified, and a failure there would appear mid-run rather than at
    # startup.
    verl_overrides: list[str] = Field(default_factory=list)

    @property
    def updates_per_collection(self) -> int:
        """Optimizer updates per verl `_fit_step` (and per rollout dump)."""
        return self.async_.require_batches

    @property
    def updates_per_version(self) -> int:
        """Optimizer updates per weight sync (and per saved checkpoint).

        verl's fully-async trainer keeps two counters and NEITHER is the
        optimizer update, which is the unit everything user-facing here is in:

          * `global_steps` ticks once per `_fit_step`. One _fit_step collects
            ppo_mini_batch_size * require_batches prompts and runs
            `require_batches` optimizer updates inside _fit_update_actor. It
            names the rollout dumps `<N>.jsonl`.
          * `current_param_version` ticks once per weight sync, i.e. every
            `trigger_parameter_sync_step` _fit_steps. `save_freq` is compared
            against THIS (fully_async_trainer.py:616), and it is what names
            `global_step_<N>` checkpoint directories -- despite that name.

        So  updates = collections * require_batches
                    = version * require_batches * trigger_parameter_sync_step

        At the historical rb=1 / trigger=1 all three coincide, which is why
        this never mattered before. It matters the moment either is raised:
        two arms with different rb would otherwise be evaluated at different
        numbers of optimizer updates while both logs said "step 100".
        """
        return self.async_.require_batches * self.async_.trigger_parameter_sync_step

    @model_validator(mode="after")
    def _check(self) -> RunConfig:
        # The real batch: verl collects ppo_mini_batch_size * require_batches
        # prompts per update, each with n_generations completions.
        prompts = self.actor.ppo_mini_batch_size * self.async_.require_batches
        total = prompts * self.rollout.n_generations
        n_train = self.resources.total_train_gpus
        if total % n_train:
            raise ValueError(
                f"trajectories per update ({total} = ppo_mini_batch_size "
                f"{self.actor.ppo_mini_batch_size} x require_batches "
                f"{self.async_.require_batches} x n_generations "
                f"{self.rollout.n_generations}) must divide evenly across "
                f"{n_train} trainer GPUs")
        # Keep the user-facing units honest: `updates` and `save_freq` are
        # optimizer updates, and verl can only act on whole collections and
        # whole param versions.
        per_version = self.updates_per_version
        if per_version > 1:
            for field, value in (("train.updates", self.train.updates),
                                 ("train.save_freq", self.train.save_freq)):
                if value > 0 and value % per_version:
                    raise ValueError(
                        f"{field} ({value}) must be a multiple of "
                        f"require_batches x trigger_parameter_sync_step "
                        f"({self.async_.require_batches} x "
                        f"{self.async_.trigger_parameter_sync_step} = "
                        f"{per_version}); verl only counts whole weight syncs")
        # A resume without optimizer state silently restarts Adam from zero.
        # Harmless for a run that never restarts; wrong for anything long
        # enough to cross Modal's 24h timeout, which is every multi-day run.
        if (self.train.resume != "disable" and self.train.save_freq > 0
                and "optimizer" not in self.train.save_contents):
            import warnings
            warnings.warn(
                "train.resume is on but save_contents omits 'optimizer': any "
                "restart will reset Adam's moments to zero, injecting a "
                "~1000-step warmup transient at every resume. Fine if this run "
                "will never restart; add 'optimizer' for anything that might "
                "cross the 24h timeout.", stacklevel=2)
        if self.eval.enabled:
            if not self.eval.eval_file:
                raise ValueError("eval.enabled requires eval.eval_file")
            if self.train.save_freq <= 0:
                raise ValueError("eval.enabled requires train.save_freq > 0")
            if self.eval.every_steps % self.train.save_freq:
                raise ValueError(
                    f"eval.every_steps ({self.eval.every_steps}) must be a "
                    f"multiple of train.save_freq ({self.train.save_freq}): "
                    f"eval can only read checkpoints that exist")
        return self

    def resolved_system_prompt(self, root: Path) -> str | None:
        if self.data.system_prompt_file:
            return (root / self.data.system_prompt_file).read_text()
        return self.data.system_prompt


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------

def _deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _load_raw(path: Path, _seen: tuple[Path, ...] = ()) -> dict:
    """Load a YAML config, resolving `extends:` (relative to the child file)."""
    path = path.resolve()
    if path in _seen:
        raise ValueError(f"circular extends: {' -> '.join(str(p) for p in _seen + (path,))}")
    raw = yaml.safe_load(path.read_text()) or {}
    parent = raw.pop("extends", None)
    if parent is None:
        return raw
    return _deep_merge(_load_raw(path.parent / parent, _seen + (path,)), raw)


def _index_into(node: list, key: str, dotted: str) -> int:
    """Address a list element by integer index, or by its `name` field.

    Naming reward terms means a sweep says `reward.terms.length.coeff` rather
    than `reward.terms.0.coeff`, which does not silently retarget when the term
    order changes.
    """
    if key.lstrip("-").isdigit():
        return int(key)
    for i, item in enumerate(node):
        if isinstance(item, dict) and item.get("name") == key:
            return i
    names = [i.get("name") for i in node if isinstance(i, dict)]
    raise ValueError(
        f"cannot set {dotted}: no list item named {key!r} (have {names})")


def _set_dotted(container: Any, dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    node = container
    for depth, k in enumerate(keys[:-1]):
        if isinstance(node, list):
            node = node[_index_into(node, k, dotted)]
        elif isinstance(node, dict):
            nxt = node.get(k)
            if nxt is None:
                nxt = node[k] = {}
            node = nxt
        else:
            raise ValueError(
                f"cannot set {dotted}: {'.'.join(keys[:depth])} is a "
                f"{type(node).__name__}, not a mapping or list")
    last = keys[-1]
    if isinstance(node, list):
        node[_index_into(node, last, dotted)] = value
    else:
        node[last] = value


def _coerce(s: str) -> Any:
    """Parse an override value with YAML rules, so `1e-4` is a float, `true` is
    a bool, `[a,b]` is a list, and anything else stays a string."""
    try:
        return yaml.safe_load(s)
    except yaml.YAMLError:
        return s


def load(path: str | Path, overrides: dict[str, str] | None = None) -> RunConfig:
    """Load `path`, apply dotted `--set key=value` overrides, validate.

    Override keys use the YAML names, so the async block is `async.staleness_threshold`.
    """
    path = Path(path)
    raw = _load_raw(path)
    for dotted, value in (overrides or {}).items():
        _set_dotted(raw, dotted, _coerce(value))
    # A run directory is `runs/<name>/config.yaml`, so the stem would be
    # "config" for every one of them. Use the directory name instead.
    default_name = path.parent.name if path.stem == "config" else path.stem
    raw.setdefault("name", default_name)
    return RunConfig.model_validate(raw)


def dump(cfg: RunConfig) -> str:
    """Round-trip the resolved config to YAML, for archiving next to a run."""
    return yaml.safe_dump(cfg.model_dump(by_alias=True, mode="json"),
                          sort_keys=False, default_flow_style=False)
