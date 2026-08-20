# modal_infra

Config-driven async RL on Modal. One YAML file fully determines a run.

```bash
python run.py train configs/base.yaml              # launch (detached)
python run.py train base --set actor.lr=2e-6 --name lr2e6
python run.py train base --dry-run                 # resolved config + exact verl command
python run.py sweep base --grid reward.terms.length.coeff=0,1e-4,1.5e-4
python run.py list                                 # runs on the volume
python run.py logs <run> -f                        # follow the training log
```

`--set` and `--grid` take dotted paths into the YAML. Values parse with YAML
rules, so `1e-4` is a float and `true` is a bool. Reward terms are addressable
by name (`reward.terms.length.coeff`) as well as index.

## Layout

| file | role |
|---|---|
| `config.py` | pydantic schema; every default is a measured result, with the evidence in a comment |
| `verl_args.py` | config -> verl argv (no modal import, so it is unit-testable) |
| `data.py` | JSONL -> verl parquet, content-addressed |
| `rewards.py` | scorer + reward-term registries; shipped into the container |
| `app.py` | the Modal app: images and volumes |
| `train.py` | the training function and its supervision threads |
| `launch.py` | client side: convert, upload, deploy, spawn |
| `checkpoints.py` | model refs; FSDP -> HuggingFace merge, cached and locked |
| `infer.py` | warm vLLM engine on any checkpoint, plus `generate()` |
| `evaluate.py` | held-out eval in its own container |
| `runs.py` | read runs and logs off the volume |
| `paths.py` | container paths, in one place |
| `scripts/` | one-off dataset builders |

## Datasets

Built offline, referenced by path. One JSON object per line:

```json
{"messages": [{"role": "system", "content": "..."},
              {"role": "user", "content": "..."}],
 "ground_truth": "42",
 "extra_info": {"index": 17}}
```

`messages` carries its own system prompt; `data.system_prompt` overrides it for
every row, and `""` strips it. Build the olympiads set with:

```bash
python modal_infra/scripts/build_olympiads.py --out datasets/olympiads_int_v2
```

Converted parquet lands at `datasets/<name>-<sha8>/` on the volume, hashed over
the source bytes *and* the conversion parameters, so editing a dataset gets a
new directory automatically. A sweep converts and uploads once, before any
trainer is spawned.

## Rewards

`reward = scorer - sum(coeff * term)`. Both are registries in `rewards.py`:

```yaml
reward:
  scorer: boxed_int
  terms:
    - name: length
      type: token_length
      field: response
      coeff: 1.0e-4
```

Every term is logged as `term/<name>` (signed contribution) and
`term/<name>/raw`. A term may be `async` — verl's reward loop awaits the
entrypoint and scores trajectories concurrently with generation, so a judge
model does not block the trainer. `verl_args` picks `compute_score` vs
`compute_score_async` automatically.

## GPUs

verl wants four numbers; Modal wants identical containers. The container count
is **derived** as total GPUs / `gpus_per_node`.

```yaml
resources:
  gpus_per_node: 8      # Modal caps a container at 8
  rollout_nodes: 1
  rollout_gpus: 6       # generator GPUs per rollout node
  train_nodes: 1
  train_gpus: 2         # trainer GPUs per train node
```

That is 8 GPUs = 1 container, the only tested path. `rollout_nodes: 2` with
`rollout_gpus: 8` and `train_gpus: 8` is 24 GPUs across 3 containers; the
schema and the Ray bootstrap support it, but it is **untested** and needs RDMA
enabled on the workspace (weight sync broadcasts the full policy every update).

## Inference on a checkpoint

A model reference is `<run>:<step>`, `<run>:latest`, a HuggingFace id, or a
path. Checkpoints are merged from FSDP shards to HuggingFace format on first
use and cached on the volume, so only the first call pays; the merge is guarded
by an atomic lock and marked `.done` last, so concurrent containers cannot race
and a crashed merge is not mistaken for a finished one.

```bash
python run.py infer --model s26-lam0:1600 --prompt "What is 2+2?"
python run.py infer --model s26-lam0:latest --prompts qs.jsonl --out out.jsonl
```

```python
from modal_infra.infer import generate
out = generate("s26-lam0:1600", ["What is 2+2?"], max_tokens=4096)
```

Results are cached on local disk keyed by (model, messages, sampling).

## Reading a live run

`train.log` carries verl's console plus a supervisor digest, one line per
dumped step:

```
[digest] step  1200  n=64  acc=0.688  len=2243  think=2180  ans=63  trunc=0.004
         reward=-0.1614  term/answer_length=-0.1260  term/length=-0.2243  fmt=1.00  loop=0.010
```

This exists because verl's fully-async trainer initialises
`reward_extra_infos_dict` and never populates it, so no per-term reward value
reaches the console on its own. `GT_MISSING` appears if any rollout arrives
without ground truth -- every one of those scores wrong regardless of what the
model wrote.

## Eval

Out-of-band by construction: a separate container with its own GPU and vLLM,
reading the checkpoint volume only. The trainer's watcher thread spawns it as
checkpoints appear and never waits on it. `eval.every_steps` must be a multiple
of `train.save_freq` — eval can only read checkpoints that exist.

## What a run leaves behind

```
runs/<name>/
  config.yaml        the resolved config
  meta.json          exact verl argv + dataset provenance
  train.log          verl's console, appended across attempts (see RUN START banners)
  rollouts/<step>.jsonl
  global_step_<N>/   FSDP shards, weights only
  eval/
```
