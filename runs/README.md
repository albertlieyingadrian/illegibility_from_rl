# runs/

One directory per experiment, each holding a `config.yaml` that
`extends: ../../modal_infra/configs/base.yaml` and overrides only what it
changes. The directory name becomes the run name on the volume.

    python run.py train runs/main-lam1e4-5k     # or .../config.yaml
    python run.py logs main-lam1e4-5k -f
    python run.py list
    python run.py clean <run> [--keep N]        # reclaim optimizer shards

Keep the diff from base minimal, and write down what the arm is testing and what
it is being compared against -- an arm whose control is unstated is an arm whose
result cannot be read later.

## Sweeps

For more than one arm, copy `TEMPLATE-sweep.py`:

    mkdir runs/my-sweep && cp runs/TEMPLATE-sweep.py runs/my-sweep/sweep.py
    $EDITOR runs/my-sweep/sweep.py          # edit HEADER and SWEEP_AXES
    python runs/my-sweep/sweep.py --dry-run
    python runs/my-sweep/sweep.py --max-parallel 6

Every combination gets its own `runs/my-sweep/<arm>/config.yaml`, which
`run.py train` can be pointed at later to reproduce that exact arm. An axis is a
list of DICTS, so keys that only make sense together travel together -- `dppo_tv`
is four coupled keys, and a cartesian product over them independently would be
16 arms of which 15 are nonsense.

`run.py sweep --grid k=v1,v2` still exists and is fine for one scalar axis, but
it builds configs in memory: the only record of an arm is the copy the run itself
writes to the volume, and it cannot couple keys.

`--max-parallel N` holds at most N arms in flight and submits the rest as slots
free up. Two reasons to use it: GPU cost (each arm is a whole 8-GPU container),
and measurement contamination -- twelve concurrent arms once made the wall-clock
spread WITHIN a condition (295/287/154 upd/h) exceed the spread between
conditions.

The catch: our launches are detached Modal calls that return immediately, so
bounding needs polling, and that keeps the sweep process alive for the whole
run. Kill it and the unlaunched arms never go. Default 0 submits everything and
exits, which is the robust mode -- prefer it unless you are measuring speed or
short of GPUs, and use tmux/nohup if you do bound it.

## Findings

| file | what it settles |
|---|---|
| `SWEEP-async.md` | concurrency vs staleness; sync frequency is worth 1.34x at fixed k |
| `FIX-STUDY.md` | dppo_tv removes the k=23 divergence; bypass_mode=False causes it |
| `T4-STUDY.md` | k=5 diverges 2/3, and 240 updates cannot see it; resume verified |
| `SPEED-SUBSET.md` | the control wins; no-grad-checkpointing OOMs; retractions |
| `BATCH-SHAPE.md` | gradient noise is 1/sqrt(completions), independent of the split |

Horizon: use **480 updates minimum** for anything claiming stability. Both k=5
divergences began after update 240, and over the first 240 those seeds sat inside
the healthy grad_norm band.
