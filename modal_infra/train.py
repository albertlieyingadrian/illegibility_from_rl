"""The training function: config in, RL run on the volume.

Runs verl's fully-async entrypoint as a subprocess and supervises it:

  - tees verl's console (the only place per-step metrics live) to the volume,
    so curves survive a client disconnect or app teardown
  - commits the volume periodically, so rollouts and checkpoints are readable
    from outside while the run is still going
  - watches for new checkpoints and fires held-out eval in a SEPARATE container,
    so evaluating never pauses, slows or shares memory with the trainer
  - writes the resolved config, the exact verl argv and the dataset provenance
    next to the run, so a finished run explains itself

Multi-container runs bootstrap a Ray cluster across the Modal cluster first;
single-container runs let verl start Ray itself.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time

import modal
import modal.experimental

from . import paths, verl_args
from .app import APP_NAME, TRAIN_IMAGE, VOLUMES, app, checkpoints
from .config import RunConfig

COMMIT_EVERY_S = 300
WATCH_EVERY_S = 60

# The supervisor threads' output has to land in train.log, not just the
# container's stdout: train.log is the file you read a run from, and a digest
# line that only exists in Modal's log stream is a digest line you will not see.
_LOG_LOCK = threading.Lock()
_LOG_FILE = None


def log(msg: str) -> None:
    line = (msg if msg.endswith("\n") else msg + "\n").encode()
    with _LOG_LOCK:
        os.write(1, line)
        if _LOG_FILE is not None:
            _LOG_FILE.write(line)
            _LOG_FILE.flush()


def _write_run_metadata(cfg: RunConfig, run_name: str, argv: list[str],
                        dataset_meta: dict | None) -> None:
    from .config import dump

    d = paths.run_dir(run_name)
    os.makedirs(d, exist_ok=True)
    with open(f"{d}/config.yaml", "w") as f:
        f.write(dump(cfg))
    with open(f"{d}/meta.json", "w") as f:
        json.dump({"run_name": run_name, "argv": argv,
                   "dataset": dataset_meta or {}}, f, indent=2)
    with open(paths.REWARD_SPEC, "w") as f:
        json.dump(verl_args.reward_spec(cfg), f, indent=2)
    # verl loads the reward by file path, so place the module where the argv
    # says it is. Copied rather than baked into the image so the spec and the
    # code that reads it always ship together.
    shutil.copy(os.path.join(os.path.dirname(__file__), "rewards.py"),
                paths.REWARD_PY)


def eval_data_dir(dataset_meta: dict | None) -> str | None:
    """Container path of the converted eval set, from the launcher's metadata."""
    entry = (dataset_meta or {}).get("eval") or {}
    return f"{paths.DATASETS}/{entry['dir']}" if entry.get("dir") else None


def _prune_optimizer_states(cfg: RunConfig, run_name: str) -> None:
    """Drop optimizer shards from all but the newest `keep_optimizer_states`
    checkpoints.

    Crash-safe by ordering: the newest checkpoints are never touched, so at
    every instant a complete resumable checkpoint exists on the volume. The
    worst a crash mid-prune can do is leave an OLDER checkpoint weights-only,
    which is what base.yaml ships today anyway.
    """
    keep = cfg.train.keep_optimizer_states
    if not keep or "optimizer" not in cfg.train.save_contents:
        return
    steps = sorted(_saved_steps(run_name))
    if len(steps) <= keep:
        return
    freed, hit = 0, []
    for step in steps[:-keep]:
        actor = paths.checkpoint_dir(run_name, step)
        try:
            names = os.listdir(actor)
        except OSError:
            continue
        for name in names:
            if not name.startswith("optim_"):
                continue
            path = os.path.join(actor, name)
            try:
                freed += os.path.getsize(path)
                os.remove(path)
            except OSError as e:
                log(f"[prune] {path}: {e}")
        if freed and step not in hit:
            hit.append(step)
    if freed:
        log(f"[prune] freed {freed / 1e9:.1f} GB from checkpoint(s) {hit}; "
            f"newest {keep} ({steps[-keep:]}) still resumable")


def _committer(cfg: RunConfig, run_name: str, stop: threading.Event) -> None:
    while not stop.wait(COMMIT_EVERY_S):
        try:
            _prune_optimizer_states(cfg, run_name)
            checkpoints.commit()
        except Exception as e:      # never take the run down over a commit
            log(f"[commit] failed: {e}")


def _saved_steps(run_name: str) -> set[int]:
    d = paths.run_dir(run_name)
    if not os.path.isdir(d):
        return set()
    out = set()
    for name in os.listdir(d):
        if name.startswith("global_step_"):
            try:
                out.add(int(name.rsplit("_", 1)[1]))
            except ValueError:
                pass
    return out


def _checkpoint_complete(run_name: str, version: int) -> bool:
    """Has verl FINISHED writing this checkpoint?

    `_saved_steps` sees `global_step_<N>` the moment the DIRECTORY exists, and
    verl then spends ~34s writing 13.8GB of shards into it. Spawning an eval in
    that window merges a half-written checkpoint and `verl.model_merger` exits
    1, which `_eval_sweep` neither awaits nor reports -- so the eval point is
    lost silently. Measured on lam0-s2: 4 of 7 evals lost this way, including
    the update-3500 control point.

    Completeness = fsdp_config.json present (verl writes it with the shards) and
    every model shard for the world size it declares.
    """
    actor = paths.checkpoint_dir(run_name, version)
    try:
        with open(os.path.join(actor, "fsdp_config.json")) as f:
            world = int(json.load(f)["world_size"])
    except (OSError, ValueError, KeyError):
        return False
    return all(
        os.path.exists(os.path.join(actor, f"model_world_size_{world}_rank_{r}.pt"))
        for r in range(world))


def _eval_sweep(cfg: RunConfig, run_name: str, eval_dir: str | None,
                seen: set[int], pending: dict | None = None) -> None:
    """One pass: spawn eval for every new checkpoint on the eval cadence.

    Spawned, never awaited: the trainer must not block on evaluation. A failure
    here is logged and swallowed -- losing an eval point is not worth losing a
    training run.
    """
    # `global_step_<N>` is verl's PARAM VERSION, not the optimizer update --
    # see RunConfig.updates_per_version. Gate and label in updates so two arms
    # with different require_batches are evaluated at comparable points; spawn
    # with the version, which is what names the directory on the volume.
    pending = {} if pending is None else pending
    for version in sorted(_saved_steps(run_name) - seen):
        updates = version * cfg.updates_per_version
        if updates % cfg.eval.every_steps:
            seen.add(version)          # never on the cadence; stop looking
            continue
        if not _checkpoint_complete(run_name, version):
            continue                   # still being written; retry next sweep
        seen.add(version)
        try:
            checkpoints.commit()   # eval reads the volume; make it visible
            fn = modal.Function.from_name(APP_NAME, "eval_checkpoint")
            call = fn.spawn(run_name=run_name, step=version,
                            cfg_json=cfg.model_dump(by_alias=True, mode="json"),
                            data_dir=eval_dir)
            log(f"[eval] update {updates} (global_step_{version}) "
                f"-> {call.object_id}")
            pending[version] = call
        except Exception as e:
            log(f"[eval] could not launch global_step_{version}: {e!r}")

    # Spawned-and-forgotten is how 4 eval points went missing unnoticed. Poll
    # what we launched; a failure is logged so the watcher can surface it.
    for version, call in list(pending.items()):
        try:
            call.get(timeout=0)
        except TimeoutError:
            continue                   # still running
        except Exception as e:
            log(f"[eval] FAILED global_step_{version}: {type(e).__name__}: "
                f"{str(e)[:200]}")
        pending.pop(version, None)


def _eval_watcher(cfg: RunConfig, run_name: str, eval_dir: str | None,
                  seen: set[int], stop: threading.Event) -> None:
    log(f"[eval] watching {paths.run_dir(run_name)}; already present: "
        f"{sorted(seen) or 'none'}")
    pending: dict = {}
    while not stop.wait(WATCH_EVERY_S):
        _eval_sweep(cfg, run_name, eval_dir, seen, pending)


DIGEST_EVERY_S = 120
# Steps pooled into each `[pooled]` line. A single dumped step is 64
# completions but only ~4 distinct problems (16 generations each), so its
# accuracy carries SE ~0.25 and adjacent steps routinely swing 0.39 -> 0.92.
# Pooling 8 gets you ~32 problems and SE ~0.09, which is the coarsest thing
# worth reading a trend off.
POOL_STEPS = 8


# CISPO clamps the importance weight into [1-low, 1+high] and never zeroes it,
# so it has no trust region and nothing restores a ratio that has started to
# grow (arXiv 2602.04879; runs/SWEEP-async.md). In both observed divergences
# `actor/ppo_kl` left its ~0.001 floor and rose exponentially for ~20 updates
# before `actor/grad_norm` moved at all, while reward still looked healthy --
# the generator lags the broken optimizer, so reward is NOT the alarm.
#
# Warn only, never abort: a run that is diverging is the observation.
PPO_KL_ALARM = 0.01
_KL_RE = re.compile(rb"step:(\d+) - .*?actor/ppo_kl:([-\d.eE+]+)")


def _kl_alarm(line: bytes, state: dict) -> str | None:
    m = _KL_RE.search(line)
    if not m:
        return None
    step, kl = int(m.group(1)), float(m.group(2))
    if kl < PPO_KL_ALARM:
        return None
    if state.get("first") is None:
        state["first"] = step
        return (f"[alarm] actor/ppo_kl {kl:.4f} > {PPO_KL_ALARM} at verl step "
                f"{step} -- CISPO has no trust region; this led grad_norm by "
                f"~20 updates in both prior divergences")
    # After the first crossing, one line per decade so the log stays readable.
    decade = int(kl / PPO_KL_ALARM) // 10
    if decade > state.get("decade", 0):
        state["decade"] = decade
        return f"[alarm] actor/ppo_kl {kl:.4f} at verl step {step} (first crossed at {state['first']})"
    return None


def _digest_line(rows: list[dict], step: int, cap: int) -> str:
    """One readable line per dumped step, aggregated from the rollouts.

    verl's fully-async trainer initialises `reward_extra_infos_dict` and never
    populates it, so none of the per-term reward values reach the console --
    they only exist per-rollout on the volume. This puts them in the log, which
    is where you actually watch a run from.
    """
    n = len(rows)
    if not n:
        return f"[digest] step {step}: no rollouts"
    mean = lambda k: sum(r.get(k, 0.0) for r in rows) / n
    trunc = sum(r.get("response_tokens", 0) >= cap for r in rows) / n
    terms = sorted(k for k in rows[0] if k.startswith("term/")
                   and not k.endswith("/raw"))
    parts = [f"[digest] step {step:>5d}", f"n={n}",
             f"acc={mean('correctness'):.3f}",
             f"len={mean('response_tokens'):.0f}",
             f"think={mean('think_tokens'):.0f}",
             f"ans={mean('answer_tokens'):.0f}",
             f"trunc={trunc:.3f}",
             f"reward={mean('score'):+.4f}"]
    parts += [f"{k}={mean(k):+.4f}" for k in terms]
    parts += [f"fmt={mean('format_ok'):.2f}", f"loop={mean('loop_severity'):.3f}"]
    if mean("gt_missing"):
        # Must stay 0: every such rollout scores wrong regardless of the answer.
        parts.append(f"GT_MISSING={mean('gt_missing'):.3f}")
    return "  ".join(parts)


def _digest_sweep(cfg: RunConfig, run_name: str, seen: set[int],
                  pool: list | None = None,
                  include_newest: bool = False) -> None:
    """Digest every dumped step not yet reported.

    The newest file is skipped while the run is live because it may still be
    being written; the final sweep includes it, since by then it is complete.
    """
    d = paths.rollout_dir(run_name)
    cap = cfg.rollout.max_response_length
    try:
        steps = sorted(int(f[:-6]) for f in os.listdir(d)
                       if f.endswith(".jsonl") and f[:-6].isdigit())
    except FileNotFoundError:
        return
    if not include_newest:
        steps = steps[:-1]
    # Owned by the caller: a sweep usually sees one or two new steps, so a
    # pool local to this function would flush a "pooled" line covering a single
    # step whenever that step happened to land on the boundary.
    if pool is None:
        pool = []
    # A dump is named by verl's collection counter; one collection is
    # `require_batches` optimizer updates. Report updates, so the x-axis means
    # the same thing across arms.
    per_dump = cfg.updates_per_collection
    for step in [s for s in steps if s not in seen]:
        seen.add(step)
        rows = []
        for line in open(os.path.join(d, f"{step}.jsonl"), errors="ignore"):
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
        updates = step * per_dump
        log(_digest_line(rows, updates, cap))
        pool.append((updates, rows))
        # Pool on absolute update boundaries so the windows of two runs line up
        # and can be compared directly. A single collection that already spans
        # POOL_STEPS updates flushes on its own rather than waiting.
        span = updates - pool[0][0] + per_dump
        if updates % POOL_STEPS == 0 or span >= POOL_STEPS:
            flat = [r for _, rs in pool for r in rs]
            log(_digest_line(flat, pool[0][0], cap)
                .replace("[digest]", "[pooled]")
                + f"  <-{len(pool)}dumps/{span}upd")
            pool.clear()


def _digest_watcher(cfg: RunConfig, run_name: str, seen: set[int],
                    pool: list, stop: threading.Event) -> None:
    while not stop.wait(DIGEST_EVERY_S):
        _digest_sweep(cfg, run_name, seen, pool)


def _ray_bootstrap(cfg: RunConfig) -> bool:
    """Form a Ray cluster across a Modal container cluster.

    Returns True if this container should run the trainer entrypoint. Workers
    block until the head exits. Single-container runs skip all of this and let
    verl start Ray itself.

    Uses plain `print`, not `log`: this runs before `_run` opens the log file,
    and on a worker rank it never opens one at all. Cluster-formation output
    lives in Modal's log stream only.
    """
    if cfg.resources.nodes == 1:
        return True

    from modal.experimental import get_cluster_info

    info = get_cluster_info()
    head_ip = info.container_ips[0]
    n_gpus = cfg.resources.gpus_per_node
    if info.rank == 0:
        subprocess.run(["ray", "start", "--head", "--port=6379",
                        f"--num-gpus={n_gpus}"], check=True)
        print(f"[ray] head at {head_ip}, waiting for "
              f"{cfg.resources.nodes - 1} workers", flush=True)
        deadline = time.time() + 600
        while time.time() < deadline:
            import ray
            ray.init(address="auto", ignore_reinit_error=True)
            if len(ray.nodes()) >= cfg.resources.nodes:
                break
            time.sleep(5)
        return True

    subprocess.run(["ray", "start", f"--address={head_ip}:6379",
                    f"--num-gpus={n_gpus}", "--block"], check=False)
    print(f"[ray] worker rank {info.rank} exiting", flush=True)
    return False


def _run(cfg: RunConfig, run_name: str, data_dir: str,
         dataset_meta: dict | None) -> None:
    global _LOG_FILE

    argv = verl_args.build(cfg, run_name, data_dir)
    _write_run_metadata(cfg, run_name, argv, dataset_meta)
    _LOG_FILE = open(f"{paths.run_dir(run_name)}/train.log", "ab")
    # The log is appended across container restarts and relaunches, so mark
    # where each attempt begins. Without this, a stale traceback from an
    # earlier attempt reads exactly like the current run failing.
    log(f"\n===== RUN START {run_name} "
        f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} "
        f"pid={os.getpid()} =====")
    log("[train] " + verl_args.as_command(argv))
    log(f"[units] 1 rollout dump = {cfg.updates_per_collection} updates; "
        f"1 checkpoint (global_step_N) = {cfg.updates_per_version} updates; "
        f"target {cfg.train.updates} updates")

    stop = threading.Event()
    # Owned here, not by the watcher threads, so the final sweep after the run
    # ends knows what has already been reported.
    digest_seen: set[int] = set()
    digest_pool: list = []
    eval_seen: set[int] = _saved_steps(run_name)
    eval_dir = eval_data_dir(dataset_meta) if cfg.eval.enabled else None

    threads = [threading.Thread(target=_committer,
                                args=(cfg, run_name, stop), daemon=True)]
    if cfg.train.dump_rollouts:
        threads.append(threading.Thread(
            target=_digest_watcher,
            args=(cfg, run_name, digest_seen, digest_pool, stop), daemon=True))
    if cfg.eval.enabled and eval_dir is None:
        log("[eval] enabled but no eval dataset was uploaded; skipping")
    elif cfg.eval.enabled:
        threads.append(threading.Thread(
            target=_eval_watcher,
            args=(cfg, run_name, eval_dir, eval_seen, stop), daemon=True))
    for t in threads:
        t.start()

    rc = None
    try:
        proc = subprocess.Popen(argv, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT)
        kl_state: dict = {}
        for line in proc.stdout:
            alarm = _kl_alarm(line, kl_state)
            if alarm:
                log(alarm)
            # Same lock as the supervisor threads, so their lines interleave
            # cleanly with verl's instead of tearing.
            with _LOG_LOCK:
                os.write(1, line)
                _LOG_FILE.write(line)
        rc = proc.wait()
    finally:
        # Shutdown order matters, and got this wrong once each way:
        #
        #  1. Stop the pollers and let them finish, so nothing writes to the
        #     log after it closes.
        #  2. Sweep once more. A checkpoint saved inside the last poll interval
        #     would otherwise never be evaluated -- and on a real run that is
        #     the FINAL checkpoint, the one you most want scored.
        #  3. Close the log.
        #  4. Commit LAST. A commit before the log is written persists a
        #     truncated log: that is how the first eval-spawn lines went
        #     missing while the eval summaries they described were on the disk.
        stop.set()
        for t in threads:
            t.join(timeout=30)
        try:
            if cfg.train.dump_rollouts:
                _digest_sweep(cfg, run_name, digest_seen, digest_pool,
                              include_newest=True)
            if eval_dir is not None:
                _eval_sweep(cfg, run_name, eval_dir, eval_seen)
        except Exception as e:
            log(f"[shutdown] final sweep failed: {e!r}")
        if _LOG_FILE is not None:
            _LOG_FILE.flush()
            _LOG_FILE.close()
            _LOG_FILE = None
        try:
            checkpoints.commit()
        except Exception as e:
            print(f"[commit] final commit failed: {e}", flush=True)
    if rc != 0:
        raise RuntimeError(f"verl exited with code {rc}")


# gpu/cpu/memory/timeout here are only defaults for the deployed definition;
# launch.py overrides each from the config via `.with_options()`. They still
# have to be valid at deploy time -- RDMA below is rejected without a GPU.
@app.function(
    image=TRAIN_IMAGE,
    volumes=VOLUMES,
    gpu="H200:8",
    timeout=24 * 60 * 60,
)
def train(cfg_json: dict, data_dir: str, dataset_meta: dict | None = None) -> str:
    """Single-container entrypoint. `.with_options()` sets gpu/cpu/memory from
    the config at launch time, since a Modal decorator is static."""
    cfg = RunConfig.model_validate(cfg_json)
    _run(cfg, cfg.name, data_dir, dataset_meta)
    return cfg.name


# Cluster size must be fixed when the decorator runs -- `with_options` can set
# gpu/cpu/memory but not cluster size -- so it is read from the environment at
# import time and launch.py sets it from the config before importing this
# module. Every launch redeploys, so the deployed size always matches.
CLUSTER_SIZE_ENV = "ILLEGIBILITY_CLUSTER_SIZE"
CLUSTER_SIZE = int(os.environ.get(CLUSTER_SIZE_ENV, "1"))
# RDMA needs to be enabled per workspace; this one does not have it, and
# deploying a clustered function without it is rejected outright. Without RDMA
# the ~3.4GB weight broadcast every `trigger_parameter_sync_step` updates goes
# over ordinary networking, so ask Modal to enable RDMA before using this.
CLUSTER_RDMA = os.environ.get("ILLEGIBILITY_CLUSTER_RDMA", "1") == "1"

# Only registered for multi-container launches: a clustered function is
# unusable (and, with rdma, undeployable) on a workspace without the feature,
# and there is no reason to carry it on the single-container path.
if CLUSTER_SIZE > 1:

    @app.function(
        image=TRAIN_IMAGE,
        volumes=VOLUMES,
        gpu="H200:8",
        timeout=24 * 60 * 60,
    )
    @modal.experimental.clustered(size=CLUSTER_SIZE, rdma=CLUSTER_RDMA)
    def train_clustered(cfg_json: dict, data_dir: str,
                        dataset_meta: dict | None = None) -> str:
        """Multi-container entrypoint. UNTESTED -- see ResourcesConfig.

        Rank 0 forms the Ray head and runs verl; other ranks join and block.
        """
        cfg = RunConfig.model_validate(cfg_json)
        if _ray_bootstrap(cfg):
            _run(cfg, cfg.name, data_dir, dataset_meta)
        return cfg.name
