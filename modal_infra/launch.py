"""Client side: convert datasets, upload, deploy, spawn.

`run.py train cfg.yaml` ends up here. The sequence is:

  1. convert every referenced JSONL to parquet locally (fast, and the content
     hash then covers exactly the bytes uploaded)
  2. upload to a content-addressed directory on the volume, skipping the upload
     when that exact content is already there
  3. deploy the app, so the container runs the code on disk right now
  4. spawn the training function, sized from the config

Datasets are prepared BEFORE any training function is spawned, so a sweep
uploads once instead of racing -- concurrent runs writing the same parquet is a
failure mode this project has already hit.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path

from . import data, paths
from .config import RunConfig

APP_NAME = "illegibility"
VOLUME_NAME = "illegibility"


def _conversion_params(cfg: RunConfig, root: Path) -> dict:
    # model.tokenizer, not model.path. This runs on the LAUNCHING machine, and a
    # warm-started arm's `path` is a container path on the volume that does not
    # exist here. It also keeps the dataset fingerprint tied to the tokenizer
    # rather than the weights, so warm starts reuse the uploaded parquet instead
    # of rebuilding a byte-identical copy under a new hash.
    return dict(model_path=cfg.model.tokenizer or cfg.model.path,
                max_prompt_tokens=cfg.data.max_prompt_tokens,
                system_prompt=cfg.resolved_system_prompt(root),
                enable_thinking=cfg.model.enable_thinking)


def prepare_dataset(source: Path, cfg: RunConfig, root: Path,
                    vol) -> tuple[str, dict]:
    """Convert + upload one JSONL. Returns (container dir, provenance)."""
    params = _conversion_params(cfg, root)
    dirname = data.dir_name(source, params)
    remote = f"datasets/{dirname}"
    container_dir = f"{paths.DATASETS}/{dirname}"

    existing = {e.path.rsplit("/", 1)[-1] for e in _listdir(vol, remote)}
    if {"train.parquet", "dataset.json"} <= existing:
        print(f"[data] {source} -> {container_dir} (already uploaded)")
        return container_dir, {"dir": dirname, "source": str(source),
                               "reused": True}

    with tempfile.TemporaryDirectory() as tmp:
        stats = data.build(source, tmp, **params)
        with vol.batch_upload(force=True) as batch:
            for name in ("train.parquet", "dataset.json"):
                batch.put_file(os.path.join(tmp, name), f"{remote}/{name}")
    print(f"[data] {source} -> {container_dir} ({stats.rows_out} rows, uploaded)")
    meta = asdict(stats)
    meta.update(dir=dirname, reused=False)
    return container_dir, meta


def _listdir(vol, path: str):
    try:
        return list(vol.listdir(path))
    except Exception:      # missing directory
        return []


def _prepare_all(cfgs: list[RunConfig], root: Path):
    """Convert and upload every distinct dataset across a fleet, once each."""
    import modal

    vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
    return _prepare_all_with_volume(cfgs, root, vol)


def _prepare_all_with_volume(cfgs: list[RunConfig], root: Path, vol):
    cache: dict[tuple, tuple[str, dict]] = {}
    out = []
    for cfg in cfgs:
        entry = {}
        for field, src in (("train", cfg.data.train_file),
                           ("eval", cfg.eval.eval_file if cfg.eval.enabled else None)):
            if not src:
                continue
            key = (str(Path(root / src).resolve()),
                   tuple(sorted(_conversion_params(cfg, root).items(),
                                key=lambda kv: kv[0])))
            if key not in cache:
                cache[key] = prepare_dataset(root / src, cfg, root, vol)
            entry[field] = cache[key]
        out.append(entry)
    return out


def deploy(cluster_size: int = 1):
    """Deploy the app so containers run the code on disk right now.

    Cheap (seconds, image cached) and worth doing on every launch: a deployed
    app detaches cleanly and lets the training container spawn eval by name.
    """
    import modal
    from modal.runner import deploy_app

    # Must be set before `train` is imported: the clustered decorator reads it
    # at import time (see train.CLUSTER_SIZE_ENV).
    os.environ["ILLEGIBILITY_CLUSTER_SIZE"] = str(cluster_size)
    from .app import app as modal_app
    # Importing these registers their functions on the app. evaluate must be
    # deployed for the trainer's watcher to spawn it by name.
    from . import evaluate as _evaluate  # noqa: F401
    from . import infer as _infer  # noqa: F401
    from . import train as _train

    if _train.CLUSTER_SIZE != cluster_size:
        raise SystemExit(
            f"modal_infra.train was imported before the cluster size was set "
            f"({_train.CLUSTER_SIZE} != {cluster_size}); the clustered "
            f"decorator reads it at import time. Launch from a fresh process.")

    with modal.enable_output():
        deploy_app(modal_app, name=APP_NAME)


def _warn_on_resume(cfgs: list[RunConfig]) -> None:
    """`trainer.resume_mode=auto` means reusing a run name picks up where that
    run left off. Usually what you want after a crash; never what you want when
    you meant to start a fresh arm."""
    from . import runs

    existing = {r.name: r for r in runs.list_runs()}
    for cfg in cfgs:
        prior = existing.get(cfg.name)
        if prior and prior.steps:
            print(f"[launch] NOTE: '{cfg.name}' already has checkpoints "
                  f"{prior.steps}; resume_mode=auto will CONTINUE from step "
                  f"{prior.last_step}, not start over. Use --name for a new run.")


def _sized(fn, cfg: RunConfig):
    import modal

    r = cfg.resources
    return fn.with_options(
        gpu=r.gpu_spec, cpu=r.cpu, memory=r.memory_mb,
        timeout=int(r.timeout_hours * 3600),
        # max_delay is capped at 60s by Modal.
        retries=modal.Retries(max_retries=cfg.train.max_retries,
                              initial_delay=30.0, max_delay=60.0))


CALLS_FILE = Path.home() / ".illegibility_calls.json"


def _record_call(name: str, call_id: str) -> None:
    """Persist run name -> FunctionCall id.

    Without this the id exists only in the launching terminal's scrollback, and
    there is no way to cancel a run afterwards: Modal exposes no API or CLI to
    enumerate a deployed app's in-flight calls, and stopping the CONTAINER is
    worse than useless -- max_retries fires and the run resumes from its last
    checkpoint, which for a diverged arm means resuming the dead policy.

    Cost of not having it: lam0-s1 entered the absorbing state at update ~2780
    and could not be stopped, burning 8 H200s for the remainder.
    """
    try:
        calls = json.loads(CALLS_FILE.read_text()) if CALLS_FILE.exists() else {}
    except (OSError, ValueError):
        calls = {}
    calls[name] = call_id
    try:
        CALLS_FILE.write_text(json.dumps(calls, indent=2, sort_keys=True))
    except OSError:
        pass          # never fail a launch over bookkeeping


def stop(name: str) -> None:
    """Cancel a launched run by name, using the id recorded at launch."""
    import modal

    try:
        calls = json.loads(CALLS_FILE.read_text())
    except (OSError, ValueError):
        raise SystemExit(f"no launch record at {CALLS_FILE}; nothing to stop")
    if name not in calls:
        raise SystemExit(
            f"no recorded call for {name!r}. Known: {sorted(calls)}\n"
            f"Runs launched before this file existed cannot be stopped by name.")
    modal.FunctionCall.from_id(calls[name]).cancel()
    print(f"[stop] cancelled {name} ({calls[name]})")


def train_many(cfgs: list[RunConfig], root: Path,
               detach: bool = True) -> list[tuple[str, str]]:
    """Returns [(run_name, function_call_id)] so a caller can bound
    concurrency; empty when attached, which spawns nothing."""
    import modal

    names = [c.name for c in cfgs]
    if len(set(names)) != len(names):
        raise SystemExit(f"duplicate run names: {names}")

    sizes = {c.resources.nodes for c in cfgs}
    if len(sizes) > 1:
        raise SystemExit(
            f"a single launch cannot mix container-cluster sizes {sorted(sizes)}: "
            f"the size is fixed at deploy time. Launch them separately.")
    cluster_size = sizes.pop()

    if cluster_size > 1:
        # Before deploy: deploying the clustered function on a workspace without
        # RDMA fails with a confusing PermissionDeniedError instead of this.
        raise SystemExit(
            "multi-container launch is schema-only and untested. The pieces "
            "are in place (train_clustered + Ray bootstrap), but it needs RDMA "
            "enabled on the workspace; validate a single-container run first, "
            "then remove this guard.")

    _warn_on_resume(cfgs)
    datasets = _prepare_all(cfgs, root)
    deploy(cluster_size)

    fn = modal.Function.from_name(APP_NAME, "train")
    if not detach:
        if len(cfgs) > 1:
            raise SystemExit("--no-detach streams one run's logs; pass a single config")
        cfg, ds = cfgs[0], datasets[0]
        print(f"[launch] {cfg.name} (attached; Ctrl-C kills the run)")
        with modal.enable_output():
            _sized(fn, cfg).remote(
                cfg_json=cfg.model_dump(by_alias=True, mode="json"),
                data_dir=ds["train"][0],
                dataset_meta={k: v[1] for k, v in ds.items()})
        return []

    launched: list[tuple[str, str]] = []
    for cfg, ds in zip(cfgs, datasets):
        call = _sized(fn, cfg).spawn(
            cfg_json=cfg.model_dump(by_alias=True, mode="json"),
            data_dir=ds["train"][0],
            dataset_meta={k: v[1] for k, v in ds.items()},
        )
        print(f"[launch] {cfg.name}: {call.object_id}  "
              f"({cfg.resources.gpu_spec}, {cfg.train.updates} updates)")
        launched.append((cfg.name, call.object_id))
        _record_call(cfg.name, call.object_id)
    print(f"\n{len(cfgs)} run(s) launched. Logs: modal app logs {APP_NAME}")
    return launched


def train(cfg: RunConfig, root: Path,
          detach: bool = True) -> list[tuple[str, str]]:
    return train_many([cfg], root=root, detach=detach)


def clean_optimizer_states(run: str, keep: int = 0, dry_run: bool = False) -> None:
    """Delete `optim_*` shards from a finished run's checkpoints on the volume.

    Weights and extra_state are left alone: they are what every eval, merge and
    legibility pass reads. Only the optimizer moments go, and they are useless
    once the run will not be resumed.
    """
    import modal

    from . import paths

    vol = modal.Volume.from_name(VOLUME_NAME)
    prefix = f"runs/{run}"
    steps = set()
    for e in vol.listdir(prefix, recursive=False):
        name = e.path.rsplit("/", 1)[-1]
        if name.startswith("global_step_") and name[12:].isdigit():
            steps.add(int(name[12:]))
    if not steps:
        print(f"{run}: no checkpoints on the volume")
        return
    doomed = sorted(steps)[:-keep] if keep else sorted(steps)
    freed, n = 0, 0
    for step in doomed:
        d = f"{prefix}/global_step_{step}/actor"
        try:
            entries = list(vol.listdir(d, recursive=False))
        except Exception:
            continue
        for e in entries:
            fname = e.path.rsplit("/", 1)[-1]
            if not fname.startswith("optim_"):
                continue
            freed += getattr(e, "size", 0) or 0
            n += 1
            if dry_run:
                print(f"  would delete {e.path}")
            else:
                vol.remove_file(e.path)
    verb = "would free" if dry_run else "freed"
    print(f"{run}: {verb} {n} optimizer shard(s), {freed / 1e9:.1f} GB "
          f"(kept the newest {keep})" if keep else
          f"{run}: {verb} {n} optimizer shard(s), {freed / 1e9:.1f} GB")
