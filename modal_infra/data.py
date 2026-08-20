"""Prompt datasets: JSONL in, verl parquet out.

Datasets are built offline by whatever script you like and referenced by path,
so sweeping over datasets needs no code change. The authoring format is one
JSON object per line:

    {"messages": [{"role": "system", ...}, {"role": "user", ...}],
     "ground_truth": "42",
     "extra_info": {"index": 17}}

`messages` carries its own system prompt; a config-level `data.system_prompt`
overrides it for every row (and `""` strips it).

Two things here are deliberate rather than incidental:

*Validation is strict.* Unknown top-level keys are an error, not ignored. A
dataset that is silently missing a field produces a run that trains on
something other than what you think, which is the single most expensive class
of bug in this project's history.

*Output dirs are content-addressed*, `<name>-<sha8>` over the source bytes AND
the conversion parameters. Editing a dataset gets you a new directory
automatically. The old prep keyed off "does train.parquet exist", so changing
the filter silently reused the previous pool.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator

ROW_KEYS = {"messages", "ground_truth", "extra_info", "data_source", "agent_name"}
ROLES = {"system", "user", "assistant"}


class DatasetError(ValueError):
    """Raised with the offending line number, because a 4,000-row file needs it."""


@dataclass
class BuildStats:
    source: str
    rows_in: int = 0
    rows_out: int = 0
    dropped_overlong: int = 0
    max_prompt_tokens_seen: int = 0
    params: dict[str, Any] = field(default_factory=dict)
    fingerprint: str = ""
    git_sha: str = ""

    @property
    def drop_frac(self) -> float:
        return self.dropped_overlong / self.rows_in if self.rows_in else 0.0


def read_jsonl(path: str | Path) -> Iterator[tuple[int, dict]]:
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield lineno, json.loads(line)
            except json.JSONDecodeError as e:
                raise DatasetError(f"{path}:{lineno}: bad JSON: {e}") from e


def validate_row(row: dict, lineno: int, path: str | Path) -> None:
    where = f"{path}:{lineno}"
    unknown = set(row) - ROW_KEYS
    if unknown:
        raise DatasetError(f"{where}: unknown keys {sorted(unknown)}; "
                           f"allowed: {sorted(ROW_KEYS)}")
    msgs = row.get("messages")
    if not isinstance(msgs, list) or not msgs:
        raise DatasetError(f"{where}: 'messages' must be a non-empty list")
    for i, m in enumerate(msgs):
        if not isinstance(m, dict) or set(m) - {"role", "content"}:
            raise DatasetError(f"{where}: messages[{i}] must be "
                               f"{{'role', 'content'}}, got {m!r}")
        if m.get("role") not in ROLES:
            raise DatasetError(f"{where}: messages[{i}].role={m.get('role')!r} "
                               f"not in {sorted(ROLES)}")
        if not isinstance(m.get("content"), str):
            raise DatasetError(f"{where}: messages[{i}].content must be a string")
    sys_at = [i for i, m in enumerate(msgs) if m["role"] == "system"]
    if len(sys_at) > 1 or (sys_at and sys_at[0] != 0):
        raise DatasetError(f"{where}: at most one system message, and it must "
                           f"be first (found at {sys_at})")
    if msgs[-1]["role"] != "user":
        raise DatasetError(f"{where}: last message must be 'user' so the model "
                           f"has something to answer (got {msgs[-1]['role']!r})")
    if row.get("ground_truth") is None:
        raise DatasetError(f"{where}: 'ground_truth' is required")
    if "extra_info" in row and not isinstance(row["extra_info"], dict):
        raise DatasetError(f"{where}: 'extra_info' must be an object")


def n_prompt_tokens(tok, messages: list[dict], enable_thinking: bool) -> int:
    """Rendered prompt length, across transformers versions.

    transformers 4.x returns a bare list of ids from `apply_chat_template(
    tokenize=True)`; 5.x returns a BatchEncoding, so `len()` on it silently
    gives 2 (the key count) instead of the token count. Conversion runs locally
    (5.x) while the training image is on 4.x, so both shapes have to work.
    """
    out = tok.apply_chat_template(messages, add_generation_prompt=True,
                                  tokenize=True, enable_thinking=enable_thinking)
    if hasattr(out, "keys"):
        out = out["input_ids"]
    if len(out) and isinstance(out[0], (list, tuple)):
        out = out[0]        # batched shape
    return len(out)


def apply_system_prompt(messages: list[dict], override: str | None) -> list[dict]:
    """None leaves the row alone; "" strips the system message; a string
    replaces or inserts it."""
    if override is None:
        return messages
    body = [m for m in messages if m["role"] != "system"]
    return body if override == "" else [{"role": "system", "content": override}] + body


def fingerprint(source: Path, params: dict[str, Any]) -> str:
    h = hashlib.sha256()
    h.update(source.read_bytes())
    h.update(json.dumps(params, sort_keys=True).encode())
    return h.hexdigest()[:8]


def _git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True,
                              timeout=10).stdout.strip()
    except Exception:
        return ""


def build(
    source: str | Path,
    out_dir: str | Path,
    *,
    model_path: str,
    max_prompt_tokens: int = 1024,
    system_prompt: str | None = None,
    enable_thinking: bool = True,
    default_data_source: str | None = None,
    max_drop_frac: float = 0.05,
) -> BuildStats:
    """Convert `source` JSONL to `<out_dir>/train.parquet` + `dataset.json`.

    Rows whose rendered prompt exceeds `max_prompt_tokens` are dropped and
    counted; exceeding `max_drop_frac` raises rather than quietly shrinking the
    pool.
    """
    import pandas as pd
    from transformers import AutoTokenizer

    source = Path(source)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(model_path)
    name = default_data_source or f"{source.parent.name}/{source.stem}"

    params = dict(model_path=model_path, max_prompt_tokens=max_prompt_tokens,
                  system_prompt=system_prompt, enable_thinking=enable_thinking,
                  default_data_source=name)
    stats = BuildStats(source=str(source), params=params,
                       fingerprint=fingerprint(source, params), git_sha=_git_sha())

    out_rows = []
    for lineno, row in read_jsonl(source):
        stats.rows_in += 1
        validate_row(row, lineno, source)
        messages = apply_system_prompt(row["messages"], system_prompt)
        n_tok = n_prompt_tokens(tok, messages, enable_thinking)
        stats.max_prompt_tokens_seen = max(stats.max_prompt_tokens_seen, n_tok)
        if n_tok > max_prompt_tokens:
            stats.dropped_overlong += 1
            continue
        gt = str(row["ground_truth"])
        extra = dict(row.get("extra_info") or {})
        extra.setdefault("index", lineno - 1)
        # Duplicated on purpose: verl's fully-async agent-loop path has been
        # observed delivering reward_model.ground_truth as None, and the reward
        # function falls back to extra_info["answer"].
        extra["answer"] = gt
        out_rows.append({
            # verl passes this to compute_score; a row may name a scorer to
            # override the config-level default (lets one file mix tasks).
            "data_source": row.get("data_source", name),
            "prompt": messages,
            "ability": "math",
            "reward_model": {"style": "rule", "ground_truth": gt},
            "extra_info": extra,
            **({"agent_name": row["agent_name"]} if "agent_name" in row else {}),
        })
    stats.rows_out = len(out_rows)

    if not out_rows:
        raise DatasetError(f"{source}: every row was dropped")
    if stats.drop_frac > max_drop_frac:
        raise DatasetError(
            f"{source}: dropped {stats.dropped_overlong}/{stats.rows_in} rows "
            f"({stats.drop_frac:.1%}) for exceeding max_prompt_tokens="
            f"{max_prompt_tokens} (longest seen: {stats.max_prompt_tokens_seen}). "
            f"Raise max_prompt_tokens or max_drop_frac if that is expected.")

    pd.DataFrame(out_rows).to_parquet(out_dir / "train.parquet")
    (out_dir / "dataset.json").write_text(json.dumps(asdict(stats), indent=2))
    print(f"{source} -> {out_dir}/train.parquet: {stats.rows_out} rows"
          + (f" ({stats.dropped_overlong} dropped, longest prompt "
             f"{stats.max_prompt_tokens_seen} tokens)"
             if stats.dropped_overlong else ""))
    return stats


def dir_name(source: str | Path, params: dict[str, Any]) -> str:
    """Content-addressed directory name for a converted dataset."""
    source = Path(source)
    return f"{source.parent.name}-{source.stem}-{fingerprint(source, params)}"
