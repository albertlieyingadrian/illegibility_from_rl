"""Inference on an arbitrary checkpoint.

A warm Modal class holds one vLLM engine per model reference, so repeated calls
against the same checkpoint reuse the loaded weights. Referencing a checkpoint
merges it to HuggingFace format on first use and caches that on the volume
(see checkpoints.py), so only the first call pays.

    from modal_infra.infer import generate
    out = generate("s26-lam0:1600", ["What is 2+2?"], max_tokens=4096)

or from the CLI:

    python run.py infer --model s26-lam0:1600 --prompts qs.jsonl --out out.jsonl
    python run.py infer --model s26-lam0:latest --prompt "What is 2+2?"

Prompts are chat messages; a bare string is wrapped as a single user turn.
Results are cached on local disk keyed by (model, messages, sampling), because
poking at a checkpoint means asking the same questions repeatedly.
"""

# NB: no `from __future__ import annotations` here. It stringifies annotations,
# and Modal's class-parameter registry inspects them as real types -- with it,
# `model_ref: str = modal.parameter()` fails at import with
# "No class parameter encoder implemented for type".
import hashlib
import json
from pathlib import Path

import modal

from . import checkpoints as ckpt
from .app import APP_NAME, INFER_IMAGE, VOLUMES, app, checkpoints as ckpt_volume

CACHE_DIR = Path(__file__).resolve().parent.parent / ".generation_cache"
DEFAULT_GPU = "H200:1"


def build_llm(model_path: str, max_model_len: int = 10240,
              gpu_memory_utilization: float = 0.85,
              tensor_parallel_size: int = 1):
    """One place that constructs a vLLM engine, shared by the warm inference
    class and the eval container so they cannot drift apart."""
    from vllm import LLM

    return LLM(model=model_path, tensor_parallel_size=tensor_parallel_size,
               dtype="bfloat16", trust_remote_code=True,
               max_model_len=max_model_len,
               gpu_memory_utilization=gpu_memory_utilization)


def chat_generate(llm, messages_list, max_tokens=4096, temperature=1.0,
                  top_p=1.0, n=1, stop=None, enable_thinking=True):
    """Returns, per prompt, a list of n completions with their stop reason and
    token count.

    `finish_reason == "length"` is the truncation flag. Truncation must be
    tracked, not ignored: a truncated response has no answer at all, and
    accuracy conditioned on non-truncated completions is biased whenever the
    truncation rate moves (see RUNBOOK 3.1 -- this overturned a headline).
    """
    from vllm import SamplingParams

    tok = llm.get_tokenizer()
    prompts = [tok.apply_chat_template(m, add_generation_prompt=True,
                                       tokenize=False,
                                       enable_thinking=enable_thinking)
               for m in messages_list]
    sp = SamplingParams(n=n, temperature=temperature, top_p=top_p,
                        max_tokens=max_tokens, stop=stop or None)
    outs = llm.generate(prompts, sp)
    return [[{"text": c.text, "finish_reason": c.finish_reason,
              "n_tokens": len(c.token_ids)} for c in o.outputs] for o in outs]


@app.cls(
    image=INFER_IMAGE,
    volumes=VOLUMES,
    gpu=DEFAULT_GPU,
    timeout=4 * 60 * 60,
    scaledown_window=600,
)
class Engine:
    """One vLLM engine per model ref. Modal keys instances by parameters, so
    switching checkpoints starts a new container rather than reloading."""

    model_ref: str = modal.parameter()
    max_model_len: int = modal.parameter(default=10240)
    gpu_memory_utilization_pct: int = modal.parameter(default=85)
    tensor_parallel_size: int = modal.parameter(default=1)

    @modal.enter()
    def setup(self):
        ckpt_volume.reload()
        self.path = ckpt.resolve(self.model_ref, commit=ckpt_volume.commit)
        print(f"[infer] {self.model_ref} -> {self.path}", flush=True)
        self.llm = build_llm(
            self.path, max_model_len=self.max_model_len,
            gpu_memory_utilization=self.gpu_memory_utilization_pct / 100.0,
            tensor_parallel_size=self.tensor_parallel_size)

    @modal.method()
    def generate(self, messages_list: list, max_tokens: int = 4096,
                 temperature: float = 1.0, top_p: float = 1.0,
                 n: int = 1, stop=None, enable_thinking: bool = True) -> list:
        return chat_generate(self.llm, messages_list, max_tokens=max_tokens,
                             temperature=temperature, top_p=top_p, n=n,
                             stop=stop, enable_thinking=enable_thinking)


def as_messages(prompt) -> list[dict]:
    return [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt


def _cache_key(model_ref, messages, **sampling) -> str:
    blob = json.dumps({"v": 1, "model": model_ref, "messages": messages,
                       **sampling}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def _cache_path(key: str) -> Path:
    return CACHE_DIR / key[:2] / f"{key}.json"


def generate(model_ref: str, prompts: list, *, max_tokens: int = 4096,
             temperature: float = 1.0, top_p: float = 1.0, n: int = 1,
             stop=None, enable_thinking: bool = True, cache: bool = True,
             gpu: str = DEFAULT_GPU, max_model_len: int | None = None) -> list[dict]:
    """Generate against any checkpoint. Returns one dict per prompt:
    `{"messages", "outputs": [{"text", "finish_reason", "n_tokens"}]}`."""
    ckpt.parse_ref(model_ref)          # fail fast on a bad ref, before any GPU
    msgs = [as_messages(p) for p in prompts]
    sampling = dict(max_tokens=max_tokens, temperature=temperature, top_p=top_p,
                    n=n, stop=stop, enable_thinking=enable_thinking)

    results: list[dict | None] = [None] * len(msgs)
    todo = []
    for i, m in enumerate(msgs):
        key = _cache_key(model_ref, m, **sampling)
        hit = _cache_path(key).exists() and cache
        if hit:
            results[i] = {"messages": m,
                          "outputs": json.loads(_cache_path(key).read_text())}
        else:
            todo.append((i, key, m))
    if todo:
        print(f"[infer] {len(msgs) - len(todo)}/{len(msgs)} cached, "
              f"generating {len(todo)}")
        # The DEPLOYED class, not the local object: a locally-defined app.cls
        # needs an `app.run()` context, and going through the deployment means
        # the warm engine is shared with anything else using this checkpoint.
        cls = modal.Cls.from_name(APP_NAME, "Engine")
        if gpu != DEFAULT_GPU:
            cls = cls.with_options(gpu=gpu)
        engine = cls(model_ref=model_ref,
                     **({"max_model_len": max_model_len} if max_model_len else {}))
        outs = engine.generate.remote(
            messages_list=[m for _, _, m in todo], **sampling)
        for (i, key, m), out in zip(todo, outs):
            results[i] = {"messages": m, "outputs": out}
            if cache:
                p = _cache_path(key)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps(out))
    else:
        print(f"[infer] all {len(msgs)} prompts cached")
    return results
