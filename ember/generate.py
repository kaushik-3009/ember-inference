"""Single-sequence greedy decoding (M1). The batched, scheduled engine replaces this in M2/M3."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import torch

from ember.model.qwen3 import Qwen3Model


class _HasEos(Protocol):
    @property
    def eos_token_ids(self) -> tuple[int, ...]: ...


class SingleSequenceModel(Protocol):
    """What greedy_generate needs: Qwen3Model (KV cache) and Qwen35Model (hybrid state)."""

    @property
    def config(self) -> _HasEos: ...
    @property
    def device(self) -> torch.device: ...
    def new_kv_cache(self, max_len: int) -> Any: ...
    def forward(
        self, input_ids: torch.Tensor, kv: Any, logits_for: Literal["last", "all"] = "last"
    ) -> torch.Tensor: ...


@dataclass
class GenerateResult:
    tokens: list[int]  # generated tokens only, including the stop token if one was produced
    finish_reason: str  # "stop" | "length"
    prefill_s: float = 0.0
    decode_step_s: list[float] = field(default_factory=list)  # wall time of each decode step


def greedy_generate(
    model: SingleSequenceModel,
    prompt_ids: Sequence[int],
    max_new_tokens: int,
    stop_token_ids: Sequence[int] | None = None,
    max_len: int | None = None,
) -> GenerateResult:
    if not prompt_ids:
        raise ValueError("empty prompt")
    stop = set(model.config.eos_token_ids if stop_token_ids is None else stop_token_ids)
    kv = model.new_kv_cache(max_len or len(prompt_ids) + max_new_tokens)

    out: list[int] = []
    ids = torch.tensor(list(prompt_ids), dtype=torch.long, device=model.device)
    t0 = time.perf_counter()
    logits = model.forward(ids, kv)
    # .item() forces a device sync, so the measured time includes the GPU work.
    next_id = int(torch.argmax(logits[-1]).item())
    result = GenerateResult(tokens=out, finish_reason="length", prefill_s=time.perf_counter() - t0)

    while True:
        out.append(next_id)
        if next_id in stop:
            result.finish_reason = "stop"
            break
        if len(out) >= max_new_tokens:
            break
        t0 = time.perf_counter()
        logits = model.forward(torch.tensor([next_id], device=model.device), kv)
        next_id = int(torch.argmax(logits[-1]).item())
        result.decode_step_s.append(time.perf_counter() - t0)
    return result


def greedy_generate_static_batch(
    model: Qwen3Model,
    prompts: Sequence[Sequence[int]],
    max_new_tokens: int,
    stop_token_ids: Sequence[int] | None = None,
) -> list[GenerateResult]:
    """Naive static batching: prefill all prompts together, decode until *every* row is done.

    Finished rows keep being computed (their outputs are ignored) and keep their KV slab: the
    two wastes continuous batching removes in M3.
    """
    if not prompts or any(len(p) == 0 for p in prompts):
        raise ValueError("empty prompt")
    stop = set(model.config.eos_token_ids if stop_token_ids is None else stop_token_ids)
    b = len(prompts)
    lens = [len(p) for p in prompts]
    kv = model.new_batched_kv_cache(b, max(lens) + max_new_tokens)
    ids = torch.zeros(b, max(lens), dtype=torch.long)
    for i, p in enumerate(prompts):
        ids[i, : len(p)] = torch.tensor(list(p))
    new_lens = torch.tensor(lens, device=model.device)

    results = [GenerateResult(tokens=[], finish_reason="length") for _ in range(b)]
    done = [False] * b
    t0 = time.perf_counter()
    next_ids = torch.argmax(model.forward_batch(ids.to(model.device), new_lens, kv), dim=-1)
    host = next_ids.tolist()
    prefill = time.perf_counter() - t0
    while True:
        for i, r in enumerate(results):
            r.prefill_s = prefill
            if done[i]:
                continue
            r.tokens.append(host[i])
            if host[i] in stop:
                r.finish_reason, done[i] = "stop", True
            elif len(r.tokens) >= max_new_tokens:
                done[i] = True
        if all(done):
            return results
        t0 = time.perf_counter()
        active = torch.tensor([0 if d else 1 for d in done], device=model.device)
        next_ids = torch.argmax(model.forward_batch(next_ids[:, None], active, kv), dim=-1)
        host = next_ids.tolist()
        dt = time.perf_counter() - t0
        for i, r in enumerate(results):
            if not done[i]:
                r.decode_step_s.append(dt)
