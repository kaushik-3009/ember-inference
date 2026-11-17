"""Batched token sampling on the device.

Order of operations per row (same as HF's warpers): repetition penalty -> temperature ->
top-k -> top-p -> sample. All rows are processed together; only seeded rows draw their noise
from a per-request generator, so a seeded request's output does not depend on which other
requests share its batch.

Sampling uses the exponential-race form of the Gumbel-max trick: argmax(p_i / E_i) with
E_i ~ Exp(1) picks token i with probability p_i.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import torch


@dataclass(frozen=True)
class SamplingParams:
    temperature: float = 1.0  # 0 => greedy
    top_k: int = 0  # 0 => disabled
    top_p: float = 1.0  # 1 => disabled
    repetition_penalty: float = 1.0  # 1 => disabled; HF semantics
    max_tokens: int = 256
    stop: tuple[str, ...] = ()
    stop_token_ids: tuple[int, ...] = ()
    ignore_eos: bool = False
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.temperature < 0:
            raise ValueError("temperature must be >= 0")
        if self.top_k < 0:
            raise ValueError("top_k must be >= 0")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if self.repetition_penalty <= 0:
            raise ValueError("repetition_penalty must be > 0")
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")

    @property
    def greedy(self) -> bool:
        return self.temperature == 0.0


@dataclass
class SamplerState:
    """Per-request sampler state that lives across steps (the seeded generator)."""

    params: SamplingParams
    generator: torch.Generator | None = field(default=None, repr=False)

    @classmethod
    def create(cls, params: SamplingParams, device: torch.device) -> SamplerState:
        gen = None
        if params.seed is not None and not params.greedy:
            gen = torch.Generator(device=device)
            gen.manual_seed(params.seed)
        return cls(params=params, generator=gen)


def apply_repetition_penalty(
    logits: torch.Tensor, seen: Sequence[Sequence[int]], penalties: torch.Tensor
) -> torch.Tensor:
    """HF semantics: for every token already in the sequence, logit/p if > 0 else logit*p."""
    b, v = logits.shape
    rows = [i for i in range(b) if penalties[i].item() != 1.0 and len(seen[i]) > 0]
    if not rows:
        return logits
    mask = torch.zeros(b, v, dtype=torch.bool, device=logits.device)
    for i in rows:
        mask[i, torch.as_tensor(list(seen[i]), device=logits.device)] = True
    p = penalties[:, None].to(logits.dtype)
    penalized = torch.where(logits > 0, logits / p, logits * p)
    return torch.where(mask, penalized, logits)


def sample(
    logits: torch.Tensor,
    states: Sequence[SamplerState],
    seen_tokens: Sequence[Sequence[int]] | None = None,
) -> torch.Tensor:
    """logits: [B, V] fp32 -> next token ids [B] (on the same device)."""
    v = logits.shape[1]
    dev = logits.device
    params = [s.params for s in states]
    pen = torch.tensor([p.repetition_penalty for p in params], device=dev)
    if seen_tokens is not None:
        logits = apply_repetition_penalty(logits, seen_tokens, pen)

    greedy_rows = torch.tensor([p.greedy for p in params], device=dev)
    out = torch.argmax(logits, dim=-1)
    if bool(greedy_rows.all()):
        return out

    temps = torch.tensor([p.temperature if not p.greedy else 1.0 for p in params], device=dev)
    scaled = logits / temps[:, None]

    # One descending sort serves both top-k and top-p.
    sorted_logits, sorted_idx = torch.sort(scaled, dim=-1, descending=True)
    ranks = torch.arange(v, device=dev)[None, :]
    ks = torch.tensor([p.top_k if p.top_k > 0 else v for p in params], device=dev)
    remove = ranks >= ks[:, None]
    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))

    top_ps = torch.tensor([p.top_p for p in params], device=dev)
    probs_sorted = torch.softmax(sorted_logits, dim=-1)
    # Drop a token if the mass strictly before it already reaches top_p (always keeps rank 0).
    mass_before = torch.cumsum(probs_sorted, dim=-1) - probs_sorted
    sorted_logits = sorted_logits.masked_fill(mass_before >= top_ps[:, None], float("-inf"))

    probs = torch.softmax(sorted_logits, dim=-1)
    noise = torch.empty_like(probs).exponential_()
    for i, s in enumerate(states):
        if s.generator is not None:
            noise[i] = torch.empty(v, device=dev).exponential_(generator=s.generator)
    choice_sorted = torch.argmax(probs / noise, dim=-1)
    sampled = sorted_idx.gather(1, choice_sorted[:, None])[:, 0]
    return torch.where(greedy_rows, out, sampled)
