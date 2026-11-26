"""Verifying draft tokens against the target model (M6, ADR-0014).

Greedy requests accept the longest draft prefix that matches the target's argmax. Sampled
requests use speculative rejection sampling (Leviathan et al. 2023; Chen et al. 2023): with a
draft proposal q and the target distribution p at a position, accept draft d with probability
min(1, p(d) / q(d)); on rejection, draw from norm(max(0, p - q)). Every emitted token is then
distributed exactly as if sampled from p one step at a time.

Prompt lookup proposes a single token deterministically, so q is a point mass at d and the
rule becomes: accept with probability p(d); on rejection, draw from p with d removed.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch


def greedy_accept(drafts: Sequence[int], target: Sequence[int]) -> int:
    """Leading drafts equal to the target's argmax at their position (target has 1 + k ids)."""
    a = 0
    while a < len(drafts) and drafts[a] == target[a]:
        a += 1
    return a


def rejection_sample(probs: torch.Tensor, draft: torch.Tensor) -> torch.Tensor:
    """One rejection-sampling draw per row, all rows at once (no host sync).

    probs: [R, V] target distribution at each verified position. draft: [R] long, the draft
    token proposed at that position, or -1 for a bonus row (the position after the last draft).
    Returns [2R] long: accept flags (1 if the draft at that row is accepted) then, per row, the
    token to emit if this row is the first rejection (drawn from p minus the draft) or the bonus
    row (drawn from p). The caller takes the leading accepted drafts plus that row's token.
    """
    r = probs.shape[0]
    has = draft >= 0
    d = draft.clamp(min=0)[:, None]
    p_d = probs.gather(1, d)[:, 0]
    accept = has & (torch.rand(r, device=probs.device) < p_d)
    resid = torch.where(has[:, None], probs.scatter(1, d, 0.0), probs)
    # p(d) == 1 within rounding leaves no residual mass; that row is then never a rejection
    # (u < 1 always accepts) unless rounding says otherwise, so fall back to p.
    empty = resid.sum(-1, keepdim=True) <= 0
    resid = torch.where(empty, probs, resid)
    # Exponential race: argmax(w_i / E_i) picks i with probability w_i / sum(w) (unnormalized).
    token = torch.argmax(resid / torch.empty_like(resid).exponential_(), dim=-1)
    return torch.cat([accept.long(), token])


def leading_accepts(flags: Sequence[int]) -> int:
    a = 0
    while a < len(flags) and flags[a]:
        a += 1
    return a


VERIFY_ROWS_PER_CHUNK = 16  # bounds the [rows, vocab] temporaries (sort, softmax, scatter)


def sample_verify(
    logits: torch.Tensor, rows: Sequence[int], params: Sequence[object], drafts: Sequence[int]
) -> torch.Tensor:
    """target_probs + rejection_sample over the given logits rows, VERIFY_ROWS_PER_CHUNK rows at
    a time (a full-vocab sort of 64 rows is ~200 MB of temporaries on Qwen3.5's 248k vocab).
    Returns the same [2R] layout as `rejection_sample` (all flags, then all tokens)."""
    from ember.sampling import target_probs

    flags, toks = [], []
    dev = logits.device
    for c0 in range(0, len(rows), VERIFY_ROWS_PER_CHUNK):
        sl = slice(c0, c0 + VERIFY_ROWS_PER_CHUNK)
        probs = target_probs(logits[torch.tensor(rows[sl], device=dev)], params[sl])  # type: ignore[arg-type]
        out = rejection_sample(probs, torch.tensor(drafts[sl], device=dev))
        n = out.shape[0] // 2
        flags.append(out[:n])
        toks.append(out[n:])
        del probs
    return torch.cat(flags + toks)
