"""Fused Gated DeltaNet decode update: one token per sequence, state updated in place in its
slot (M4, ADR-0011).

What one decode token does to a DeltaNet layer, per value head h (state S is [Dk, Dv] fp32):

    q, k  <- l2norm(q), l2norm(k);  q <- q / sqrt(Dk)
    S     <- exp(g) * S                       # decay
    pred  <- k @ S                            # [Dv]: what the memory says for key k
    S     <- S + k^T (beta * (v - pred))      # delta-rule write of the error
    o     <- q @ S                            # [Dv]: read with the query

The PyTorch reference (`gated_delta_rule_recurrent`) does this for a batch of rows as ~10
separate kernels, each streaming the gathered [B, H, Dk, Dv] states (33.5 MB at 32 rows)
through memory, after a gather out of the slot pool and before a scatter back: roughly 10
reads/writes of every state per layer, and several 33.5 MB temporaries per step.

This kernel reads each state once and writes it once, in place in the slot pool. One program
owns (row, value head, a BV-wide slice of Dv): the update of column j of S only needs column j
(pred_j = sum_i k_i S_ij), so Dv slices are independent. q and k are re-normalised by every
program of a head (128 values: cheap next to the state).

Numerics: fp32; the same operations in the same order as the reference, but with sums inside
one program instead of separate reduction kernels, so results differ at fp32 rounding level.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit  # type: ignore[untyped-decorator]
def _gdn_decode_kernel(  # type: ignore[no-untyped-def]
    mix_ptr, g_ptr, beta_ptr, slots_ptr, state_ptr, out_ptr,
    s_mix, s_gb, s_slot, s_out,
    q_off, k_off, v_off, q_div, eps,
    HV_PER_K: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr, BV: tl.constexpr,
):  # fmt: skip
    r = tl.program_id(0)
    h = tl.program_id(1)
    vb = tl.program_id(2)
    hk = h // HV_PER_K  # grouped value heads share a q/k head
    i = tl.arange(0, DK)
    j = vb * BV + tl.arange(0, BV)

    row = mix_ptr + r * s_mix
    q = tl.load(row + q_off + hk * DK + i).to(tl.float32)
    k = tl.load(row + k_off + hk * DK + i).to(tl.float32)
    v = tl.load(row + v_off + h * DV + j).to(tl.float32)
    q = q * tl.rsqrt(tl.sum(q * q, axis=0) + eps) / q_div  # as the reference: / sqrt(Dk)
    k = k * tl.rsqrt(tl.sum(k * k, axis=0) + eps)
    decay = tl.exp(tl.load(g_ptr + r * s_gb + h).to(tl.float32))
    beta = tl.load(beta_ptr + r * s_gb + h).to(tl.float32)

    slot = tl.load(slots_ptr + r).to(tl.int64)
    s_ptrs = state_ptr + slot * s_slot + h * (DK * DV) + i[:, None] * DV + j[None, :]
    s = tl.load(s_ptrs) * decay  # [DK, BV]
    pred = tl.sum(s * k[:, None], axis=0)  # [BV]
    delta = (v - pred) * beta
    s = s + k[:, None] * delta[None, :]
    o = tl.sum(s * q[:, None], axis=0)
    tl.store(s_ptrs, s)
    tl.store(out_ptr + r * s_out + h * DV + j, o)


def gdn_decode(
    mixed: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    slots: torch.Tensor,
    state: torch.Tensor,
    num_k_heads: int,
    k_dim: int,
    v_dim: int,
    eps: float = 1e-6,
    block_v: int = 32,
) -> torch.Tensor:
    """mixed: [B, 2*Hk*Dk + Hv*Dv] post-conv activations (q | k | v), one row per sequence;
    g, beta: [B, Hv] fp32 (log-decay and write strength); slots: [B] int64 state slot per row
    (all distinct, except scratch rows whose results are discarded);
    state: [num_slots, Hv, Dk, Dv] fp32, one layer of the slot pool, updated in place.
    Returns the outputs [B, Hv, Dv] fp32."""
    b = mixed.shape[0]
    hv = state.shape[1]
    if state.shape[2:] != (k_dim, v_dim) or state.dtype != torch.float32:
        raise ValueError(f"state {tuple(state.shape)} {state.dtype} != [S, {hv}, {k_dim}, {v_dim}]")
    if hv % num_k_heads or not state.is_contiguous() or mixed.stride(1) != 1:
        raise ValueError("value heads must be a multiple of key heads; contiguous inputs")
    if (
        g.shape != (b, hv)
        or beta.shape != (b, hv)
        or g.stride(1) != 1
        or beta.stride() != g.stride()
    ):
        raise ValueError("g and beta must be [B, Hv] with matching contiguous rows")
    bv = min(block_v, v_dim)
    out = torch.empty(b, hv, v_dim, device=mixed.device, dtype=torch.float32)
    if b == 0:
        return out
    qk = num_k_heads * k_dim
    _gdn_decode_kernel[(b, hv, v_dim // bv)](
        mixed, g, beta, slots, state, out,
        mixed.stride(0), g.stride(0), state.stride(0), hv * v_dim,
        0, qk, 2 * qk, k_dim**0.5, eps,
        HV_PER_K=hv // num_k_heads, DK=k_dim, DV=v_dim, BV=bv, num_warps=4,
    )  # fmt: skip
    return out


@triton.jit  # type: ignore[untyped-decorator]
def _gdn_verify_kernel(  # type: ignore[no-untyped-def]
    mix_ptr, g_ptr, beta_ptr, start_ptr, len_ptr, slots_ptr, state_ptr, out_ptr,
    s_mix, s_gb, s_slot, s_out,
    q_off, k_off, v_off, q_div, eps,
    HV_PER_K: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr, BV: tl.constexpr,
    WRITE: tl.constexpr, OUT: tl.constexpr,
):  # fmt: skip
    """The decode update applied to n consecutive tokens of one sequence, state in registers
    between them: read once, optionally written once (after the n-th token)."""
    r = tl.program_id(0)
    h = tl.program_id(1)
    vb = tl.program_id(2)
    hk = h // HV_PER_K
    i = tl.arange(0, DK)
    j = vb * BV + tl.arange(0, BV)
    first = tl.load(start_ptr + r).to(tl.int64)
    n = tl.load(len_ptr + r).to(tl.int32)
    slot = tl.load(slots_ptr + r).to(tl.int64)
    s_ptrs = state_ptr + slot * s_slot + h * (DK * DV) + i[:, None] * DV + j[None, :]
    s = tl.load(s_ptrs)  # [DK, BV]
    for t in range(0, n):
        rr = first + t
        row = mix_ptr + rr * s_mix
        q = tl.load(row + q_off + hk * DK + i).to(tl.float32)
        k = tl.load(row + k_off + hk * DK + i).to(tl.float32)
        v = tl.load(row + v_off + h * DV + j).to(tl.float32)
        q = q * tl.rsqrt(tl.sum(q * q, axis=0) + eps) / q_div
        k = k * tl.rsqrt(tl.sum(k * k, axis=0) + eps)
        decay = tl.exp(tl.load(g_ptr + rr * s_gb + h).to(tl.float32))
        beta = tl.load(beta_ptr + rr * s_gb + h).to(tl.float32)
        s = s * decay
        pred = tl.sum(s * k[:, None], axis=0)
        delta = (v - pred) * beta
        s = s + k[:, None] * delta[None, :]
        if OUT:
            o = tl.sum(s * q[:, None], axis=0)
            tl.store(out_ptr + rr * s_out + h * DV + j, o)
    if WRITE:
        tl.store(s_ptrs, s)


def gdn_verify(
    mixed: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    start: torch.Tensor,
    count: torch.Tensor,
    slots: torch.Tensor,
    state: torch.Tensor,
    num_k_heads: int,
    k_dim: int,
    v_dim: int,
    write: bool,
    eps: float = 1e-6,
    block_v: int = 32,
) -> torch.Tensor | None:
    """Speculative verification (M6, ADR-0014): sequence r runs its `count[r]` tokens, rows
    `start[r]` onward of mixed/g/beta ([N, ...] as in `gdn_decode`), from the state in
    `slots[r]`. write=False: return the outputs [N, Hv, Dv] and leave the state untouched (the
    verify pass). write=True: no outputs; store the state after the last of the tokens (the
    commit pass, with count = the accepted tokens)."""
    v = start.shape[0]
    hv = state.shape[1]
    if state.shape[2:] != (k_dim, v_dim) or state.dtype != torch.float32:
        raise ValueError(f"state {tuple(state.shape)} {state.dtype} != [S, {hv}, {k_dim}, {v_dim}]")
    if hv % num_k_heads or not state.is_contiguous() or mixed.stride(1) != 1:
        raise ValueError("value heads must be a multiple of key heads; contiguous inputs")
    if g.shape != beta.shape or g.stride(1) != 1 or beta.stride() != g.stride():
        raise ValueError("g and beta must be [N, Hv] with matching contiguous rows")
    bv = min(block_v, v_dim)
    out = None if write else torch.empty(mixed.shape[0], hv, v_dim, device=mixed.device)
    if v == 0:
        return out
    qk = num_k_heads * k_dim
    _gdn_verify_kernel[(v, hv, v_dim // bv)](
        mixed, g, beta, start, count, slots, state, out if out is not None else g,
        mixed.stride(0), g.stride(0), state.stride(0), hv * v_dim,
        0, qk, 2 * qk, k_dim**0.5, eps,
        HV_PER_K=hv // num_k_heads, DK=k_dim, DV=v_dim, BV=bv, WRITE=write, OUT=not write,
        num_warps=4,
    )  # fmt: skip
    return out
