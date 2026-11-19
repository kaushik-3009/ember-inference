"""Chunked Gated DeltaNet prefill: one sequence's T new tokens through the delta rule, starting
from (and updating in place) its recurrent state (M4, ADR-0011).

Same algorithm as the PyTorch reference `gated_delta_rule_chunked` (chunks of C = 64 tokens),
in two kernels instead of ~130 small PyTorch ops per layer:

1. `_gdn_prep_kernel`, one program per (chunk, value head), all chunks in parallel. Reads q, k,
   v straight from the post-conv projection rows (no transposes or copies), L2-normalises q and
   k, and builds what the sequential part needs:
     cum   = cumsum of the log-decays inside the chunk
     pair  = exp(cum_i - cum_j) for j <= i, else 0
     A     = (beta*k) k^T * pair (strictly lower part)      -> X = (I + A)^-1
     w     = X ((beta*k) * exp(cum))     u = X (beta*v)
     intra = (q k^T) * pair              qs = q * exp(cum)    ks = k * exp(cum_last - cum)
   The unit-lower-triangular inverse X is built in registers by forward substitution, one row
   per step (the reference calls a batched triangular solve twice instead).
2. `_gdn_scan_kernel`, one program per (value head, BV-wide slice of Dv): the state slice
   S [Dk, BV] stays in registers while the chunks go by in order:
     v_new = u - w S;   out = qs S + intra v_new;   S = exp(cum_last) S + ks^T v_new
   Columns of S are independent (as in the decode kernel), so Dv slices run in parallel.

Numerics: fp32 throughout (`input_precision="ieee"`); the same operations as the reference, but
the triangular solve is an explicit inverse and the sums run in a different order, so results
differ at fp32 rounding level.

Compile-time constants are only model dims, the chunk size and the slice width; the prompt
length and chunk count are runtime values and not specialised (EVIDENCE E-16), so new prompt
lengths never compile anything.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# 16-token chunks: with fp32 tl.dot on Turing (FMA, whole operand tiles in registers), 64-token
# chunks spilled 400-1,730 registers and ran 4x slower than PyTorch; 16 removes the spills
# (sweep in EVIDENCE E-21).
CHUNK = 16


@triton.jit(do_not_specialize=["T", "n_chunks"])  # type: ignore[untyped-decorator]
def _gdn_prep_kernel(  # type: ignore[no-untyped-def]
    mix_ptr, g_ptr, beta_ptr,
    w_ptr, u_ptr, qs_ptr, ks_ptr, intra_ptr, dec_ptr,
    T, n_chunks, s_mix, s_gb, q_off, k_off, v_off, q_scale, eps,
    HV_PER_K: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr, C: tl.constexpr,
    BK: tl.constexpr, LOG2_C: tl.constexpr,
):  # fmt: skip
    # Head dims are streamed in BK-wide slices: whole [C, DK] fp32 operands of tl.dot need more
    # shared memory than TU117 has (96 KB > 64 KB).
    c = tl.program_id(0)
    h = tl.program_id(1)
    hk = h // HV_PER_K
    r = tl.arange(0, C)
    t = c * C + r
    tm = t < T
    b = tl.arange(0, BK)
    rows = mix_ptr + t[:, None] * s_mix
    q_rows = rows + q_off + hk * DK
    k_rows = rows + k_off + hk * DK
    v_rows = rows + v_off + h * DV

    # Pass 1: L2 norms of q and k rows.
    qq = tl.zeros((C,), dtype=tl.float32)
    kk = tl.zeros((C,), dtype=tl.float32)
    for k0 in tl.static_range(0, DK, BK):
        qb = tl.load(q_rows + k0 + b[None, :], mask=tm[:, None], other=0.0).to(tl.float32)
        kb_ = tl.load(k_rows + k0 + b[None, :], mask=tm[:, None], other=0.0).to(tl.float32)
        qq += tl.sum(qb * qb, axis=1)
        kk += tl.sum(kb_ * kb_, axis=1)
    rq = tl.rsqrt(qq + eps) * q_scale
    rk = tl.rsqrt(kk + eps)
    g = tl.load(g_ptr + t * s_gb + h, mask=tm, other=0.0).to(tl.float32)
    beta = tl.load(beta_ptr + t * s_gb + h, mask=tm, other=0.0).to(tl.float32)

    # Pass 2: a = (beta k) k^T and intra = q k^T, accumulated over slices of the head dim.
    a = tl.zeros((C, C), dtype=tl.float32)
    intra = tl.zeros((C, C), dtype=tl.float32)
    for k0 in tl.static_range(0, DK, BK):
        qb = tl.load(q_rows + k0 + b[None, :], mask=tm[:, None], other=0.0).to(tl.float32)
        kb_ = tl.load(k_rows + k0 + b[None, :], mask=tm[:, None], other=0.0).to(tl.float32)
        qb = qb * rq[:, None]
        kb_ = kb_ * rk[:, None]
        kt = tl.trans(kb_)
        a += tl.dot(kb_ * beta[:, None], kt, input_precision="ieee")
        intra += tl.dot(qb, kt, input_precision="ieee")

    cum = tl.cumsum(g, axis=0)
    cum_last = tl.sum(tl.where(r == C - 1, cum, 0.0), axis=0)
    lower = r[:, None] >= r[None, :]
    pair = tl.exp(tl.where(lower, cum[:, None] - cum[None, :], float("-inf")))
    a = a * pair
    intra = intra * pair

    # X = (I + N)^-1 with N = strict_lower(a). N is nilpotent (N^C = 0), so
    # (I + N)^-1 = (I - N)(I + N^2)(I + N^4)...(I + N^(C/2)): log2(C) - 1 squarings and as
    # many products, all tl.dot, instead of C - 1 serial substitution steps (each two cross-warp
    # reductions: 4x slower than the PyTorch reference in the first version).
    eye = tl.where(r[:, None] == r[None, :], 1.0, 0.0)
    nil = tl.where(r[:, None] > r[None, :], a, 0.0)
    x = eye - nil
    p = -nil  # (-N)^(2^m): the series is sum_k (-N)^k
    for _ in tl.static_range(1, LOG2_C):
        p = tl.dot(p, p, input_precision="ieee")
        x = x + tl.dot(x, p, input_precision="ieee")

    # Pass 3: w = X (beta k exp(cum)), qs, ks, and u = X (beta v), slice by slice.
    ecum = tl.exp(cum)
    kdec = tl.exp(cum_last - cum)
    base = (h * n_chunks + c) * C + r
    for k0 in tl.static_range(0, DK, BK):
        qb = tl.load(q_rows + k0 + b[None, :], mask=tm[:, None], other=0.0).to(tl.float32)
        kb_ = tl.load(k_rows + k0 + b[None, :], mask=tm[:, None], other=0.0).to(tl.float32)
        qb = qb * rq[:, None]
        kb_ = kb_ * rk[:, None]
        w = tl.dot(x, kb_ * (beta * ecum)[:, None], input_precision="ieee")
        col = k0 + b[None, :]
        tl.store(w_ptr + base[:, None] * DK + col, w)
        tl.store(qs_ptr + base[:, None] * DK + col, qb * ecum[:, None])
        tl.store(ks_ptr + base[:, None] * DK + col, kb_ * kdec[:, None])
    for v0 in tl.static_range(0, DV, BK):
        vb = tl.load(v_rows + v0 + b[None, :], mask=tm[:, None], other=0.0).to(tl.float32)
        u = tl.dot(x, vb * beta[:, None], input_precision="ieee")
        tl.store(u_ptr + base[:, None] * DV + v0 + b[None, :], u)
    tl.store(intra_ptr + base[:, None] * C + r[None, :], intra)
    tl.store(dec_ptr + h * n_chunks + c, tl.exp(cum_last))


@triton.jit(do_not_specialize=["T", "n_chunks"])  # type: ignore[untyped-decorator]
def _gdn_scan_kernel(  # type: ignore[no-untyped-def]
    w_ptr, u_ptr, qs_ptr, ks_ptr, intra_ptr, dec_ptr, state_ptr, out_ptr,
    T, n_chunks, s_out,
    DK: tl.constexpr, DV: tl.constexpr, BV: tl.constexpr, C: tl.constexpr,
):  # fmt: skip
    h = tl.program_id(0)
    vb = tl.program_id(1)
    r = tl.arange(0, C)
    i = tl.arange(0, DK)
    j = vb * BV + tl.arange(0, BV)
    s_ptrs = state_ptr + h * (DK * DV) + i[:, None] * DV + j[None, :]
    s = tl.load(s_ptrs)  # [DK, BV]
    for c in range(n_chunks):
        base = (h * n_chunks + c) * C + r
        w = tl.load(w_ptr + base[:, None] * DK + i[None, :])
        u = tl.load(u_ptr + base[:, None] * DV + j[None, :])
        v_new = u - tl.dot(w, s, input_precision="ieee")
        qs = tl.load(qs_ptr + base[:, None] * DK + i[None, :])
        intra = tl.load(intra_ptr + base[:, None] * C + r[None, :])
        o = tl.dot(qs, s, input_precision="ieee") + tl.dot(intra, v_new, input_precision="ieee")
        ks = tl.load(ks_ptr + base[:, None] * DK + i[None, :])
        s = s * tl.load(dec_ptr + h * n_chunks + c) + tl.dot(
            tl.trans(ks), v_new, input_precision="ieee"
        )
        t = c * C + r
        tl.store(out_ptr + t[:, None] * s_out + h * DV + j[None, :], o, mask=(t < T)[:, None])
    tl.store(s_ptrs, s)


def supported(k_dim: int, v_dim: int) -> bool:
    """tl.dot needs power-of-two dims of at least 16."""
    return all(d >= 16 and d & (d - 1) == 0 for d in (k_dim, v_dim))


def gdn_prefill(
    mixed: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    num_k_heads: int,
    k_dim: int,
    v_dim: int,
    eps: float = 1e-6,
    block_v: int = 32,
) -> torch.Tensor:
    """One sequence. mixed: [T, 2*Hk*Dk + Hv*Dv] post-conv activations (q | k | v);
    g, beta: [T, Hv] fp32 (log-decay, write strength); state: [Hv, Dk, Dv] fp32, contiguous,
    the sequence's recurrent state, updated in place. Returns the outputs [T, Hv, Dv] fp32."""
    t = mixed.shape[0]
    hv = state.shape[0]
    if not supported(k_dim, v_dim):
        raise ValueError(f"unsupported head dims Dk={k_dim}, Dv={v_dim}")
    if state.shape != (hv, k_dim, v_dim) or state.dtype != torch.float32:
        raise ValueError(f"state {tuple(state.shape)} {state.dtype} != [{hv}, {k_dim}, {v_dim}]")
    if hv % num_k_heads or not state.is_contiguous() or mixed.stride(1) != 1:
        raise ValueError("value heads must be a multiple of key heads; contiguous inputs")
    if g.shape != (t, hv) or beta.shape != (t, hv) or g.stride() != beta.stride():
        raise ValueError("g and beta must be [T, Hv] with matching strides")
    if g.stride(1) != 1:
        raise ValueError("g and beta rows must be contiguous")
    out = torch.empty(t, hv, v_dim, device=mixed.device, dtype=torch.float32)
    if t == 0:
        return out
    n_chunks = triton.cdiv(t, CHUNK)
    rows = hv * n_chunks * CHUNK
    ws = torch.empty(rows * (3 * k_dim + v_dim + CHUNK), device=mixed.device, dtype=torch.float32)
    w, qs, ks, u, intra = torch.split(
        ws, [rows * k_dim, rows * k_dim, rows * k_dim, rows * v_dim, rows * CHUNK]
    )
    dec = torch.empty(hv * n_chunks, device=mixed.device, dtype=torch.float32)
    qk = num_k_heads * k_dim
    _gdn_prep_kernel[(n_chunks, hv)](
        mixed, g, beta, w, u, qs, ks, intra, dec,
        t, n_chunks, mixed.stride(0), g.stride(0), 0, qk, 2 * qk, k_dim**-0.5, eps,
        HV_PER_K=hv // num_k_heads, DK=k_dim, DV=v_dim, C=CHUNK, BK=min(32, k_dim, v_dim), LOG2_C=CHUNK.bit_length() - 1,
        num_warps=8, num_stages=1,
    )  # fmt: skip
    bv = min(block_v, v_dim)
    _gdn_scan_kernel[(hv, v_dim // bv)](
        w, u, qs, ks, intra, dec, state, out,
        t, n_chunks, hv * v_dim,
        DK=k_dim, DV=v_dim, BV=bv, C=CHUNK, num_warps=8, num_stages=1,
    )  # fmt: skip
    return out
