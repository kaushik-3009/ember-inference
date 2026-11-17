"""W16A32 linear layer: y = x @ W.T (+ b) with W *stored* in fp16 and all math in fp32 (ADR-0007).

Why: on TU117 (no tensor cores) cuBLAS fp16 GEMM is ~6x slower than fp32 (EVIDENCE E-2/E-3), but
fp32 weights cost 2x the memory. Loading fp16 and converting to fp32 in registers gives fp32
speed (E-4) at fp16 size. Qwen checkpoints are bf16; nearly every bf16 value is exactly
representable in fp16 (Qwen3-0.6B: all but 0.016%, all |x| < 7.6e-6), so storage loses ~nothing.

x: [M, K] fp32 (contiguous rows), w: [N, K] fp16, bias: [N] fp32 or None -> y: [M, N] fp32.
Accumulation is fp32 FMA (`input_precision="ieee"`), so results differ from cuBLAS fp32 only in
summation order.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


class TileConfig(NamedTuple):
    bm: int  # rows per program (GEMV path: rows padded to this power of two, <= 8)
    bn: int
    bk: int
    num_warps: int = 4
    num_stages: int = 2
    # "gemv": multiply-and-reduce for tiny M (no tl.dot, no padding to 16 rows);
    # "dot": tiled tl.dot; "dequant": convert W to fp32 in slices, then cuBLAS fp32 (large M,
    # where the conversion is cheap next to the GEMM and cuBLAS beats our dot path).
    mode: str = "dot"


DEQUANT_SLICE_BYTES = 64 << 20  # temporary fp32 weight slice (bounds memory for lm_head)


@triton.jit  # type: ignore[untyped-decorator]
def _w16a32_kernel(  # type: ignore[no-untyped-def]
    x_ptr, w_ptr, b_ptr, y_ptr,
    M, N, K,
    sxm, swn, sym,
    HAS_BIAS: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):  # fmt: skip
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        kk = k0 + rk
        x = tl.load(
            x_ptr + rm[:, None] * sxm + kk[None, :],
            mask=(rm[:, None] < M) & (kk[None, :] < K),
            other=0.0,
        )
        w = tl.load(
            w_ptr + rn[:, None] * swn + kk[None, :],
            mask=(rn[:, None] < N) & (kk[None, :] < K),
            other=0.0,
        )
        acc += tl.dot(x, tl.trans(w.to(tl.float32)), input_precision="ieee")
    if HAS_BIAS:
        acc += tl.load(b_ptr + rn, mask=rn < N, other=0.0)[None, :]
    tl.store(
        y_ptr + rm[:, None] * sym + rn[None, :], acc, mask=(rm[:, None] < M) & (rn[None, :] < N)
    )


@triton.jit  # type: ignore[untyped-decorator]
def _w16a32_gemv_kernel(  # type: ignore[no-untyped-def]
    x_ptr, w_ptr, b_ptr, y_ptr,
    M, N, K,
    sxm, swn, sym,
    HAS_BIAS: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):  # fmt: skip
    """Decode shapes (M <= 8): each program owns BN output columns for all M rows and streams its
    [BN, K] slice of W once. Memory-bound, so the goal is reading fp16 W at full bandwidth."""
    pid_n = tl.program_id(0)
    rm = tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        kk = k0 + rk
        w = tl.load(
            w_ptr + rn[:, None] * swn + kk[None, :],
            mask=(rn[:, None] < N) & (kk[None, :] < K),
            other=0.0,
        ).to(tl.float32)
        x = tl.load(
            x_ptr + rm[:, None] * sxm + kk[None, :],
            mask=(rm[:, None] < M) & (kk[None, :] < K),
            other=0.0,
        )
        acc += tl.sum(x[:, None, :] * w[None, :, :], axis=2)
    if HAS_BIAS:
        acc += tl.load(b_ptr + rn, mask=rn < N, other=0.0)[None, :]
    tl.store(
        y_ptr + rm[:, None] * sym + rn[None, :], acc, mask=(rm[:, None] < M) & (rn[None, :] < N)
    )


def default_config(m: int, n: int, k: int) -> TileConfig:
    """Mode and tiles by M; chosen from the `bench/w16a32_gemm.py` sweep (EVIDENCE E-12)."""
    if m <= 8:
        return TileConfig(1 << (m - 1).bit_length(), 16, 256, num_warps=2, mode="gemv")
    if m <= 16:
        return TileConfig(16, 128, 64, num_warps=2)
    return TileConfig(0, 0, 0, mode="dequant")


def _dequant_linear(x2: torch.Tensor, w: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    rows = max(1, DEQUANT_SLICE_BYTES // (4 * w.shape[1]))
    if w.shape[0] <= rows:
        return F.linear(x2, w.float(), bias)
    parts = [
        F.linear(x2, w[n0 : n0 + rows].float(), None if bias is None else bias[n0 : n0 + rows])
        for n0 in range(0, w.shape[0], rows)
    ]
    return torch.cat(parts, dim=1)


def w16a32_linear(
    x: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor | None = None,
    config: TileConfig | None = None,
) -> torch.Tensor:
    if x.dtype != torch.float32 or w.dtype != torch.float16:
        raise TypeError(f"expected fp32 x and fp16 w, got {x.dtype} and {w.dtype}")
    lead = x.shape[:-1]
    k = x.shape[-1]
    x2 = x.reshape(-1, k)
    if x2.stride(1) != 1:
        x2 = x2.contiguous()
    m, n = x2.shape[0], w.shape[0]
    if w.shape[1] != k or w.stride(1) != 1:
        raise ValueError(f"weight {tuple(w.shape)} incompatible with input {tuple(x.shape)}")
    if m == 0:
        return x.new_empty(*lead, n)
    cfg = config or default_config(m, n, k)
    if cfg.mode == "dequant":
        return _dequant_linear(x2, w, bias).reshape(*lead, n)
    y = torch.empty(m, n, device=x.device, dtype=torch.float32)
    if cfg.mode == "gemv":
        if m > cfg.bm:
            raise ValueError(f"GEMV config holds {cfg.bm} rows, got {m}")
        kernel = _w16a32_gemv_kernel
        grid = (triton.cdiv(n, cfg.bn), 1)
    else:
        kernel = _w16a32_kernel
        grid = (triton.cdiv(n, cfg.bn), triton.cdiv(m, cfg.bm))
    kernel[grid](
        x2, w, bias if bias is not None else w, y,
        m, n, k,
        x2.stride(0), w.stride(0), y.stride(0),
        HAS_BIAS=bias is not None, BM=cfg.bm, BN=cfg.bn, BK=cfg.bk,
        num_warps=cfg.num_warps, num_stages=cfg.num_stages,
    )  # fmt: skip
    return y.reshape(*lead, n)
