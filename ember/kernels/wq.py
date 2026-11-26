"""Weight-only quantized linear layers (M6, ADR-0015): fp32 activations, INT8 or INT4 weights.

INT8 weights are stored K-major like W16A32's (ADR-0011) and run through the same two loop
shapes: rank-1 FMA updates for decode rows, `tl.dot` tiles for more rows. The per-output-channel
scale is applied once to the accumulator (W = q * s[n], so x @ W.T = (x @ q.T) * s), so the
inner loop is identical to W16A32's with an int8 load in place of the fp16 one.

INT4 weights are packed row-major (two per byte, one scale per group of input channels). A
decode-shaped GEMV kernel unpacks in registers; more rows dequantize to fp32 in slices and use
cuBLAS (prefill is compute-bound, the conversion is a small fraction of it).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from ember.kernels.layout import is_kmajor
from ember.kernels.w16a32 import DEQUANT_SLICE_BYTES, TileConfig, _split_k, default_kmajor_config
from ember.quant import QWeight


@triton.jit  # type: ignore[untyped-decorator]
def _w8a32_kmajor_kernel(  # type: ignore[no-untyped-def]
    x_ptr, wt_ptr, s_ptr, b_ptr, y_ptr,
    M, N, K, k_per_split,
    sxm, swk, sym,
    HAS_BIAS: tl.constexpr, RANK1: tl.constexpr, SPLIT: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):  # fmt: skip
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_s = tl.program_id(2)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    mmask = rm < M
    nmask = rn < N
    k_lo = pid_s * k_per_split
    k_hi = tl.minimum(K, k_lo + k_per_split)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(k_lo, k_hi, BK):
        if RANK1:
            for kk in tl.static_range(BK):
                kin = (k0 + kk) < k_hi
                xc = tl.load(x_ptr + rm * sxm + k0 + kk, mask=mmask & kin, other=0.0)
                wr = tl.load(wt_ptr + (k0 + kk) * swk + rn, mask=nmask & kin, other=0)
                acc += xc[:, None] * wr.to(tl.float32)[None, :]
        else:
            kk = k0 + tl.arange(0, BK)
            kin = kk < k_hi
            x = tl.load(x_ptr + rm[:, None] * sxm + kk[None, :], mask=mmask[:, None] & kin[None, :],
                        other=0.0)  # fmt: skip
            w = tl.load(wt_ptr + kk[:, None] * swk + rn[None, :], mask=kin[:, None] & nmask[None, :],
                        other=0)  # fmt: skip
            acc += tl.dot(x, w.to(tl.float32), input_precision="ieee")
    acc *= tl.load(s_ptr + rn, mask=nmask, other=0.0)[None, :]
    if HAS_BIAS and SPLIT == 1:
        acc += tl.load(b_ptr + rn, mask=nmask, other=0.0)[None, :]
    out = y_ptr + pid_s * M * sym + rm[:, None] * sym + rn[None, :]
    tl.store(out, acc, mask=mmask[:, None] & nmask[None, :])


@triton.jit  # type: ignore[untyped-decorator]
def _w4a32_gemv_kernel(  # type: ignore[no-untyped-def]
    x_ptr, w_ptr, s_ptr, b_ptr, y_ptr,
    M, N, K,
    sxm, swn, ssn, sym,
    HAS_BIAS: tl.constexpr, GROUP: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr,
):  # fmt: skip
    """Decode rows (M <= 8): each program owns BN output channels and streams their packed
    [BN, K/2] bytes once, one quantization group (GROUP input channels) per iteration."""
    pid_n = tl.program_id(0)
    rm = tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rh = tl.arange(0, GROUP // 2)  # byte j of a group holds k = 2j (low) and 2j + 1 (high)
    mmask = rm < M
    nmask = rn < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for g in range(0, K // GROUP):
        b = tl.load(w_ptr + rn[:, None] * swn + g * (GROUP // 2) + rh[None, :],
                    mask=nmask[:, None], other=8)  # fmt: skip
        lo = ((b & 0xF).to(tl.int32) - 8).to(tl.float32)
        hi = ((b >> 4).to(tl.int32) - 8).to(tl.float32)
        k0 = g * GROUP + 2 * rh
        xe = tl.load(x_ptr + rm[:, None] * sxm + k0[None, :], mask=mmask[:, None], other=0.0)
        xo = tl.load(x_ptr + rm[:, None] * sxm + k0[None, :] + 1, mask=mmask[:, None], other=0.0)
        part = tl.sum(xe[:, None, :] * lo[None, :, :] + xo[:, None, :] * hi[None, :, :], axis=2)
        s = tl.load(s_ptr + rn * ssn + g, mask=nmask, other=0.0)
        acc += part * s[None, :]
    if HAS_BIAS:
        acc += tl.load(b_ptr + rn, mask=nmask, other=0.0)[None, :]
    tl.store(y_ptr + rm[:, None] * sym + rn[None, :], acc, mask=mmask[:, None] & nmask[None, :])


def _dequant_linear(x2: torch.Tensor, w: QWeight, bias: torch.Tensor | None) -> torch.Tensor:
    n, k = w.shape
    rows = max(1, DEQUANT_SLICE_BYTES // (4 * k))
    parts = [
        F.linear(x2, w.dequantize(slice(n0, n0 + rows)),
                 None if bias is None else bias[n0 : n0 + rows])
        for n0 in range(0, n, rows)
    ]  # fmt: skip
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)


def wq_linear(
    x: torch.Tensor, w: QWeight, bias: torch.Tensor | None = None, config: TileConfig | None = None
) -> torch.Tensor:
    if x.dtype != torch.float32:
        raise TypeError(f"expected fp32 x, got {x.dtype}")
    lead = x.shape[:-1]
    n, k = w.shape
    if x.shape[-1] != k:
        raise ValueError(f"weight {tuple(w.shape)} incompatible with input {tuple(x.shape)}")
    x2 = x.reshape(-1, k)
    if x2.stride(1) != 1:
        x2 = x2.contiguous()
    m = x2.shape[0]
    if m == 0:
        return x.new_empty(*lead, n)
    if w.bits == 4:
        if m > 8:
            return _dequant_linear(x2, w, bias).reshape(*lead, n)
        y = torch.empty(m, n, device=x.device, dtype=torch.float32)
        bm = 1 << (m - 1).bit_length()
        bn = 32
        _w4a32_gemv_kernel[(triton.cdiv(n, bn),)](
            x2, w.q, w.scale, bias if bias is not None else w.scale, y,
            m, n, k,
            x2.stride(0), w.q.stride(0), w.scale.stride(0), y.stride(0),
            HAS_BIAS=bias is not None, GROUP=w.group, BM=bm, BN=bn, num_warps=4,
        )  # fmt: skip
        return y.reshape(*lead, n)
    if not is_kmajor(w.q):
        raise ValueError("INT8 weights are stored K-major on CUDA")
    cfg = config or default_kmajor_config(m, n, k)
    if cfg.mode == "dequant":
        return _dequant_linear(x2, w, bias).reshape(*lead, n)
    split = _split_k(cfg, m, n, k)
    per = triton.cdiv(triton.cdiv(k, split), cfg.bk) * cfg.bk
    split = triton.cdiv(k, per)
    y = torch.empty(split, m, n, device=x.device, dtype=torch.float32)
    _w8a32_kmajor_kernel[(triton.cdiv(n, cfg.bn), triton.cdiv(m, cfg.bm), split)](
        x2, w.q, w.scale, bias if bias is not None else w.scale, y,
        m, n, k, per,
        x2.stride(0), w.q.stride(1), n,
        HAS_BIAS=bias is not None, RANK1=cfg.mode == "r1", SPLIT=split,
        BM=cfg.bm, BN=cfg.bn, BK=cfg.bk, num_warps=cfg.num_warps, num_stages=cfg.num_stages,
    )  # fmt: skip
    out = y[0] if split == 1 else y.sum(0)
    if split > 1 and bias is not None:
        out = out + bias
    return out.reshape(*lead, n)
