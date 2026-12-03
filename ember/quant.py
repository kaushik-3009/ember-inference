"""Weight-only quantization (M6, ADR-0015).

INT8, symmetric, one fp32 scale per output channel (row of an [N, K] weight):
    scale[n] = max_k |W[n, k]| / 127,   q[n, k] = round(W[n, k] / scale[n]) in [-127, 127]
Activations and all math stay fp32 (like W16A32, ADR-0007: no tensor cores on TU117, so the
win is bytes read, not faster arithmetic). Decode reads every weight once per step, so halving
the bytes from fp16 is the point; prefill is compute-bound and should not change much.

INT4 (`bits=4`): symmetric, one scale per group of `group` input channels (round-to-nearest;
no GPTQ/AWQ calibration), two values per byte. Stored as uint8 [N, K/2] (low nibble = even k).

A tied embedding is quantized per row too, which is exactly the lm_head's per-output-channel
scale, so one int8 copy serves the embedding lookup and the lm_head GEMM.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class QWeight:
    """A quantized [N, K] weight. `q` is int8 [N, K] (bits 8; K-major on CUDA, like W16A32) or
    uint8 [N, K/2] packed nibbles (bits 4, row-major); `scale` is fp32 [N] (bits 8) or
    [N, K/group] (bits 4)."""

    q: torch.Tensor
    scale: torch.Tensor
    bits: int = 8
    group: int = 0  # bits 4: input channels per scale

    @property
    def shape(self) -> torch.Size:
        n = self.q.shape[0]
        k = self.q.shape[1] * (2 if self.bits == 4 else 1)
        return torch.Size((n, k))

    @property
    def dtype(self) -> torch.dtype:
        return self.q.dtype

    @property
    def device(self) -> torch.device:
        return self.q.device

    @property
    def is_cuda(self) -> bool:
        return self.q.is_cuda

    def nbytes(self) -> int:
        return self.q.numel() * self.q.element_size() + self.scale.numel() * 4

    def dequantize(self, rows: slice | None = None) -> torch.Tensor:
        """fp32 [N, K] (or a row slice of it)."""
        q = self.q if rows is None else self.q[rows]
        s = self.scale if rows is None else self.scale[rows]
        if self.bits == 8:
            return q.float() * s[:, None]
        lo = (q & 0xF).to(torch.int8) - 8
        hi = (q >> 4).to(torch.int8) - 8
        w = torch.stack([lo, hi], dim=-1).reshape(q.shape[0], -1).float()
        return (w.reshape(w.shape[0], -1, self.group) * s[:, :, None]).reshape(w.shape[0], -1)


def quantize(w: torch.Tensor, bits: int = 8, group: int = 128) -> QWeight:
    """Round-to-nearest symmetric quantization of an [N, K] weight (any float dtype)."""
    w32 = w.float()
    if bits == 8:
        scale = (w32.abs().amax(dim=1) / 127).clamp(min=1e-12)
        q = torch.round(w32 / scale[:, None]).clamp(-127, 127).to(torch.int8)
        return QWeight(q, scale, 8)
    if bits == 4:
        n, k = w32.shape
        if k % group or group % 2:
            raise ValueError(f"K={k} not a multiple of group {group}")
        g = w32.reshape(n, k // group, group)
        scale = (g.abs().amax(dim=2) / 7).clamp(min=1e-12)  # [-7, 7] symmetric, +8 offset
        q = (torch.round(g / scale[:, :, None]).clamp(-7, 7) + 8).to(torch.uint8).reshape(n, k)
        packed = q[:, 0::2] | (q[:, 1::2] << 4)
        return QWeight(packed.contiguous(), scale.contiguous(), 4, group)
    raise ValueError(f"bits must be 8 or 4, not {bits}")


def qlinear(x: torch.Tensor, w: QWeight, bias: torch.Tensor | None = None) -> torch.Tensor:
    """y = x @ W.T (+ b) for a quantized W: the Triton kernels on CUDA, dequantize on CPU."""
    if x.is_cuda:
        from ember.kernels.wq import wq_linear

        return wq_linear(x, w, bias)
    return F.linear(x, w.dequantize().to(x.dtype), bias)


def qembedding(ids: torch.Tensor, w: QWeight) -> torch.Tensor:
    """Embedding rows of a quantized table (fp32)."""
    if w.bits != 8:
        raise ValueError("embedding tables are quantized to INT8 only")
    return F.embedding(ids, w.q).float() * w.scale[ids][..., None]


def _is_matrix_field(name: str) -> bool:
    return name.endswith("_proj") or name.startswith(("in_proj", "out_proj"))


def quantize_model(model: object, bits: int = 8, group: int = 128) -> dict[str, int]:
    """Replace every projection matrix of a loaded model (`model.w`) with a QWeight, in place,
    one at a time (the fp16 copy is freed as it goes). The embedding and lm_head are INT8 at
    either width (per row; tied ones share one copy). Returns bytes before/after."""
    from dataclasses import fields, is_dataclass

    from ember.kernels.layout import to_kmajor

    before = after = 0
    # Quantizing in place on the GPU interleaves the new small tensors with the freed fp16 ones
    # (and the fp32 temporaries), so PyTorch's allocator keeps most segments partly used and
    # cannot return them: measured 760 MiB allocated but 2,060 MiB reserved, and the engine's
    # free-memory check then sized the KV pool *smaller* than with fp16 weights (E-29). So each
    # result is parked on the CPU, the pool is emptied once, and everything is moved back.
    staged: list[tuple[QWeight, torch.device]] = []

    def q(t: torch.Tensor, b: int) -> QWeight:
        nonlocal before, after
        before += t.numel() * t.element_size()
        qw = quantize(t, b, group)
        if t.is_cuda:
            qw.q, qw.scale = qw.q.cpu(), qw.scale.cpu()
            staged.append((qw, t.device))
        after += qw.nbytes()
        return qw

    def walk(obj: object) -> None:
        if not is_dataclass(obj):
            return
        for f in fields(obj):
            v = getattr(obj, f.name)
            if isinstance(v, torch.Tensor) and v.dim() == 2 and _is_matrix_field(f.name):
                setattr(obj, f.name, q(v, bits))
            elif is_dataclass(v):
                walk(v)

    w = model.w  # type: ignore[attr-defined]
    for layer in w.layers:
        walk(layer)
    tied = w.lm_head is w.embed
    w.embed = q(w.embed, 8)
    w.lm_head = w.embed if tied else q(w.lm_head, 8)
    model.weight_dtype = torch.int8 if bits == 8 else torch.uint8  # type: ignore[attr-defined]
    if staged:
        torch.cuda.empty_cache()
        for qw, dev in staged:  # K-major on the CPU: `.to()` keeps the strides
            qw.q = (to_kmajor(qw.q) if qw.bits == 8 else qw.q).to(dev)
            qw.scale = qw.scale.to(dev)
            assert qw.bits != 8 or qw.q.stride(0) == 1
        torch.cuda.empty_cache()
    return {"bytes_before": before, "bytes_after": after}
