"""Weight storage layout (no Triton import: the loaders also run on CPU-only machines).

W16A32 matrices are stored K-major on CUDA (M4, ADR-0011): the values of an [N, K] weight laid
out as a contiguous [K, N] tensor and handed around as its transposed [N, K] view. A row of the
[K, N] storage is one coalesced load for the kernel, and its tiles feed `tl.dot` without a
transpose; everything else (shapes, `F.embedding`, `.float()`) sees an ordinary [N, K] tensor.
"""

from __future__ import annotations

import torch


def is_kmajor(w: torch.Tensor) -> bool:
    """An [N, K] weight that is a transposed view of a contiguous [K, N] tensor."""
    return w.dim() == 2 and w.stride(0) == 1 and w.stride(1) == w.shape[0] and w.shape[1] > 1


def to_kmajor(w: torch.Tensor) -> torch.Tensor:
    """Same [N, K] values, stored K-major."""
    return w.t().contiguous().t()


def stored_matrix(
    t: torch.Tensor, weight_dtype: torch.dtype, compute_dtype: torch.dtype
) -> torch.Tensor:
    """How the weight loaders store a big matrix: in `weight_dtype`, and K-major on CUDA when it
    will run through W16A32 (fp16 storage, fp32 compute)."""
    w = t.to(weight_dtype)
    if (
        w.is_cuda
        and w.dim() == 2
        and weight_dtype == torch.float16
        and compute_dtype == torch.float32
    ):
        return to_kmajor(w)
    return w
