"""M1's KV cache: one contiguous [max_len] buffer per layer for a single sequence.

This is the "naive contiguous cache" baseline that the paged cache (M3) is measured against: it
reserves `max_len` slots up front whether or not the sequence ever uses them.
"""

from __future__ import annotations

import torch


class ContiguousKVCache:
    def __init__(
        self,
        num_layers: int,
        max_len: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device | str,
    ) -> None:
        shape = (num_layers, max_len, num_kv_heads, head_dim)
        self.k = torch.empty(shape, dtype=dtype, device=device)
        self.v = torch.empty(shape, dtype=dtype, device=device)
        self.max_len = max_len
        self.length = 0  # tokens whose K/V are stored (same for every layer after a full step)

    def write(self, layer: int, start: int, k: torch.Tensor, v: torch.Tensor) -> None:
        """Store K/V for positions [start, start + T). k, v: [T, KV, D]."""
        end = start + k.shape[0]
        if end > self.max_len:
            raise ValueError(f"KV cache overflow: {end} > max_len {self.max_len}")
        self.k[layer, start:end] = k
        self.v[layer, start:end] = v

    def read(self, layer: int, end: int) -> tuple[torch.Tensor, torch.Tensor]:
        """K/V for positions [0, end): [end, KV, D] views (no copy)."""
        return self.k[layer, :end], self.v[layer, :end]

    def reset(self) -> None:
        self.length = 0

    def num_bytes(self) -> int:
        return 2 * self.k.numel() * self.k.element_size()
