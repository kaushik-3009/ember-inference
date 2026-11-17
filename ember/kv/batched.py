"""M2's KV cache for naive static batching: a [batch, max_len] slab per layer.

Every row reserves max_len slots for the whole batch's lifetime, and a finished row keeps its
slot until the whole batch finishes. Both wastes are what the paged cache + continuous batching
(M3) remove; this class exists to measure them.
"""

from __future__ import annotations

import torch


class BatchedKVCache:
    def __init__(
        self,
        num_layers: int,
        batch_size: int,
        max_len: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device | str,
    ) -> None:
        shape = (num_layers, batch_size, max_len, num_kv_heads, head_dim)
        self.k = torch.zeros(shape, dtype=dtype, device=device)
        self.v = torch.zeros(shape, dtype=dtype, device=device)
        self.max_len = max_len
        self.batch_size = batch_size
        # Tokens stored per row (identical across layers after a full forward).
        self.lengths = torch.zeros(batch_size, dtype=torch.long, device=device)

    def write(
        self,
        layer: int,
        rows: torch.Tensor,
        positions: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> None:
        """Scatter valid tokens: rows/positions [N] index the slab; k, v: [N, KV, D]."""
        self.k[layer, rows, positions] = k
        self.v[layer, rows, positions] = v

    def num_bytes(self) -> int:
        return 2 * self.k.numel() * self.k.element_size()
