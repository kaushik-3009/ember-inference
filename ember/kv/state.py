"""Fixed-size per-sequence state for hybrid models: the DeltaNet state slot pool (ADR-0010).

A Gated DeltaNet layer keeps one [Hv, Dk, Dv] matrix per sequence (plus the last K-1 conv
inputs) instead of a KV cache that grows. Its size does not depend on the sequence length, so
paging it buys nothing: we preallocate `num_slots` whole slots once and hand one to each running
sequence.

* `SlotAllocator` is the bookkeeping (pure Python, used by the scheduler): a free list of slot
  ids. Invariant I4b: free + held = total, no slot is held twice (checked by the scheduler).
* `StateSlotPool` is the storage (GPU tensors), indexed by slot id:
    recurrent [n_linear_layers, num_slots, Hv, Dk, Dv] fp32
    conv      [n_linear_layers, num_slots, conv_dim, K-1]
  Layer-major, so one layer's states for a batch of slots is a single gather: `recurrent[l][ids]`.

A slot is reset when a sequence starts (its first chunk has start == 0): the model zeroes it
before use, so a reused or recomputed slot never leaks state from its previous owner.
"""

from __future__ import annotations

from collections import deque

import torch


class OutOfSlots(Exception):
    """No free state slot (the scheduler checks `num_free` first, so this is a bug if raised)."""


class SlotAllocator:
    def __init__(self, num_slots: int) -> None:
        if num_slots < 1:
            raise ValueError("need at least one state slot")
        self.num_slots = num_slots
        self._free: deque[int] = deque(range(num_slots))
        self._held = [False] * num_slots

    @property
    def num_free(self) -> int:
        return len(self._free)

    @property
    def num_used(self) -> int:
        return self.num_slots - len(self._free)

    def allocate(self) -> int:
        if not self._free:
            raise OutOfSlots
        s = self._free.popleft()
        assert not self._held[s], f"slot {s} on the free list but held"
        self._held[s] = True
        return s

    def free(self, s: int) -> None:
        if not self._held[s]:
            raise ValueError(f"double free of state slot {s}")
        self._held[s] = False
        self._free.append(s)

    def check(self) -> None:
        free = set(self._free)
        assert len(free) == len(self._free), "duplicate slot in free list"
        for s in range(self.num_slots):
            assert self._held[s] == (s not in free), f"slot {s}: held={self._held[s]}"


class StateSlotPool:
    def __init__(
        self,
        num_layers: int,
        num_slots: int,
        num_heads: int,
        k_dim: int,
        v_dim: int,
        conv_dim: int,
        conv_width: int,
        conv_dtype: torch.dtype,
        device: torch.device | str,
    ) -> None:
        self.recurrent = torch.zeros(
            num_layers, num_slots, num_heads, k_dim, v_dim, dtype=torch.float32, device=device
        )
        self.conv = torch.zeros(
            num_layers, num_slots, conv_dim, conv_width - 1, dtype=conv_dtype, device=device
        )
        self.num_slots = num_slots

    @staticmethod
    def bytes_per_slot(
        num_layers: int,
        num_heads: int,
        k_dim: int,
        v_dim: int,
        conv_dim: int,
        conv_width: int,
        conv_dtype: torch.dtype,
    ) -> int:
        rec = num_heads * k_dim * v_dim * 4
        conv = conv_dim * (conv_width - 1) * conv_dtype.itemsize
        return num_layers * (rec + conv)

    def num_bytes(self) -> int:
        return (
            self.recurrent.numel() * self.recurrent.element_size()
            + self.conv.numel() * self.conv.element_size()
        )

    def reset(self, slots: torch.Tensor) -> None:
        """Zero the given slots in every layer (a sequence is starting in them)."""
        self.recurrent[:, slots] = 0
        self.conv[:, slots] = 0

    def copy_slots(self, src: torch.Tensor, dst: torch.Tensor) -> None:
        """Copy whole slots (every layer) src[i] -> dst[i]: a prefix-cache hit loads a state
        snapshot into the sequence's own slot (a copy, never an alias: invariant I4b)."""
        self.recurrent[:, dst] = self.recurrent[:, src]
        self.conv[:, dst] = self.conv[:, src]
