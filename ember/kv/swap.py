"""Host-memory pool for swap preemption (M5d, ADR-0013).

A swapped-out sequence's computed KV blocks and (hybrid models) its DeltaNet state slot wait
here until it is readmitted. Layout is block-major, `[num_blocks, layers, block_size, heads,
dim]`, so one block is one contiguous piece of host memory and a block can go to any free
place. The scheduler owns which host block/slot is free (`BlockAllocator`, `SlotAllocator`);
this class only moves bytes.

Copies are synchronous and run at the start of a step, when the GPU is idle anyway (the
previous step ended with its sampled tokens being read back). GPU -> host: gather the blocks
into one contiguous GPU tensor, copy it to a pinned staging buffer (fast DMA), scatter it into
the pool on the CPU. Host -> GPU is the reverse. The pool itself is ordinary (pageable) RAM:
pinning gigabytes is slow to set up and WSL2 caps RAM, and the staging copy is a CPU memcpy.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from ember.kv.paged import PagedKVCache
from ember.kv.state import StateSlotPool

if TYPE_CHECKING:
    from ember.engine.scheduler import SwapOp


class HostSwapPool:
    def __init__(
        self, kv: PagedKVCache, states: StateSlotPool | None, num_blocks: int, num_slots: int
    ) -> None:
        L, _, h, d = kv.k.shape
        bs = kv.block_size
        self.kv = kv
        self.states = states
        # torch.empty: pages are only touched (and counted against RAM) once something is swapped
        self.k = torch.empty(num_blocks, L, bs, h, d, dtype=kv.k.dtype)
        self.v = torch.empty_like(self.k)
        self.num_blocks = num_blocks
        self.num_slots = num_slots if states is not None else 0
        self.rec: torch.Tensor | None = None
        self.conv: torch.Tensor | None = None
        if states is not None:
            self.rec = torch.empty(num_slots, *states.recurrent[:, 0].shape, dtype=torch.float32)
            self.conv = torch.empty(num_slots, *states.conv[:, 0].shape, dtype=states.conv.dtype)
        self.pin = kv.k.is_cuda
        self.bytes_out = 0
        self.bytes_in = 0

    def num_bytes(self) -> int:
        n = 2 * self.k.numel() * self.k.element_size()
        if self.rec is not None and self.conv is not None:
            n += self.rec.numel() * 4 + self.conv.numel() * self.conv.element_size()
        return n

    def _gpu_blocks(self, t: torch.Tensor) -> torch.Tensor:
        """[L, num_blocks * bs, h, d] -> [L, num_blocks, bs, h, d] (a view)."""
        L, n, h, d = t.shape
        return t.view(L, n // self.kv.block_size, self.kv.block_size, h, d)

    def _to_host(self, src: torch.Tensor, pool: torch.Tensor, idx: list[int]) -> None:
        """src: [n, ...] contiguous on the device -> pool[idx]."""
        stage = torch.empty(src.shape, dtype=src.dtype, pin_memory=self.pin)
        stage.copy_(src)
        pool[torch.tensor(idx)] = stage
        self.bytes_out += src.numel() * src.element_size()

    def _from_host(self, pool: torch.Tensor, idx: list[int], device: torch.device) -> torch.Tensor:
        """pool[idx] -> [n, ...] on the device."""
        stage = torch.empty((len(idx), *pool.shape[1:]), dtype=pool.dtype, pin_memory=self.pin)
        torch.index_select(pool, 0, torch.tensor(idx), out=stage)
        self.bytes_in += stage.numel() * stage.element_size()
        return stage.to(device)

    def swap_out(self, ops: Sequence[SwapOp]) -> None:
        if not ops:
            return
        dev = self.kv.k.device
        gb = [b for op in ops for b in op.gpu_blocks]
        hb = [b for op in ops for b in op.host_blocks]
        g = torch.tensor(gb, device=dev)
        for gpu, pool in ((self.kv.k, self.k), (self.kv.v, self.v)):
            self._to_host(self._gpu_blocks(gpu)[:, g].transpose(0, 1).contiguous(), pool, hb)
        if self.states is not None:
            assert self.rec is not None
            assert self.conv is not None
            gs = torch.tensor([op.gpu_slot for op in ops], device=dev)
            hs = [op.host_slot for op in ops]
            self._to_host(self.states.recurrent[:, gs].transpose(0, 1).contiguous(), self.rec, hs)
            self._to_host(self.states.conv[:, gs].transpose(0, 1).contiguous(), self.conv, hs)

    def swap_in(self, ops: Sequence[SwapOp]) -> None:
        if not ops:
            return
        dev = self.kv.k.device
        gb = [b for op in ops for b in op.gpu_blocks]
        hb = [b for op in ops for b in op.host_blocks]
        g = torch.tensor(gb, device=dev)
        for gpu, pool in ((self.kv.k, self.k), (self.kv.v, self.v)):
            self._gpu_blocks(gpu)[:, g] = self._from_host(pool, hb, dev).transpose(0, 1)
        if self.states is not None:
            assert self.rec is not None
            assert self.conv is not None
            gs = torch.tensor([op.gpu_slot for op in ops], device=dev)
            hs = [op.host_slot for op in ops]
            self.states.recurrent[:, gs] = self._from_host(self.rec, hs, dev).transpose(0, 1)
            self.states.conv[:, gs] = self._from_host(self.conv, hs, dev).transpose(0, 1)
