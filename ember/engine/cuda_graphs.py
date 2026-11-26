"""CUDA graphs for decode steps (M4, ADR-0011).

Why: a decode step is ~1,700 small kernels, each launched from Python (~30-40 us of host work
apiece), so the GPU waits on the host for most of the step (EVIDENCE E-11, E-15). A CUDA graph
records the whole step's kernels once; replaying it is one launch, with the GPU walking the
recorded list by itself.

A graph replays *exactly* what was recorded: the same kernels, the same tensor addresses, the
same shapes. So:
  * Shapes: one graph per batch-size bucket (1, 2, 4, 8, ...). A step with n decode rows runs
    the smallest bucket >= n; the extra rows are padding.
  * Addresses: every per-step input (token ids, positions, KV write slots, block tables,
    context lengths, DeltaNet state slots) lives in one static device buffer that the graph
    reads. Each step fills a pinned host copy and does a single host->device copy into it.
  * Data-dependent control flow is not allowed, which is why attention needed the paged
    kernel first: it reads block tables and lengths on the device, the M3 gather did not.
  * Padding rows must not touch real data: they write K/V to a scratch block and use a scratch
    DeltaNet state slot, both reserved past the allocator's range (block `num_blocks`, slot
    `num_slots`), and attend to one token.
  * Memory: the graphs' intermediate tensors live in a private memory pool that stays reserved
    for the life of the graphs. The engine measures it at startup and takes it out of the KV
    budget (like the activation reserve).
Only pure-decode steps are graphed; steps with a prefill run eagerly (prefill is GPU-bound).
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch

from ember.engine.base import log
from ember.kv.paged import (
    DECODE_INDEX_DTYPE,
    DecodeAttn,
    PagedKVCache,
    SeqChunk,
    StateInputs,
    StepInputs,
)
from ember.kv.state import StateSlotPool
from ember.model.protocols import PagedModel

BUCKETS = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128)
N_FIELDS = 5  # input ids, positions, KV write slots, context lengths, state slots


class DecodeGraphs:
    def __init__(
        self,
        model: PagedModel,
        kv: PagedKVCache,
        states: StateSlotPool | None,
        block_size: int,
        max_model_len: int,
        max_rows: int,
        scratch_block: int,
        scratch_slot: int,
    ) -> None:
        self.model, self.kv, self.states = model, kv, states
        self.block_size = block_size
        self.width = -(-max_model_len // block_size)  # block-table columns
        self.buckets = sorted({b for b in BUCKETS if b < max_rows} | {max_rows})
        self.max_rows = max_rows
        self.scratch_block, self.scratch_slot = scratch_block, scratch_slot
        dev = model.device
        bm = max_rows
        self._host = torch.empty(
            bm * (N_FIELDS + self.width), dtype=DECODE_INDEX_DTYPE, pin_memory=True
        )
        self._np = self._host.numpy()
        self._dev = torch.empty_like(self._host, device=dev)
        f = [self._dev[i * bm : (i + 1) * bm] for i in range(N_FIELDS)]
        self._ids, self._pos, self._slot_map, self._lens, self._state_slots = f
        self._tables = self._dev[N_FIELDS * bm :].view(bm, self.width)
        self._arange = torch.arange(bm, device=dev)
        self._none = torch.empty(0, dtype=torch.long, device=dev)
        self._graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._logits: torch.Tensor | None = None  # [max_rows, vocab] graph output
        self.pool: Any = None  # the graphs' shared private memory pool
        self.capture_seconds = 0.0
        self._capture()

    # ---- capture ------------------------------------------------------------------------------

    def _inputs(self, b: int) -> StepInputs:
        """Step inputs for bucket b: views of the static buffers (what the graph records)."""
        rows = self._arange[:b]
        state = None
        if self.states is not None:
            state = StateInputs(rows, self._state_slots[:b], [], self._none)
        return StepInputs(
            input_ids=self._ids[:b], positions=self._pos[:b], slot_mapping=self._slot_map[:b],
            logits_index=rows, groups=[], num_tokens=b, state=state,
            decode=DecodeAttn(rows, self._tables[:b], self._lens[:b]),
            block_size=self.block_size,
        )  # fmt: skip

    def _fill_padding(self, start: int, end: int) -> None:
        bm, n = self.max_rows, self._np
        n[0 * bm + start : 0 * bm + end] = 0  # token id
        n[1 * bm + start : 1 * bm + end] = 0  # position
        n[2 * bm + start : 2 * bm + end] = self.scratch_block * self.block_size  # K/V write
        n[3 * bm + start : 3 * bm + end] = 1  # attend to that one scratch token
        n[4 * bm + start : 4 * bm + end] = self.scratch_slot
        tables = n[N_FIELDS * bm :].reshape(bm, self.width)
        tables[start:end, 0] = self.scratch_block

    def _capture(self) -> None:
        t0 = time.monotonic()
        self._fill_padding(0, self.max_rows)
        self._dev.copy_(self._host)
        side = torch.cuda.Stream()  # type: ignore[no-untyped-call]
        with torch.inference_mode():
            for b in reversed(self.buckets):  # largest first: the shared pool fits the rest
                inp = self._inputs(b)
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):  # warm-up: Triton compiles, cuBLAS picks kernels
                    for _ in range(2):
                        out = self.model.forward_paged(inp, self.kv, self.states)
                torch.cuda.current_stream().wait_stream(side)
                if self._logits is None:  # one output buffer shared by every bucket
                    self._logits = torch.empty(
                        self.max_rows, out.shape[1], dtype=out.dtype, device=out.device
                    )
                del out
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=self.pool):
                    out = self.model.forward_paged(inp, self.kv, self.states)
                    self._logits[:b].copy_(out)
                    del out  # its memory goes back to the pool for the next bucket
                self.pool = g.pool()
                self._graphs[b] = g
        torch.cuda.synchronize()
        self.capture_seconds = time.monotonic() - t0
        log.info(
            "CUDA graphs: %d decode buckets %s captured in %.1f s",
            len(self.buckets), self.buckets, self.capture_seconds,
        )  # fmt: skip

    # ---- replay -------------------------------------------------------------------------------

    def eligible(self, chunks: list[SeqChunk]) -> bool:
        """Pure decode steps that fit the largest bucket. A one-token mid-prompt chunk (chunked
        prefill, no logits) is not a decode row: the graph samples every row. Nor is a one-token
        chunk that restores or snapshots DeltaNet state (prefix caching): the graph does neither."""
        return len(chunks) <= self.max_rows and all(
            len(c.token_ids) == 1 and c.start > 0 and c.need_logits
            and c.restore_from < 0 and not c.snapshots
            for c in chunks
        )  # fmt: skip

    def run(self, chunks: list[SeqChunk]) -> torch.Tensor:
        """Logits [n, vocab] for a pure decode step, in chunk order. The returned tensor is the
        graph's output buffer: consume it before the next replay."""
        n = len(chunks)
        b = next(x for x in self.buckets if x >= n)
        bm, w, bs, h = self.max_rows, self.width, self.block_size, self._np
        tables = h[N_FIELDS * bm :].reshape(bm, w)
        for r, c in enumerate(chunks):
            p = c.start
            h[r] = c.token_ids[0]
            h[bm + r] = p
            h[2 * bm + r] = c.block_table[p // bs] * bs + p % bs
            h[3 * bm + r] = p + 1
            h[4 * bm + r] = c.state_slot if c.state_slot >= 0 else self.scratch_slot
            nb = p // bs + 1
            tables[r, :nb] = np.asarray(c.block_table[:nb], dtype=np.int64)
        if b > n:
            self._fill_padding(n, b)
        # The previous step's .tolist() synchronised, so its copy out of `_host` is complete.
        self._dev.copy_(self._host, non_blocking=True)
        self._graphs[b].replay()
        assert self._logits is not None
        return self._logits[:n]
