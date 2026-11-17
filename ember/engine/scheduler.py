"""Continuous-batching scheduler over a paged KV pool (ADR-0009). Pure Python, no model.

Each step:
  1. Every running sequence gets one decode token. If its last block is full it needs a new
     block; when the pool is empty the most recently admitted running sequence is preempted
     (LIFO): its blocks are freed and it goes back to the *front* of the waiting queue keeping
     its generated tokens, to be re-prefilled later (preemption by recompute).
  2. Waiting sequences are admitted strictly FCFS while the step's token budget, the running-seq
     cap and the free blocks (keeping a watermark of free blocks for running seqs to grow into)
     allow. No admission in a step that preempted (that would just thrash).
  3. The step is one ragged batch: decode tokens and full (re-)prefills together.

Hybrid models (Qwen3.5, ADR-0010) also need one fixed-size DeltaNet state slot per running
sequence. With a `SlotAllocator`, admission needs a free slot as well as free blocks, the
running cap becomes min(max_num_seqs, num_slots), and preemption/finish free the slot too.
A running sequence never needs a second slot, so slots never cause preemption.

The scheduler owns `num_computed` (tokens whose K/V is in the pool), the block tables and the
slot ids. The engine appends sampled tokens to `seq.tokens` and calls `on_step_done`/`finish`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

from ember.kv.allocator import BlockAllocator
from ember.kv.paged import SeqChunk
from ember.kv.state import SlotAllocator


@dataclass(eq=False)
class SchedSeq:
    seq_id: str
    tokens: list[int]  # prompt + generated so far (shared with the engine's Seq)
    payload: Any = None  # the engine's per-request state
    num_computed: int = 0
    block_table: list[int] = field(default_factory=list)
    num_preemptions: int = 0
    state_slot: int = -1  # hybrid models: DeltaNet state slot while running (-1 = none)


@dataclass
class StepPlan:
    seqs: list[SchedSeq]
    chunks: list[SeqChunk]
    preempted: list[SchedSeq]
    num_prefill_tokens: int
    num_decode_tokens: int


def blocks_for(n_tokens: int, block_size: int) -> int:
    return -(-n_tokens // block_size)


class Scheduler:
    def __init__(
        self,
        allocator: BlockAllocator,
        block_size: int,
        max_num_seqs: int,
        max_num_batched_tokens: int,
        max_model_len: int,
        watermark_blocks: int = 1,
        slots: SlotAllocator | None = None,
    ) -> None:
        if max_num_batched_tokens < max_model_len:
            raise ValueError("max_num_batched_tokens must be >= max_model_len (no chunked prefill)")
        if blocks_for(max_model_len, block_size) + watermark_blocks > allocator.num_blocks:
            raise ValueError(
                f"KV pool of {allocator.num_blocks} blocks cannot hold one max_model_len sequence"
            )
        self.alloc = allocator
        self.block_size = block_size
        self.slots = slots
        self.max_num_seqs = min(max_num_seqs, slots.num_slots) if slots else max_num_seqs
        self.max_num_batched_tokens = max_num_batched_tokens
        self.max_model_len = max_model_len
        self.watermark = watermark_blocks
        self.waiting: deque[SchedSeq] = deque()
        self.running: list[SchedSeq] = []  # in admission order (preempt from the end)
        self.num_preemptions = 0

    @property
    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    def add(self, seq: SchedSeq) -> None:
        if len(seq.tokens) >= self.max_model_len:
            raise ValueError("prompt does not leave room for one generated token")
        self.waiting.append(seq)

    def remove_waiting(self, seq: SchedSeq) -> None:
        self.waiting.remove(seq)

    def finish(self, seq: SchedSeq) -> None:
        """Release a running sequence (finished, cancelled or failed)."""
        self.running.remove(seq)
        self._release(seq)

    def _release(self, seq: SchedSeq) -> None:
        for b in seq.block_table:
            self.alloc.free(b)
        seq.block_table = []
        seq.num_computed = 0
        if self.slots is not None and seq.state_slot >= 0:
            self.slots.free(seq.state_slot)
        seq.state_slot = -1

    def _preempt_last(self) -> SchedSeq:
        victim = self.running.pop()
        self._release(victim)
        victim.num_preemptions += 1
        self.num_preemptions += 1
        self.waiting.appendleft(victim)
        return victim

    def schedule(self) -> StepPlan:
        bs = self.block_size
        preempted: list[SchedSeq] = []

        # 1. one decode token per running sequence; grow block tables, preempting LIFO.
        i = 0
        while i < len(self.running):
            seq = self.running[i]
            need = blocks_for(seq.num_computed + 1, bs) - len(seq.block_table)
            while need > 0 and self.alloc.num_free < need:
                victim = self._preempt_last()
                preempted.append(victim)
                if victim is seq:
                    break
            if seq not in self.running:
                break  # seq itself was the last one and got preempted
            if need > 0:
                seq.block_table += self.alloc.allocate_many(need)
            i += 1
        decode = list(self.running)
        budget = self.max_num_batched_tokens - len(decode)

        # 2. admit FCFS (whole remaining sequence: prompt, or prompt + generated on recompute).
        admitted: list[SchedSeq] = []
        while self.waiting and not preempted:
            seq = self.waiting[0]
            n = len(seq.tokens)
            need = blocks_for(n, bs)
            if (
                len(self.running) >= self.max_num_seqs
                or n > budget
                or self.alloc.num_free - need < self.watermark
                or (self.slots is not None and self.slots.num_free == 0)
            ):
                break  # FCFS: never skip the head of the queue
            self.waiting.popleft()
            seq.block_table = self.alloc.allocate_many(need)
            if self.slots is not None:
                seq.state_slot = self.slots.allocate()
            self.running.append(seq)
            admitted.append(seq)
            budget -= n

        chunks = [
            SeqChunk([s.tokens[s.num_computed]], s.num_computed, s.block_table,
                     state_slot=s.state_slot)
            for s in decode
        ] + [SeqChunk(s.tokens, 0, s.block_table, state_slot=s.state_slot) for s in admitted]  # fmt: skip
        n_prefill = sum(len(s.tokens) for s in admitted)
        return StepPlan(decode + admitted, chunks, preempted, n_prefill, len(decode))

    def on_step_done(self, plan: StepPlan) -> None:
        """Every chunk's tokens now have K/V in the pool."""
        for seq, chunk in zip(plan.seqs, plan.chunks, strict=True):
            seq.num_computed = chunk.start + len(chunk.token_ids)

    def check(self) -> None:
        """I1 conservation + I4 ownership: no block is owned twice, owned blocks are in use."""
        self.alloc.check()
        owned: list[int] = [b for s in self.running for b in s.block_table]
        assert len(owned) == len(set(owned)), "block owned by two sequences"
        assert len(owned) == self.alloc.num_used, (
            f"{self.alloc.num_used} blocks in use, {len(owned)} owned"
        )
        for s in self.waiting:
            assert not s.block_table, "waiting seq holds blocks"
            assert s.num_computed == 0, "waiting seq has computed tokens"
            assert s.state_slot == -1, "waiting seq holds a state slot"
        if self.slots is not None:  # I4b: one slot per running seq, none shared, none leaked
            self.slots.check()
            held = [s.state_slot for s in self.running]
            assert all(x >= 0 for x in held), "running seq without a state slot"
            assert len(held) == len(set(held)), "state slot held by two sequences"
            assert len(held) == self.slots.num_used, (
                f"{self.slots.num_used} slots in use, {len(held)} held"
            )
        for s in self.running:
            assert len(s.block_table) >= blocks_for(s.num_computed, self.block_size)
