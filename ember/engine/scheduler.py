"""Continuous-batching scheduler over a paged KV pool (ADR-0009). Pure Python, no model.

Each step (token budget `max_num_batched_tokens`):
  1. Every *decoding* running sequence (all tokens but the last sampled one computed) gets one
     decode token. If its last block is full it needs a new block; when the pool is empty the
     most recently admitted running sequence is preempted (LIFO): its blocks are freed and it
     goes back to the *front* of the waiting queue keeping its generated tokens, to be
     re-prefilled later (preemption by recompute).
  2. Running sequences still *prefilling* (chunked prefill, M5) get their next chunk, in
     admission order, as far as the remaining budget allows.
  3. Waiting sequences are admitted in policy order (FCFS by default; shortest-prompt-first
     or tenant-fair, M5c, ember/engine/policy.py; preempted sequences always first) while the
     budget (at least one token), the running-seq cap and the free blocks (blocks for the
     whole sequence, keeping a watermark of free blocks for running seqs to grow into) allow. A prompt longer than the remaining
     budget is admitted with a first chunk and finishes over later steps. No admission in a
     step that preempted (that would just thrash).
  4. The step is one ragged batch: decode tokens and prefill chunks together. Only a chunk that
     ends the sequence's known tokens asks for logits (`need_logits`); mid-prompt chunks only
     fill the KV cache (and the DeltaNet state).

Blocks for a whole sequence are allocated at admission, so later chunks never need blocks and
chunking never causes preemption. With a budget >= every prompt, this is exactly the M3
scheduler (whole prompts in one step).

Hybrid models (Qwen3.5, ADR-0010) also need one fixed-size DeltaNet state slot per running
sequence. With a `SlotAllocator`, admission needs a free slot as well as free blocks, the
running cap becomes min(max_num_seqs, num_slots), and preemption/finish free the slot too.
A running sequence never needs a second slot, so slots never cause preemption.

Prefix caching (M5, ADR-0012), when enabled: every full block is published under the chain
hash of the tokens up to its end once its K/V is computed. At admission the scheduler looks up
the longest run of leading full blocks already cached, takes references to them instead of new
blocks and starts the sequence at that position (always leaving at least one token to compute,
so the last chunk produces logits). Released hashed blocks stay cached (LRU) until a new
allocation needs them. Hybrid models can only start where a DeltaNet state snapshot exists, so
the hit is cut back to the longest cached prefix that has one. The scheduler reserves snapshot
slots at up to two block boundaries of each new prefill: where the sequence stops matching the
cache (a branch point other prompts are likely to share) and its last block boundary (a later
turn of the same conversation starts with it). The model copies the state there in the middle
of the prefill, so taking a snapshot costs no extra step.

Swap preemption (M5d, ADR-0013), when enabled with a host pool: a preempted sequence's computed
KV blocks (and its DeltaNet state slot) are copied to host memory instead of being thrown away,
and copied back into fresh blocks when it is readmitted, so nothing is recomputed. The plan
carries the copies (`swap_out`, `swap_in`); the engine runs them at the start of the step,
before the forward pass that may reuse the freed blocks. A step never has both: admission (the
only swap-in) is skipped in a step that preempted. If the host pool is full, the victim is
preempted by recompute as before.

The scheduler owns `num_computed` (tokens whose K/V is in the pool), the block tables and the
slot ids. The engine appends sampled tokens to `seq.tokens` and calls `on_step_done`/`finish`.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ember.engine.policy import Policy, make_policy
from ember.kv.allocator import BlockAllocator
from ember.kv.paged import SeqChunk
from ember.kv.prefix import SnapshotCache, extend_chain_hashes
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
    # prefix caching (M5)
    block_hashes: list[bytes] = field(default_factory=list)  # chain hashes of full blocks
    num_registered: int = 0  # leading blocks of block_table published in the prefix cache
    restore_from: int = -1  # snapshot slot to load the DeltaNet state from before computing
    snap_points: list[tuple[int, int]] = field(default_factory=list)  # (position, snapshot slot)
    num_cached_tokens: int = 0  # tokens served from the prefix cache at the last admission
    # admission policies (M5c)
    tenant: str = "default"
    arrival: float = 0.0  # scheduler clock at `add`
    # swap preemption (M5d): where the computed KV / DeltaNet state wait while swapped out
    host_blocks: list[int] = field(default_factory=list)
    host_slot: int = -1


@dataclass(frozen=True)
class SwapOp:
    """Copy KV blocks gpu_blocks[i] <-> host_blocks[i] (and, hybrid, the DeltaNet state slot)
    between the GPU pool and the host pool."""

    gpu_blocks: tuple[int, ...]
    host_blocks: tuple[int, ...]
    gpu_slot: int = -1
    host_slot: int = -1


@dataclass
class StepPlan:
    seqs: list[SchedSeq]
    chunks: list[SeqChunk]
    preempted: list[SchedSeq]
    num_prefill_tokens: int
    num_decode_tokens: int
    swap_out: list[SwapOp] = field(default_factory=list)  # before the step: GPU -> host
    swap_in: list[SwapOp] = field(default_factory=list)  # before the step: host -> GPU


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
        prefix_caching: bool = False,
        snapshots: SnapshotCache | None = None,
        policy: str | Policy = "fcfs",
        clock: Callable[[], float] = time.monotonic,
        host_blocks: BlockAllocator | None = None,
        host_slots: SlotAllocator | None = None,
        drafter: Callable[[SchedSeq], list[int]] | None = None,
        max_draft_tokens: int | None = None,
        spec_gate: Callable[[list[SchedSeq], list[list[int]]], bool] | None = None,
    ) -> None:
        if max_num_batched_tokens < 1:
            raise ValueError("max_num_batched_tokens must be >= 1")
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
        # Hybrid models need state snapshots to start mid-sequence; with no snapshot slots no
        # hit is possible, so prefix caching stays off.
        self.prefix_caching = prefix_caching and (
            slots is None or (snapshots is not None and snapshots.capacity > 0)
        )
        self.snapshots = snapshots if self.prefix_caching and slots is not None else None
        self.num_query_tokens = 0  # tokens looked up at admission (prefix caching on)
        self.num_hit_tokens = 0  # of which served from the cache
        self.policy: Policy = make_policy(policy) if isinstance(policy, str) else policy
        self.clock = clock
        # Speculative decoding (M6, ADR-0014): draft tokens for a decoding sequence; its decode
        # chunk becomes a verify chunk [last token, drafts...] with logits at every position.
        self.drafter = drafter
        # Cap on draft tokens per step (default max_num_seqs): bounds the logits rows of a step
        # (1 + drafts per verify chunk), which the activation profile must cover.
        self.spec_gate = spec_gate
        self.max_draft_tokens = self.max_num_seqs if max_draft_tokens is None else max_draft_tokens
        # Swap preemption (M5d): on when there is a host pool (with host state slots on hybrids).
        if host_blocks is not None and (slots is None) != (host_slots is None):
            raise ValueError("swap needs host state slots exactly when the model has state slots")
        self.host_blocks = host_blocks
        self.host_slots = host_slots
        self.num_swap_outs = 0
        self.num_swap_ins = 0
        self._swap_out: list[SwapOp] = []

    @property
    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    def add(self, seq: SchedSeq) -> None:
        if len(seq.tokens) >= self.max_model_len:
            raise ValueError("prompt does not leave room for one generated token")
        seq.arrival = self.clock()
        self.policy.on_add(seq, [*self.running, *self.waiting])
        self.waiting.append(seq)

    def _next_waiting(self) -> SchedSeq:
        """Preempted sequences first (most recently preempted at the front), else the policy's
        choice among new ones."""
        if self.waiting[0].num_preemptions > 0:
            return self.waiting[0]
        return self.policy.pick(self.waiting, self.clock())

    def remove_waiting(self, seq: SchedSeq) -> None:
        self.waiting.remove(seq)
        self._free_host(seq)

    def _free_host(self, seq: SchedSeq) -> None:
        if self.host_blocks is not None:
            for b in seq.host_blocks:
                self.host_blocks.free(b)
        seq.host_blocks = []
        if self.host_slots is not None and seq.host_slot >= 0:
            self.host_slots.free(seq.host_slot)
        seq.host_slot = -1

    def finish(self, seq: SchedSeq) -> None:
        """Release a running sequence (finished, cancelled or failed)."""
        self.running.remove(seq)
        self._release(seq)

    def _release(self, seq: SchedSeq, keep_computed: bool = False) -> None:
        for b in seq.block_table:
            self.alloc.free(b)
        seq.block_table = []
        if not keep_computed:
            seq.num_computed = 0
        seq.num_registered = 0
        seq.restore_from = -1
        if self.snapshots is not None:
            for _, snap in seq.snap_points:
                self.snapshots.cancel(snap)
        seq.snap_points = []
        if self.slots is not None and seq.state_slot >= 0:
            self.slots.free(seq.state_slot)
        seq.state_slot = -1

    def _preempt_last(self) -> SchedSeq:
        victim = self.running.pop()
        n = blocks_for(victim.num_computed, self.block_size)
        hb, hs = self.host_blocks, self.host_slots
        swap = hb is not None and n > 0 and hb.num_free >= n and (hs is None or hs.num_free > 0)
        if swap:
            assert hb is not None
            victim.host_blocks = hb.allocate_many(n)
            victim.host_slot = hs.allocate() if hs is not None else -1
            self._swap_out.append(
                SwapOp(tuple(victim.block_table[:n]), tuple(victim.host_blocks),
                       victim.state_slot, victim.host_slot)
            )  # fmt: skip
            self.num_swap_outs += 1
        self._release(victim, keep_computed=swap)
        victim.num_preemptions += 1
        self.num_preemptions += 1
        self.waiting.appendleft(victim)
        return victim

    def _prefilling(self, seq: SchedSeq) -> bool:
        return seq.num_computed < len(seq.tokens) - 1

    def _chunk(self, seq: SchedSeq, n: int) -> SeqChunk:
        start = seq.num_computed
        snaps = tuple((p, s) for p, s in seq.snap_points if start < p <= start + n)
        return SeqChunk(
            seq.tokens[start : start + n], start, seq.block_table,
            need_logits=start + n == len(seq.tokens), state_slot=seq.state_slot,
            restore_from=seq.restore_from, snapshots=snaps,
        )  # fmt: skip

    def _verify_chunk(self, seq: SchedSeq, drafts: list[int]) -> SeqChunk:
        """A decode chunk; with drafts, [last token, *drafts] with logits at every position."""
        if not drafts:
            return self._chunk(seq, 1)
        start = seq.num_computed
        return SeqChunk(
            [seq.tokens[start], *drafts], start, seq.block_table, need_logits=True,
            state_slot=seq.state_slot, num_logits=1 + len(drafts), verify=True,
        )  # fmt: skip

    def _prefix_hit(self, seq: SchedSeq) -> tuple[list[int], int]:
        """(cached blocks to reuse, number of leading blocks the KV cache matched)."""
        bs = self.block_size
        hashes = extend_chain_hashes(seq.block_hashes, seq.tokens, bs)
        hit: list[int] = []
        for h in hashes[: (len(seq.tokens) - 1) // bs]:  # leave >= 1 token to compute
            b = self.alloc.lookup(h)
            if b is None:
                break
            hit.append(b)
        matched = len(hit)
        if self.snapshots is not None:  # hybrid: only where the DeltaNet state is known
            while hit and self.snapshots.peek(hashes[len(hit) - 1]) is None:
                hit.pop()
        return hit, matched

    def _plan_snapshots(self, seq: SchedSeq, matched: int) -> None:
        """Reserve snapshot slots at the branch point (proven: the KV cache shows another
        sequence shares those tokens) and at the last block boundary (speculative)."""
        assert self.snapshots is not None
        bs = self.block_size
        first = seq.num_computed // bs
        last = (len(seq.tokens) - 1) // bs
        for k in sorted({matched, last}):
            if k <= first or self.snapshots.has(seq.block_hashes[k - 1]):
                continue
            snap = self.snapshots.reserve(seq.block_hashes[k - 1], proven=k == matched)
            if snap is not None:
                seq.snap_points.append((k * bs, snap))

    def schedule(self) -> StepPlan:
        bs = self.block_size
        preempted: list[SchedSeq] = []
        self._swap_out = []
        swap_in: list[SwapOp] = []
        if self.snapshots is not None:
            self.snapshots.new_step()

        # 1. one decode token per decoding sequence (plus its drafts, speculative decoding);
        # grow block tables, preempting LIFO. Drafts are dropped rather than preempting for
        # them, and capped so every decode row still fits the token budget.
        drafts: dict[int, list[int]] = {}
        room = self.max_num_batched_tokens - sum(not self._prefilling(s) for s in self.running)
        room = min(room, self.max_draft_tokens)
        i = 0
        while i < len(self.running):
            seq = self.running[i]
            if self._prefilling(seq):  # blocks were allocated for all of it at admission
                i += 1
                continue
            d: list[int] = []
            if self.drafter is not None and room > 0:
                cap = min(room, self.max_model_len - len(seq.tokens) - 1)
                d = self.drafter(seq)[: max(cap, 0)]
                grow = blocks_for(seq.num_computed + 1 + len(d), bs) - len(seq.block_table)
                if d and self.alloc.num_free < grow:
                    d = []
            room -= len(d)
            drafts[id(seq)] = d
            need = blocks_for(seq.num_computed + 1 + len(d), bs) - len(seq.block_table)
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
        decode = [s for s in self.running if not self._prefilling(s)]
        # Verify the drafts only if this step is expected to pay for itself; otherwise drop them
        # all (blocks already grown for them stay in the tables, unused until needed).
        if (
            self.spec_gate is not None
            and any(drafts.values())
            and not self.spec_gate(decode, [drafts.get(id(s), []) for s in decode])
        ):
            drafts = {}
        chunks = [self._verify_chunk(s, drafts.get(id(s), [])) for s in decode]
        seqs = list(decode)
        num_decode = sum(len(c.token_ids) for c in chunks)
        budget = self.max_num_batched_tokens - num_decode
        n_prefill = 0

        # 2. continue chunked prefills, oldest first.
        for seq in self.running:
            if budget <= 0:
                break
            if self._prefilling(seq):
                n = min(len(seq.tokens) - seq.num_computed, budget)
                chunks.append(self._chunk(seq, n))
                seqs.append(seq)
                budget -= n
                n_prefill += n

        # 3. admit in policy order (whole remaining sequence: prompt, or prompt + generated on recompute),
        # its first chunk as large as the budget allows. With prefix caching it starts after its
        # cached prefix, reusing those blocks.
        while self.waiting and not preempted and budget > 0:
            seq = self._next_waiting()
            swapped = bool(seq.host_blocks)  # resumes from host memory: nothing to look up
            use_cache = self.prefix_caching and not swapped
            hit, matched = self._prefix_hit(seq) if use_cache else ([], 0)
            # reusing an evictable cached block takes it out of the allocatable pool
            reuse = sum(self.alloc.is_evictable(b) for b in hit)
            need = blocks_for(len(seq.tokens), bs) - len(hit)
            if (
                len(self.running) >= self.max_num_seqs
                or self.alloc.num_free - reuse - need < self.watermark
                or (self.slots is not None and self.slots.num_free == 0)
            ):
                break  # never skip the chosen sequence (no starvation of big requests)
            self.waiting.remove(seq)
            for b in hit:  # before allocating, so the allocation cannot evict them
                self.alloc.acquire(b)
            seq.block_table = hit + self.alloc.allocate_many(need)
            if self.slots is not None:
                seq.state_slot = self.slots.allocate()
            if swapped:
                # The engine reads the host copies at the start of this step, before anything
                # can reuse them (a step that admits has no swap-out), so free them now.
                k = len(seq.host_blocks)
                swap_in.append(SwapOp(tuple(seq.block_table[:k]), tuple(seq.host_blocks),
                                      seq.state_slot, seq.host_slot))  # fmt: skip
                self._free_host(seq)
                seq.num_registered = 0  # republished from the new blocks in on_step_done
                self.num_swap_ins += 1
            else:
                seq.num_computed = len(hit) * bs
                seq.num_registered = len(hit)
            if use_cache:
                self.num_query_tokens += len(seq.tokens)
                self.num_hit_tokens += seq.num_computed
                seq.num_cached_tokens = seq.num_computed
            if self.snapshots is not None and not swapped:
                if hit:
                    seq.restore_from = self.snapshots.use(seq.block_hashes[len(hit) - 1])
                self._plan_snapshots(seq, matched)
            self.running.append(seq)
            n = min(len(seq.tokens) - seq.num_computed, budget)
            chunks.append(self._chunk(seq, n))
            seqs.append(seq)
            budget -= n
            n_prefill += n

        return StepPlan(seqs, chunks, preempted, n_prefill, num_decode, self._swap_out, swap_in)

    def on_step_done(self, plan: StepPlan, accepted: list[int] | None = None) -> None:
        """Every chunk's tokens now have K/V in the pool (and its snapshots are written):
        publish newly full blocks and the snapshots in the prefix cache.

        `accepted[i]` (speculative decoding): how many drafts of verify chunk i were accepted;
        its sequence has then computed its last token and those drafts, not the rest. Call it
        before appending the step's new tokens; blocks are published only as far as
        `seq.tokens` goes, the rest at a later step."""
        bs = self.block_size
        for i, (seq, chunk) in enumerate(zip(plan.seqs, plan.chunks, strict=True)):
            n = len(chunk.token_ids)
            if chunk.verify:
                assert accepted is not None, "verify chunks need their accepted counts"
                n = 1 + accepted[i]
            seq.num_computed = chunk.start + n
            self.policy.on_served(seq, n)
            seq.restore_from = -1  # the state was loaded before the chunk ran
            if chunk.snapshots:
                assert self.snapshots is not None
                done = {s for _, s in chunk.snapshots}
                for s in done:
                    self.snapshots.commit(s)
                seq.snap_points = [(p, s) for p, s in seq.snap_points if s not in done]
            if self.prefix_caching:
                full = min(seq.num_computed, len(seq.tokens)) // bs
                hashes = extend_chain_hashes(seq.block_hashes, seq.tokens, bs)
                for i in range(seq.num_registered, full):
                    self.alloc.register(seq.block_table[i], hashes[i])
                seq.num_registered = max(seq.num_registered, full)

    def check(self) -> None:
        """I1 conservation + I4 ownership: every reference to a block is one running sequence's
        block-table entry; only cached (hashed) full blocks are shared, never within one table."""
        self.alloc.check()
        refs: dict[int, int] = {}
        for s in self.running:
            assert len(s.block_table) == len(set(s.block_table)), "block twice in one table"
            for b in s.block_table:
                refs[b] = refs.get(b, 0) + 1
        for b, n in refs.items():
            assert self.alloc.ref_count(b) == n, (
                f"block {b}: ref {self.alloc.ref_count(b)}, {n} owners"
            )
            assert n == 1 or self.alloc.block_hash(b) is not None, f"unhashed block {b} shared"
        assert len(refs) == self.alloc.num_used, (
            f"{self.alloc.num_used} blocks in use, {len(refs)} owned"
        )
        host_held: list[int] = []
        for s in self.waiting:
            assert not s.block_table, "waiting seq holds blocks"
            # swapped out: exactly its computed blocks (and its state) are in host memory
            assert len(s.host_blocks) == blocks_for(s.num_computed, self.block_size), (
                "waiting seq: computed tokens and host blocks disagree"
            )
            assert (s.host_slot >= 0) == (self.host_slots is not None and s.num_computed > 0)
            host_held += s.host_blocks
            assert s.state_slot == -1, "waiting seq holds a state slot"
            assert not s.snap_points, "waiting seq holds snapshot reservations"
            assert s.restore_from == -1, "waiting seq has a snapshot to restore"
        for s in self.running:
            assert not s.host_blocks, "running seq holds host blocks"
            assert s.host_slot == -1, "running seq holds a host slot"
        if self.host_blocks is not None:  # host pool: every used block owned exactly once
            self.host_blocks.check()
            assert len(host_held) == len(set(host_held)) == self.host_blocks.num_used
        if self.host_slots is not None:
            self.host_slots.check()
            held_h = [s.host_slot for s in self.waiting if s.host_slot >= 0]
            assert len(held_h) == len(set(held_h)) == self.host_slots.num_used
        if self.snapshots is not None:
            self.snapshots.check()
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
            for i in range(s.num_registered):  # I3: a published block holds its prefix
                b = s.block_table[i]
                h = self.alloc.block_hash(b)
                assert h is None or h == s.block_hashes[i], f"block {b} cached under wrong hash"
            if self._prefilling(s):  # chunked prefill never allocates after admission
                assert len(s.block_table) >= blocks_for(len(s.tokens), self.block_size)
