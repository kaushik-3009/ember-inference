"""M3 engine: continuous batching over a paged KV cache (ADR-0009).

Every step the scheduler picks the tokens to run (one decode token per running sequence plus
whole prompts of newly admitted ones), the model runs them as one ragged batch, and each
sequence that produced logits samples one token. Sequences join and leave between steps, so a
short request never waits for a long one to finish (no head-of-line blocking).

Memory: the KV pool is a fixed number of blocks allocated once at startup, sized from free VRAM
minus a worst-case activation estimate. Requests that do not fit wait (or a running request is
preempted and later recomputed); nothing is ever allocated per request on the GPU.
"""

from __future__ import annotations

import os
import queue
import time
from typing import Any, TextIO

import torch

from ember.engine.base import EngineBase, Seq, log
from ember.engine.cuda_graphs import DecodeGraphs
from ember.engine.scheduler import SchedSeq, Scheduler, StepPlan, blocks_for
from ember.kv.allocator import BlockAllocator
from ember.kv.paged import SeqChunk, build_step_inputs
from ember.kv.prefix import SnapshotCache
from ember.kv.state import SlotAllocator
from ember.kv.swap import HostSwapPool
from ember.model.protocols import PagedModel
from ember.sampling import SamplerState, SamplingParams, sample
from ember.tokenizer import Tokenizer

TRACE_COLUMNS = (
    "t", "decode_rows", "prefill_tokens",
    "gap_ms",  # engine-thread time between steps (inbox, cancellations, scheduling, GIL waits)
    "launch_ms",  # host time to build inputs and launch every kernel of the step
    "wait_ms",  # waiting for the GPU to finish (the .tolist() sync)
    "accept_ms",  # host time to detokenize, check stops and hand outputs to the server
)  # fmt: skip


class ContinuousBatchEngine(EngineBase):
    def __init__(
        self,
        model: PagedModel,
        tokenizer: Tokenizer,
        max_model_len: int = 1024,
        max_num_seqs: int = 32,
        max_num_batched_tokens: int | None = None,
        block_size: int = 16,
        kv_dtype: torch.dtype | None = None,
        num_blocks: int | None = None,
        memory_budget_bytes: int | None = None,
        max_group_row_tokens: int = 8192,
        num_state_slots: int | None = None,
        attention: str = "auto",
        cuda_graphs: bool | None = None,
        prefix_caching: bool = False,
        num_prefix_snapshots: int | None = None,
        policy: str = "fcfs",
        preemption_mode: str = "recompute",
        swap_space_bytes: int = 1 << 30,
    ) -> None:
        super().__init__(model, tokenizer, max_model_len)
        self.model: PagedModel = model
        # Decode attention (M4): the Triton paged kernel on CUDA, else the M3 gather reference.
        if attention not in ("auto", "kernel", "reference"):
            raise ValueError(f"attention must be auto, kernel or reference, not {attention!r}")
        if attention == "kernel" and model.device.type != "cuda":
            raise ValueError("the paged decode-attention kernel needs CUDA")
        self.decode_kernel = attention == "kernel" or (
            attention == "auto" and model.device.type == "cuda"
        )
        # CUDA graphs for pure-decode steps (M4): default on wherever the decode kernel runs.
        if cuda_graphs and not self.decode_kernel:
            raise ValueError("CUDA graphs need the paged decode-attention kernel (CUDA)")
        self.use_graphs = self.decode_kernel if cuda_graphs is None else cuda_graphs
        self.graph_pool_bytes = 0
        self.block_size = block_size
        self.max_num_seqs = max_num_seqs
        self.max_num_batched_tokens = max_num_batched_tokens or max_model_len
        self.max_group_row_tokens = max(max_group_row_tokens, max_model_len)
        self.kv_dtype = kv_dtype or model.dtype
        self.block_bytes = model.paged_kv_block_bytes(block_size, self.kv_dtype)
        self.slot_bytes = model.state_slot_bytes  # 0 for dense models
        self.activation_reserved = 0
        # Prefix caching on a hybrid model needs DeltaNet state snapshot slots (ADR-0012).
        n_snap = 0
        if prefix_caching and self.slot_bytes:
            # 2: one shared branch point + one speculative end-of-prompt snapshot (E-23: 8 slots
            # cost 71% of the KV pool on this GPU; with the proven/speculative policy 1-2 hit
            # as often as 8).
            n_snap = 2 if num_prefix_snapshots is None else num_prefix_snapshots
        self.num_prefix_snapshots = n_snap
        min_blocks = blocks_for(max_model_len, block_size) + 1
        if num_blocks is None:
            # Hybrid models: the state slots come out of the budget first (ADR-0010), as many
            # as max_num_seqs if one max-length sequence of KV still fits; KV gets the rest.
            budget = memory_budget_bytes or self._default_budget()
            self.activation_reserved = self.profile_activation_bytes()
            avail = budget - self.activation_reserved
            if self.use_graphs:  # one scratch KV block + one scratch state slot for padding
                avail -= self.block_bytes + self.slot_bytes
            avail -= n_snap * self.slot_bytes
            if self.slot_bytes:
                if num_state_slots is None:
                    fit = (avail - min_blocks * self.block_bytes) // self.slot_bytes
                    num_state_slots = int(max(0, min(max_num_seqs, fit)))
                avail -= num_state_slots * self.slot_bytes
            num_blocks = avail // self.block_bytes
        elif self.slot_bytes and num_state_slots is None:
            num_state_slots = max_num_seqs
        if num_blocks < min_blocks:
            raise ValueError(
                f"only {num_blocks} KV blocks fit; one {max_model_len}-token sequence needs "
                f"{min_blocks}. Lower max_model_len/max_num_batched_tokens or use fp16 KV."
            )
        self.num_blocks = int(num_blocks)
        # With CUDA graphs, block `num_blocks` and state slot `num_state_slots` are scratch
        # space for padding rows, outside the allocators' ranges.
        extra = 1 if self.use_graphs else 0
        self.kv = model.new_paged_kv_cache(self.num_blocks + extra, block_size, self.kv_dtype)
        self.allocator = BlockAllocator(self.num_blocks)
        self.slots: SlotAllocator | None = None
        self.num_state_slots = 0
        if self.slot_bytes:
            assert num_state_slots is not None
            if num_state_slots < 1:
                raise ValueError("no DeltaNet state slot fits in the memory budget")
            self.num_state_slots = num_state_slots
            self.slots = SlotAllocator(num_state_slots)
        # State pool layout: [sequence slots | graph scratch slot | prefix-cache snapshots].
        self.states = (
            model.new_state_pool(self.num_state_slots + extra + n_snap) if self.slot_bytes else None
        )
        first_snap = self.num_state_slots + extra
        snapshots = SnapshotCache(list(range(first_snap, first_snap + n_snap))) if n_snap else None
        # Swap preemption (M5d): a host pool sized from swap_space_bytes. Hybrid: as many host
        # state slots as there are GPU ones, if each also fits a max-length sequence's KV;
        # the KV blocks get the rest.
        if preemption_mode not in ("recompute", "swap"):
            raise ValueError(f"preemption_mode must be recompute or swap, not {preemption_mode!r}")
        self.swap: HostSwapPool | None = None
        host_blocks = host_slots = None
        if preemption_mode == "swap":
            n_hs = 0
            if self.slot_bytes:
                per_seq = self.slot_bytes + blocks_for(max_model_len, block_size) * self.block_bytes
                n_hs = int(min(self.num_state_slots, swap_space_bytes // per_seq))
            n_hb = int((swap_space_bytes - n_hs * self.slot_bytes) // self.block_bytes)
            if n_hb < 1 or (self.slot_bytes and n_hs < 1):
                raise ValueError("swap_space_bytes holds no swapped sequence")
            self.swap = HostSwapPool(self.kv, self.states, n_hb, n_hs)
            host_blocks = BlockAllocator(n_hb)
            host_slots = SlotAllocator(n_hs) if self.slot_bytes else None
        self.preemption_mode = preemption_mode
        self.scheduler = Scheduler(
            self.allocator, block_size, max_num_seqs, self.max_num_batched_tokens, max_model_len,
            slots=self.slots, prefix_caching=prefix_caching, snapshots=snapshots, policy=policy,
            host_blocks=host_blocks, host_slots=host_slots,
        )  # fmt: skip
        self.prefix_caching = self.scheduler.prefix_caching
        self.graphs: DecodeGraphs | None = None
        if self.use_graphs:
            self.graphs = DecodeGraphs(
                model, self.kv, self.states, block_size, max_model_len,
                self.scheduler.max_num_seqs, self.num_blocks, self.num_state_slots,
            )  # fmt: skip
        self.debug_checks = False  # tests turn this on: scheduler invariants after every step
        # Optional per-step trace for profiling (EMBER_STEP_TRACE=path.tsv): host-side phase
        # times without extra syncs, so tracing does not change the timing it measures.
        self._trace: TextIO | None = None
        self._last_step_end: float | None = None
        if path := os.environ.get("EMBER_STEP_TRACE"):
            # Line-buffered: the server may be killed, and a write per ~50 ms step is negligible.
            self._trace = open(path, "w", buffering=1)  # noqa: SIM115
            self._trace.write("\t".join(TRACE_COLUMNS) + "\n")
        log.info(
            "paged KV: %d blocks x %d tokens (%s) = %.0f MiB, %d tokens; activations reserved"
            " %.0f MiB",
            self.num_blocks, block_size, self.kv_dtype, self.kv.num_bytes() / 2**20,
            self.num_blocks * block_size, self.activation_reserved / 2**20,
        )  # fmt: skip
        log.info(
            "decode attention: %s; CUDA graphs: %s (pool reserved %.0f MiB)",
            "paged kernel" if self.decode_kernel else "reference",
            "on" if self.use_graphs else "off", self.graph_pool_bytes / 2**20,
        )  # fmt: skip
        if self.states is not None:
            log.info(
                "state slots: %d x %.1f MiB = %.0f MiB (running-seq cap %d)",
                self.num_state_slots, self.slot_bytes / 2**20, self.states.num_bytes() / 2**20,
                self.scheduler.max_num_seqs,
            )  # fmt: skip
        log.info(
            "prefix caching: %s%s; scheduling policy: %s", "on" if self.prefix_caching else "off",
            f" ({n_snap} DeltaNet state snapshots)" if n_snap else "", self.scheduler.policy.name,
        )  # fmt: skip
        if self.swap is not None:
            log.info(
                "preemption: swap to host memory (%d KV blocks, %d state slots, %.0f MiB)",
                self.swap.num_blocks, self.swap.num_slots, self.swap.num_bytes() / 2**20,
            )  # fmt: skip
        else:
            log.info("preemption: recompute")

    # ---- memory -------------------------------------------------------------------------------

    def _default_budget(self) -> int:
        if self.model.device.type == "cuda":
            # mem_get_info counts PyTorch's own cached-but-unused blocks as taken (leftovers
            # from loading or earlier work: 1.3 GB in the golden suite), so return them to
            # the driver first or the budget comes out too small (EVIDENCE E-18).
            torch.cuda.empty_cache()
            free, _ = torch.cuda.mem_get_info(self.model.device)
            return max(int(free) - 384 * 2**20, 0)
        return 1 << 30

    def profile_activation_bytes(self) -> int:
        """Measure (CUDA) the peak transient memory of the worst-case steps, like vLLM's profile
        run: one longest prefill (also the most tokens per step) and a full decode batch at
        max context, plus non-greedy sampling for every running sequence. +10% margin.
        On CPU, falls back to the analytic estimate."""
        dev = self.model.device
        if dev.type != "cuda":
            return self.activation_bytes()
        bs = self.block_size
        nb = blocks_for(self.max_model_len, bs)
        scratch = self.model.new_paged_kv_cache(nb, bs, self.kv_dtype)
        table = list(range(nb))  # every row may share it: profiling reads/writes garbage
        plen = min(self.max_model_len, self.max_num_batched_tokens)
        hybrid = self.slot_bytes > 0  # each decode row needs its own (scratch) state slot
        scratch_states = self.model.new_state_pool(self.max_num_seqs) if hybrid else None
        slot = (lambda r: r) if hybrid else (lambda r: -1)
        steps = [
            [SeqChunk([0] * plen, 0, table, state_slot=slot(0))],
            # chunked prefill (M5): the last chunk of a max-length prompt attends to everything
            # before it, a larger score matrix than any whole prompt of `plen` tokens.
            *(
                [[SeqChunk([0] * plen, self.max_model_len - plen, table, state_slot=slot(0))]]
                if plen < self.max_model_len
                else []
            ),
            [
                SeqChunk([0], self.max_model_len - 1, table, state_slot=slot(r))
                for r in range(self.max_num_seqs)
            ],
        ]
        torch.cuda.synchronize(dev)
        base = torch.cuda.memory_allocated(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        for chunks in steps:
            inp = build_step_inputs(chunks, bs, dev, self.max_group_row_tokens, self.decode_kernel)
            logits = self.model.forward_paged(inp, scratch, scratch_states)
            sp = SamplingParams(temperature=1.0, top_p=0.9, top_k=50)
            states = [SamplerState.create(sp, dev) for _ in range(logits.shape[0])]
            sample(logits, states, [[0]] * logits.shape[0])
            del inp, logits
        torch.cuda.synchronize(dev)
        peak = torch.cuda.max_memory_allocated(dev) - base
        if self.use_graphs:
            # The graphs' private pool stays reserved next to the eager steps' activations:
            # capture them once against the scratch pool to measure it.
            torch.cuda.empty_cache()
            reserved = torch.cuda.memory_reserved(dev)
            graphs = DecodeGraphs(
                self.model, scratch, scratch_states, bs, self.max_model_len, self.max_num_seqs,
                scratch_block=0, scratch_slot=0,
            )  # fmt: skip
            torch.cuda.empty_cache()
            self.graph_pool_bytes = torch.cuda.memory_reserved(dev) - reserved
            del graphs
        del scratch, scratch_states
        torch.cuda.empty_cache()
        log.info(
            "profiled activation peak: %.0f MiB; CUDA graph pool %.0f MiB",
            peak / 2**20, self.graph_pool_bytes / 2**20,
        )  # fmt: skip
        return int(peak * 1.1) + self.graph_pool_bytes

    def activation_bytes(self) -> int:
        """Analytic worst-case transient memory of one step (fp32 compute), excluding the KV
        pool. Used only where profiling is impossible (CPU); deliberately pessimistic."""
        c: Any = self.model.config
        it = self.model.dtype.itemsize
        n = self.max_num_batched_tokens
        dense = n * (3 * c.intermediate_size + 8 * c.hidden_size) * it
        t = self.max_model_len  # one full-length prefill group: scores + probs + mask copy
        prefill_attn = 3 * c.num_heads * t * t * 4
        # gathered K/V (+ upcast + layout copies) for the largest group
        per_row_token = 6 * c.num_kv_heads * c.head_dim * it
        gather = self.max_group_row_tokens * per_row_token
        logits = self.max_num_seqs * c.vocab_size * 4 * 4  # logits + sampling sort/softmax
        # hybrid: one layer's gathered decode states + recurrence temporaries
        state = 0
        if self.slot_bytes:
            state = self.max_num_seqs * self.slot_bytes // len(c.linear_layers) * 6
        return int(dense + prefill_attn + gather + logits + state)

    def fits_alone(self, prompt_len: int, max_tokens: int) -> bool:
        return prompt_len + max_tokens <= self.max_model_len

    # ---- engine thread ------------------------------------------------------------------------

    def _drain_inbox(self, block: bool) -> None:
        try:
            item = self._inbox.get(timeout=0.05) if block else self._inbox.get_nowait()
            while True:
                req, sink = item
                seq = self._new_seq(req, sink)
                self.scheduler.add(
                    SchedSeq(req.request_id, seq.tokens, payload=seq, tenant=req.tenant)
                )
                self.metrics.prompt_tokens_total += len(req.prompt_ids)
                item = self._inbox.get_nowait()
        except queue.Empty:
            pass

    def _reap_cancelled(self) -> None:
        sch = self.scheduler
        for ss in [s for s in sch.waiting if s.payload.req.cancelled.is_set()]:
            sch.remove_waiting(ss)
            seq: Seq = ss.payload
            if seq.n_generated:
                self._emit(seq, "", [], "cancelled")
            else:
                self._finish_early(seq.req, seq.sink, "cancelled")
        for ss in [s for s in sch.running if s.payload.req.cancelled.is_set()]:
            sch.finish(ss)
            self._emit(ss.payload, "", [], "cancelled")

    def _update_gauges(self) -> None:
        sch = self.scheduler
        self.metrics.num_waiting = len(sch.waiting)
        self.metrics.num_running = len(sch.running)
        self.metrics.kv_cache_usage = self.allocator.num_used / self.num_blocks
        if self.slots is not None:
            self.metrics.state_slot_usage = self.slots.num_used / self.slots.num_slots
        self.metrics.num_preemptions = sch.num_preemptions
        self.metrics.swap_outs_total = sch.num_swap_outs
        self.metrics.swap_ins_total = sch.num_swap_ins
        if self.swap is not None:
            self.metrics.swap_bytes_total = self.swap.bytes_out + self.swap.bytes_in
        if sch.prefix_caching:
            m = self.metrics
            m.prefix_cache_query_tokens_total = sch.num_query_tokens
            m.prefix_cache_hit_tokens_total = sch.num_hit_tokens
            m.prefix_cache_hit_rate = sch.num_hit_tokens / max(sch.num_query_tokens, 1)
            m.prefix_cache_blocks = self.allocator.num_cached
            m.prefix_snapshots = len(sch.snapshots) if sch.snapshots is not None else 0

    def _run(self) -> None:
        while not self._stop.is_set():
            self._drain_inbox(block=not self.scheduler.has_work)
            self._reap_cancelled()
            if not self.scheduler.has_work:
                self._update_gauges()
                continue
            plan = self.scheduler.schedule()
            self._update_gauges()
            if not plan.chunks and not plan.swap_out:
                continue
            try:
                self.step(plan)
            except Exception as exc:  # F7: fail loudly, never hang
                log.exception("engine step failed")
                self.metrics.healthy = False
                self._fail_all(repr(exc))

    def _fail_all(self, err: str) -> None:
        sch = self.scheduler
        for ss in list(sch.running):
            sch.finish(ss)
            self._emit(ss.payload, "", [], "error", err)
        while sch.waiting:
            seq: Seq = sch.waiting.popleft().payload
            self._finish_early(seq.req, seq.sink, "error", err)

    def step(self, plan: StepPlan) -> None:
        t0 = time.monotonic()
        if plan.swap_out or plan.swap_in:
            # Before the forward pass: it may write into blocks/slots just swapped out, and
            # reads the swapped-in ones. The GPU is idle here (the last step ended in a sync).
            assert self.swap is not None
            self.swap.swap_out(plan.swap_out)
            self.swap.swap_in(plan.swap_in)
        if not plan.chunks:  # every running sequence was preempted
            return
        if self.graphs is not None and self.graphs.eligible(plan.chunks):
            logits = self.graphs.run(plan.chunks)
            self.metrics.graph_steps_total += 1
        else:
            inp = build_step_inputs(
                plan.chunks, self.block_size, self.model.device, self.max_group_row_tokens,
                self.decode_kernel,
            )  # fmt: skip
            logits = self.model.forward_paged(inp, self.kv, self.states)
        self.scheduler.on_step_done(plan)
        if not all(ch.need_logits for ch in plan.chunks):
            self.metrics.chunked_prefill_steps_total += 1
        sampled = [ss for ss, ch in zip(plan.seqs, plan.chunks, strict=True) if ch.need_logits]
        seqs: list[Seq] = [ss.payload for ss in sampled]
        next_tensor = sample(logits, [s.sampler for s in seqs], [s.tokens for s in seqs])
        t1 = time.monotonic()  # every kernel of the step is launched (none waited for yet)
        next_ids = next_tensor.tolist()  # the step's only host<->device sync
        t2 = time.monotonic()
        for ss, s, tok in zip(sampled, seqs, next_ids, strict=True):
            self._accept(s, tok)
            if s.done:
                self.scheduler.finish(ss)
        t3 = time.monotonic()
        self.metrics.step_time.observe(t3 - t0)
        if self._trace is not None:
            gap = (t0 - self._last_step_end) * 1e3 if self._last_step_end is not None else 0.0
            self._trace.write(
                "\t".join(
                    [f"{t0:.4f}", str(plan.num_decode_tokens), str(plan.num_prefill_tokens)]
                    + [f"{x:.2f}" for x in (gap, (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3)]
                )
                + "\n"
            )
        self._last_step_end = t3
        if self.debug_checks:
            self.scheduler.check()

    def shutdown(self) -> None:
        super().shutdown()
        if self._trace is not None:
            self._trace.close()
            self._trace = None
