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
from ember.spec.ngram import propose
from ember.spec.verify import greedy_accept, leading_accepts, sample_verify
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
        speculative: str | None = None,
        num_speculative_tokens: int = 4,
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
        # Speculative decoding (M6, ADR-0014): prompt-lookup drafts, verified in one step. Set
        # before memory sizing: verify steps have more logits rows than plain decode.
        if speculative not in (None, "ngram"):
            raise ValueError(f"speculative must be None or 'ngram', not {speculative!r}")
        self.speculative = speculative
        self.num_speculative_tokens = num_speculative_tokens
        self._graph_ms: dict[int, float] = {}  # batch-size bucket -> running step time (ms)
        self._verify_ms: dict[int, float] = {}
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
            drafter=self._draft if speculative else None,
            spec_gate=self._spec_gate if speculative else None,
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

    def _draft(self, ss: SchedSeq) -> list[int]:
        """Draft tokens for a decoding sequence, none past max_tokens (the step also emits one
        token of its own). Greedy requests keep the drafts matching the target's argmax; sampled
        ones go through rejection sampling (ADR-0014 section 4). Not for repetition penalty (the
        target distribution would depend on the drafts themselves) or a seed (whether drafts
        are proposed depends on the batch, so the random stream would too)."""
        s: Seq = ss.payload
        p = s.req.params
        if p.repetition_penalty != 1.0 or (p.seed is not None and not p.greedy):
            return []
        left = p.max_tokens - s.n_generated - 1
        if left <= 0:
            return []
        if s.spec_skip > 0:  # backing off after drafts that were all rejected
            s.spec_skip -= 1
            return []
        return propose(s.tokens, min(self.num_speculative_tokens, left))

    def _observe_step_cost(self, rows: int, replayed: bool, verified: bool, ms: float) -> None:
        """Running step times of pure-decode steps by batch-size bucket: replayed from a CUDA
        graph, or verifying drafts (eager). The gate compares them."""
        if replayed == verified:  # neither kind (an eager plain step), or impossible
            return
        table = self._verify_ms if verified else self._graph_ms
        b = rows.bit_length()
        table[b] = ms if b not in table else 0.8 * table[b] + 0.2 * ms

    def _spec_gate(self, seqs: list[SchedSeq], drafts: list[list[int]]) -> bool:
        """Verify this step's drafts only if the expected tokens per millisecond beat a plain
        graph-replayed decode step: (B + expected accepted) / verify_ms > B / graph_ms, where a
        sequence with acceptance estimate alpha and k drafts is expected to add
        alpha + alpha^2 + ... + alpha^k tokens. A verify step runs eagerly (no CUDA graph), which
        on this GPU costs several plain steps (E-27). Without graphs, or before both step kinds
        have been timed at this batch size, it always verifies."""
        if self.graphs is None:
            return True
        b = len(seqs)
        g, v = self._graph_ms.get(b.bit_length()), self._verify_ms.get(b.bit_length())
        if v is None:  # explore: time one verify step at this batch size
            return True
        if g is None:  # then time a plain (graph) step before deciding
            return False
        gain = sum(
            sum(ss.payload.spec_alpha**j for j in range(1, len(d) + 1))
            for ss, d in zip(seqs, drafts, strict=True)
        )
        return (b + gain) / v > b / g

    @staticmethod
    def _spec_feedback(s: Seq, accepted: int, drafted: int) -> None:
        """Back off drafting for a sequence whose drafts keep being rejected: after m verify
        steps in a row with nothing accepted, skip the next min(2^m, 32) - 1 chances. A verify
        step costs more than a decode step (no CUDA graph, logits per draft), and text that does
        not repeat makes prompt lookup guess wrong almost every time (E-27)."""
        s.spec_alpha = 0.7 * s.spec_alpha + 0.3 * accepted / max(drafted, 1)
        if accepted:
            s.spec_misses = 0
        else:
            s.spec_misses += 1
            s.spec_skip = min(1 << s.spec_misses, 32) - 1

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
        n_draft = 0
        if self.speculative:
            # A full batch of verify chunks sharing max_num_seqs drafts (the scheduler's cap),
            # verified by rejection sampling: logits and probabilities for 2 x max_num_seqs rows.
            per = max(1, min(self.num_speculative_tokens, self.max_model_len - 2))
            n_draft = self.max_num_seqs
            rows = []
            left = n_draft
            for r in range(self.max_num_seqs):
                d = min(per, left)
                left -= d
                start = self.max_model_len - 1 - d
                rows.append(SeqChunk([0] * (1 + d), start, table, need_logits=True,
                                     state_slot=slot(r), num_logits=1 + d, verify=True))  # fmt: skip
            steps.append(rows)
        torch.cuda.synchronize(dev)
        base = torch.cuda.memory_allocated(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        for chunks in steps:
            inp = build_step_inputs(chunks, bs, dev, self.max_group_row_tokens, self.decode_kernel)
            logits = self.model.forward_paged(inp, scratch, scratch_states)
            sp = SamplingParams(temperature=1.0, top_p=0.9, top_k=50)
            # as a real step: sample() on one row per sequence (the last), rejection sampling
            # on every row of the verify chunks (chunked, like `step`)
            n = len(chunks)
            last = logits[-n:] if logits.shape[0] > n else logits
            states = [SamplerState.create(sp, dev) for _ in range(n)]
            sample(last, states, [[0]] * n)
            if logits.shape[0] > n:
                r = logits.shape[0]
                sample_verify(logits, list(range(r)), [sp] * r, [0] * r)
            if hybrid:
                self.model._verify_cache = []  # type: ignore[attr-defined]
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
        replayed = False
        if self.graphs is not None and self.graphs.eligible(plan.chunks):
            logits = self.graphs.run(plan.chunks)
            self.metrics.graph_steps_total += 1
            replayed = True
        else:
            inp = build_step_inputs(
                plan.chunks, self.block_size, self.model.device, self.max_group_row_tokens,
                self.decode_kernel,
            )  # fmt: skip
            logits = self.model.forward_paged(inp, self.kv, self.states)
        if not all(ch.need_logits for ch in plan.chunks):
            self.metrics.chunked_prefill_steps_total += 1
        # Logit rows: one per sampled chunk, or one per position of a verify chunk (M6).
        first_row: list[int] = []
        r = 0
        for ch in plan.chunks:
            first_row.append(r)
            r += ch.num_logits if ch.need_logits else 0
        picked = [i for i, ch in enumerate(plan.chunks) if ch.need_logits]
        seqs: list[Seq] = [plan.seqs[i].payload for i in picked]
        spec = any(ch.verify for ch in plan.chunks)
        last = logits
        if spec:
            idx = [first_row[i] + plan.chunks[i].num_logits - 1 for i in picked]
            last = logits[torch.tensor(idx, device=logits.device)]
        next_tensor = sample(last, [s.sampler for s in seqs], [s.tokens for s in seqs])
        # Verify chunks (M6, ADR-0014): greedy ones compare drafts with the target's argmax at
        # every position; sampled ones run rejection sampling on their rows. Both results ride
        # along in the step's one sync.
        greedy_v: list[int] = []
        sampled_v: list[int] = []
        for i in picked:
            if plan.chunks[i].verify:
                p = plan.seqs[i].payload.req.params
                (greedy_v if p.greedy else sampled_v).append(i)
        parts = [next_tensor]
        if greedy_v:
            parts.append(logits.argmax(dim=-1))
        s_row: dict[int, int] = {}  # sampled verify chunk -> its first row in the rejection block
        if sampled_v:
            rows: list[int] = []
            drafts_t: list[int] = []
            params = []
            for i in sampled_v:
                ch = plan.chunks[i]
                s_row[i] = len(rows)
                rows.extend(range(first_row[i], first_row[i] + ch.num_logits))
                drafts_t.extend([*ch.token_ids[1:], -1])
                params += [plan.seqs[i].payload.req.params] * ch.num_logits
            parts.append(sample_verify(logits, rows, params, drafts_t))
        if len(parts) > 1:
            next_tensor = torch.cat(parts)
        t1 = time.monotonic()  # every kernel of the step is launched (none waited for yet)
        out = next_tensor.tolist()  # the step's only host<->device sync
        t2 = time.monotonic()
        next_ids = out[: len(picked)]
        off = len(picked)
        target = out[off : off + (logits.shape[0] if greedy_v else 0)]
        off += len(target)
        n_rej = (len(out) - off) // 2
        flags, toks = out[off : off + n_rej], out[off + n_rej :]
        emitted: dict[int, list[int]] = {}
        accepted = [0] * len(plan.chunks)
        commits: dict[int, int] = {}
        for j, i in enumerate(picked):
            ch = plan.chunks[i]
            if not ch.verify:
                emitted[i] = [next_ids[j]]
                continue
            drafts = list(ch.token_ids[1:])
            if i in s_row:
                o = s_row[i]
                a = leading_accepts(flags[o : o + len(drafts)])
                emitted[i] = [*drafts[:a], toks[o + a]]
            else:
                want = target[first_row[i] : first_row[i] + ch.num_logits]
                a = greedy_accept(drafts, want)
                emitted[i] = [*drafts[:a], want[a]]
            accepted[i] = a
            self._spec_feedback(plan.seqs[i].payload, a, len(drafts))
            commits[ch.state_slot] = 1 + a
            self.metrics.spec_draft_tokens_total += len(drafts)
            self.metrics.spec_accepted_tokens_total += a
            self.metrics.spec_verify_chunks_total += 1
        if commits and self.states is not None:
            self.model.commit_verified(self.states, commits)  # type: ignore[attr-defined]
        self.scheduler.on_step_done(plan, accepted)
        for i in picked:
            ss = plan.seqs[i]
            s = ss.payload
            for tok in emitted[i]:
                self._accept(s, tok)
                if s.done:
                    self.scheduler.finish(ss)
                    break
        t3 = time.monotonic()
        self.metrics.step_time.observe(t3 - t0)
        if self.speculative and plan.num_prefill_tokens == 0:
            self._observe_step_cost(len(plan.chunks), replayed, spec, (t3 - t0) * 1e3)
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
