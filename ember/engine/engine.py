"""M2 engine: naive static batching driven by a dedicated thread (ADR-0008).

Loop: wait for requests -> form a batch (up to max_batch_size, within a KV + activation memory
budget) -> prefill the whole batch -> decode until *every* member finishes -> repeat. Requests
arriving mid-batch wait for the next batch. This is the baseline continuous batching (M3) is
measured against; its head-of-line blocking is deliberate.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import torch

from ember.engine.metrics import EngineMetrics
from ember.engine.stop import StopStringMatcher
from ember.engine.types import OutputSink, Request, RequestOutput
from ember.model.qwen3 import Qwen3Model
from ember.sampling import SamplerState, sample
from ember.tokenizer import IncrementalDetokenizer, Tokenizer

log = logging.getLogger("ember.engine")


@dataclass
class _Seq:
    req: Request
    sink: OutputSink
    sampler: SamplerState
    detok: IncrementalDetokenizer
    stopper: StopStringMatcher
    stop_ids: frozenset[int]
    tokens: list[int] = field(default_factory=list)  # prompt + generated
    n_generated: int = 0
    done: bool = False
    first_token_time: float | None = None
    last_token_time: float | None = None


class LLMEngine:
    def __init__(
        self,
        model: Qwen3Model,
        tokenizer: Tokenizer,
        max_batch_size: int = 8,
        max_model_len: int = 1024,
        batch_window_s: float = 0.005,
        memory_budget_bytes: int | None = None,
    ) -> None:
        self.model = model
        self.tok = tokenizer
        self.max_batch_size = max_batch_size
        self.max_model_len = max_model_len
        self.batch_window_s = batch_window_s
        self.metrics = EngineMetrics()
        c = model.config
        self._kv_bytes_per_token = (
            c.num_layers * 2 * c.num_kv_heads * c.head_dim * model.dtype.itemsize
        )
        self.memory_budget = memory_budget_bytes or self._default_budget()
        self._inbox: queue.Queue[tuple[Request, OutputSink]] = queue.Queue()
        self._waiting: deque[tuple[Request, OutputSink]] = deque()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # ---- memory budget ------------------------------------------------------------------------

    def _default_budget(self) -> int:
        if self.model.device.type == "cuda":
            free, _ = torch.cuda.mem_get_info(self.model.device)
            return max(int(free) - 384 * 2**20, 0)  # keep headroom for the allocator/fragmentation
        return 1 << 30

    def batch_bytes(self, n_rows: int, max_prompt: int, max_len: int) -> int:
        """KV slab for the batch plus the largest prefill activations (estimate, fp32)."""
        c = self.model.config
        it = self.model.dtype.itemsize
        kv = n_rows * max_len * self._kv_bytes_per_token
        tokens = n_rows * max_prompt
        scores = 2 * n_rows * c.num_heads * max_prompt * max_prompt * 4  # scores + probs
        mlp = tokens * (3 * c.intermediate_size + 6 * c.hidden_size) * it
        return kv + scores + mlp + n_rows * c.vocab_size * 4

    def fits_alone(self, prompt_len: int, max_tokens: int) -> bool:
        return self.batch_bytes(1, prompt_len, prompt_len + max_tokens) <= self.memory_budget

    # ---- public, thread-safe API --------------------------------------------------------------

    def add_request(self, req: Request, sink: OutputSink) -> None:
        self._inbox.put((req, sink))

    def abort(self, req: Request) -> None:
        req.cancelled.set()

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="ember-engine", daemon=True)
        self._thread.start()

    def shutdown(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=10)

    # ---- engine thread ------------------------------------------------------------------------

    def _drain_inbox(self, block: bool) -> None:
        try:
            item = self._inbox.get(timeout=0.05) if block else self._inbox.get_nowait()
            self._waiting.append(item)
            while True:
                self._waiting.append(self._inbox.get_nowait())
        except queue.Empty:
            pass
        self.metrics.num_waiting = len(self._waiting)

    def _form_batch(self) -> list[tuple[Request, OutputSink]]:
        batch: list[tuple[Request, OutputSink]] = []
        max_prompt = max_len = 0
        while self._waiting and len(batch) < self.max_batch_size:
            req, sink = self._waiting[0]
            if req.cancelled.is_set():
                self._waiting.popleft()
                self._finish_early(req, sink, "cancelled")
                continue
            p, need = len(req.prompt_ids), len(req.prompt_ids) + req.params.max_tokens
            mp, ml = max(max_prompt, p), max(max_len, need)
            if batch and self.batch_bytes(len(batch) + 1, mp, ml) > self.memory_budget:
                break  # FCFS: do not skip ahead of the head-of-line request
            batch.append(self._waiting.popleft())
            max_prompt, max_len = mp, ml
        self.metrics.num_waiting = len(self._waiting)
        return batch

    def _finish_early(
        self, req: Request, sink: OutputSink, reason: str, err: str | None = None
    ) -> None:
        sink(RequestOutput(req.request_id, "", [], True, reason, len(req.prompt_ids), 0, err))
        self.metrics.finished(reason)

    def _run(self) -> None:
        while not self._stop.is_set():
            self._drain_inbox(block=not self._waiting)
            if not self._waiting:
                continue
            time.sleep(self.batch_window_s)  # let a burst of arrivals join the same batch
            self._drain_inbox(block=False)
            batch = self._form_batch()
            if not batch:
                continue
            try:
                self._run_batch(batch)
            except Exception as exc:  # F7: fail loudly, never hang
                log.exception("engine batch failed")
                self.metrics.healthy = False
                for req, sink in batch:
                    self._finish_early(req, sink, "error", repr(exc))

    def _emit(self, s: _Seq, text: str, ids: list[int], reason: str | None) -> None:
        now = time.monotonic()
        if ids:
            if s.first_token_time is None:
                s.first_token_time = now
                self.metrics.ttft.observe(now - s.req.arrival_time)
            elif s.last_token_time is not None:
                self.metrics.itl.observe(now - s.last_token_time)
            s.last_token_time = now
        if reason is not None:
            s.done = True
            self.metrics.e2e.observe(now - s.req.arrival_time)
            self.metrics.finished(reason)
        s.sink(
            RequestOutput(s.req.request_id, text, ids, reason is not None, reason,
                          len(s.req.prompt_ids), s.n_generated)
        )  # fmt: skip

    def _accept(self, s: _Seq, tok: int) -> None:
        """Append one sampled token to a live sequence and emit its text (or finish)."""
        if s.req.cancelled.is_set():
            self._emit(s, "", [], "cancelled")
            return
        s.tokens.append(tok)
        s.n_generated += 1
        self.metrics.generation_tokens_total += 1
        is_eos = tok in s.stop_ids
        text, hit_stop = s.stopper.push("" if is_eos else s.detok.push(tok))
        if hit_stop or is_eos:
            self._emit(s, text, [tok], "stop")
        elif s.n_generated >= s.req.params.max_tokens:
            self._emit(s, text + s.stopper.flush(), [tok], "length")
        else:
            self._emit(s, text, [tok], None)

    def _run_batch(self, batch: list[tuple[Request, OutputSink]]) -> None:
        m, dev = self.model, self.model.device
        eos = frozenset(m.config.eos_token_ids)
        seqs = []
        for req, sink in batch:
            p = req.params
            seqs.append(
                _Seq(req=req, sink=sink, sampler=SamplerState.create(p, dev),
                     detok=IncrementalDetokenizer(self.tok, req.prompt_ids),
                     stopper=StopStringMatcher(p.stop),
                     stop_ids=frozenset(p.stop_token_ids) | (frozenset() if p.ignore_eos else eos),
                     tokens=list(req.prompt_ids))
            )  # fmt: skip
        b = len(seqs)
        lens = [len(s.req.prompt_ids) for s in seqs]
        max_len = max(len(s.req.prompt_ids) + s.req.params.max_tokens for s in seqs)
        self.metrics.num_running = b
        self.metrics.kv_cache_usage = self.batch_bytes(b, max(lens), max_len) / max(
            self.memory_budget, 1
        )
        self.metrics.prompt_tokens_total += sum(lens)

        kv = m.new_batched_kv_cache(b, max_len)
        ids = torch.zeros(b, max(lens), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, : lens[i]] = torch.tensor(s.req.prompt_ids)
        t0 = time.monotonic()
        logits = m.forward_batch(ids.to(dev), torch.tensor(lens, device=dev), kv)
        samplers = [s.sampler for s in seqs]
        while True:
            next_ids = sample(logits, samplers, [s.tokens for s in seqs])
            host = next_ids.tolist()
            for s, tok in zip(seqs, host, strict=True):
                if not s.done:
                    self._accept(s, tok)
            self.metrics.step_time.observe(time.monotonic() - t0)
            if all(s.done for s in seqs):
                break
            t0 = time.monotonic()
            # Finished rows still ride along in the padded batch (static batching's waste) but
            # append nothing: new_len 0 keeps their KV length within the reserved slab.
            active = torch.tensor([0 if s.done else 1 for s in seqs], device=dev)
            logits = m.forward_batch(next_ids[:, None], active, kv)
        del kv
        self.metrics.num_running = 0
        self.metrics.kv_cache_usage = 0.0
