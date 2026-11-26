"""Shared engine machinery: request intake, cancellation, token acceptance and output emission.

Concrete engines (static batching in M2, continuous batching in M3) only decide *which* tokens
run each step; turning a sampled token into stream output is identical for both.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass, field

from ember.engine.metrics import EngineMetrics
from ember.engine.stop import StopStringMatcher
from ember.engine.types import OutputSink, Request, RequestOutput
from ember.model.protocols import ServingModel
from ember.sampling import SamplerState
from ember.tokenizer import IncrementalDetokenizer, Tokenizer

log = logging.getLogger("ember.engine")


@dataclass
class Seq:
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
    # speculative decoding (M6): consecutive verify steps with no draft accepted, and steps
    # left to skip drafting (exponential backoff on prompts that do not repeat)
    spec_misses: int = 0
    spec_skip: int = 0
    spec_alpha: float = 0.8  # running estimate of the per-draft acceptance rate


class EngineBase:
    def __init__(self, model: ServingModel, tokenizer: Tokenizer, max_model_len: int) -> None:
        self.model = model
        self.tok = tokenizer
        self.max_model_len = max_model_len
        self.metrics = EngineMetrics()
        self._inbox: queue.Queue[tuple[Request, OutputSink]] = queue.Queue()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # ---- public, thread-safe API --------------------------------------------------------------

    def add_request(self, req: Request, sink: OutputSink) -> None:
        self._inbox.put((req, sink))

    def abort(self, req: Request) -> None:
        req.cancelled.set()

    def fits_alone(self, prompt_len: int, max_tokens: int) -> bool:
        raise NotImplementedError

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="ember-engine", daemon=True)
        self._thread.start()

    def shutdown(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=10)

    def _run(self) -> None:
        raise NotImplementedError

    # ---- helpers for the engine thread --------------------------------------------------------

    def _new_seq(self, req: Request, sink: OutputSink) -> Seq:
        p = req.params
        eos = frozenset(self.model.config.eos_token_ids)
        return Seq(
            req=req, sink=sink, sampler=SamplerState.create(p, self.model.device),
            detok=IncrementalDetokenizer(self.tok, req.prompt_ids),
            stopper=StopStringMatcher(p.stop),
            stop_ids=frozenset(p.stop_token_ids) | (frozenset() if p.ignore_eos else eos),
            tokens=list(req.prompt_ids),
        )  # fmt: skip

    def _finish_early(
        self, req: Request, sink: OutputSink, reason: str, err: str | None = None
    ) -> None:
        sink(RequestOutput(req.request_id, "", [], True, reason, len(req.prompt_ids), 0, err))
        self.metrics.finished(reason)

    def _emit(
        self, s: Seq, text: str, ids: list[int], reason: str | None, err: str | None = None
    ) -> None:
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
                          len(s.req.prompt_ids), s.n_generated, err)
        )  # fmt: skip

    def _accept(self, s: Seq, tok: int) -> None:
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
