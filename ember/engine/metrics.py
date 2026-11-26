"""Minimal Prometheus-style metrics (no client library: a handful of counters/gauges/histograms).

Definitions follow DESIGN.md section 7. All times are server-side and use time.monotonic().
"""

from __future__ import annotations

import bisect
import threading
from dataclasses import dataclass, field

LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0)


@dataclass
class Histogram:
    buckets: tuple[float, ...] = LATENCY_BUCKETS
    counts: list[int] = field(default_factory=list)
    total: float = 0.0
    n: int = 0

    def __post_init__(self) -> None:
        self.counts = [0] * (len(self.buckets) + 1)

    def observe(self, x: float) -> None:
        self.counts[bisect.bisect_left(self.buckets, x)] += 1
        self.total += x
        self.n += 1

    def render(self, name: str, help_: str) -> list[str]:
        lines = [f"# HELP {name} {help_}", f"# TYPE {name} histogram"]
        cum = 0
        for b, c in zip(self.buckets, self.counts, strict=False):
            cum += c
            lines.append(f'{name}_bucket{{le="{b}"}} {cum}')
        lines.append(f'{name}_bucket{{le="+Inf"}} {self.n}')
        lines += [f"{name}_sum {self.total}", f"{name}_count {self.n}"]
        return lines


class EngineMetrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.ttft = Histogram()
        self.itl = Histogram()
        self.e2e = Histogram()
        self.step_time = Histogram()
        self.requests_total: dict[str, int] = {}
        self.prompt_tokens_total = 0
        self.generation_tokens_total = 0
        self.num_waiting = 0
        self.num_running = 0
        self.kv_cache_usage = 0.0  # fraction of the KV budget reserved by the running batch
        self.state_slot_usage = 0.0  # hybrid models: fraction of DeltaNet state slots held
        self.prefix_cache_hit_rate = 0.0  # M5: cached / looked-up prompt tokens (cumulative)
        self.prefix_cache_query_tokens_total = 0  # M5: tokens looked up at admission
        self.prefix_cache_hit_tokens_total = 0  # M5: of which served from the cache
        self.prefix_cache_blocks = 0  # M5: KV blocks currently in the prefix cache
        self.prefix_snapshots = 0  # M5: DeltaNet state snapshots currently cached
        self.num_preemptions = 0  # cumulative (M3 recompute preemptions)
        self.swap_outs_total = 0  # M5d: preemptions that copied the sequence to host memory
        self.swap_ins_total = 0  # M5d: swapped sequences copied back
        self.swap_bytes_total = 0  # M5d: bytes copied in either direction
        self.spec_draft_tokens_total = 0  # M6: draft tokens proposed for verification
        self.spec_accepted_tokens_total = 0  # M6: of which accepted
        self.spec_verify_chunks_total = 0  # M6: verify chunks (one per sequence per step)
        self.graph_steps_total = 0  # M4: decode steps replayed from a CUDA graph
        self.chunked_prefill_steps_total = 0  # M5: steps with a mid-prompt chunk (no logits)
        self.healthy = True

    def finished(self, reason: str) -> None:
        with self._lock:
            self.requests_total[reason] = self.requests_total.get(reason, 0) + 1

    def render(self) -> str:
        with self._lock:
            lines: list[str] = []
            for name, kind, help_, value in (
                ("ember_num_requests_waiting", "gauge", "Requests admitted but not running (queue depth)", self.num_waiting),
                ("ember_num_requests_running", "gauge", "Requests in the running batch", self.num_running),
                ("ember_kv_cache_usage_ratio", "gauge", "Fraction of the KV cache in use (blocks used / total)", self.kv_cache_usage),
                ("ember_state_slot_usage_ratio", "gauge", "Fraction of DeltaNet state slots held (hybrid models; 0 otherwise)", self.state_slot_usage),
                ("ember_prefix_cache_hit_rate", "gauge", "Token-weighted prefix cache hit rate since start (0 with prefix caching off)", self.prefix_cache_hit_rate),
                ("ember_prefix_cache_query_tokens_total", "counter", "Tokens looked up in the prefix cache at admission", self.prefix_cache_query_tokens_total),
                ("ember_prefix_cache_hit_tokens_total", "counter", "Tokens served from the prefix cache (not recomputed)", self.prefix_cache_hit_tokens_total),
                ("ember_prefix_cache_blocks", "gauge", "KV blocks held by the prefix cache (in use or evictable)", self.prefix_cache_blocks),
                ("ember_prefix_cache_snapshots", "gauge", "DeltaNet state snapshots in the prefix cache (hybrid models)", self.prefix_snapshots),
                ("ember_prompt_tokens_total", "counter", "Prompt tokens processed", self.prompt_tokens_total),
                ("ember_generation_tokens_total", "counter", "Tokens generated", self.generation_tokens_total),
                ("ember_num_preemptions_total", "counter", "Sequences preempted (KV pool full)", self.num_preemptions),
                ("ember_swap_outs_total", "counter", "Preemptions that swapped the sequence to host memory (the rest recompute)", self.swap_outs_total),
                ("ember_swap_ins_total", "counter", "Swapped sequences copied back to the GPU", self.swap_ins_total),
                ("ember_swap_bytes_total", "counter", "Bytes copied between GPU and host by swapping", self.swap_bytes_total),
                ("ember_spec_draft_tokens_total", "counter", "Speculative draft tokens proposed", self.spec_draft_tokens_total),
                ("ember_spec_accepted_tokens_total", "counter", "Speculative draft tokens accepted", self.spec_accepted_tokens_total),
                ("ember_spec_verify_chunks_total", "counter", "Speculative verify chunks (sequence-steps with drafts)", self.spec_verify_chunks_total),
                ("ember_cuda_graph_steps_total", "counter", "Decode steps replayed from a CUDA graph", self.graph_steps_total),
                ("ember_chunked_prefill_steps_total", "counter", "Steps that ran a mid-prompt prefill chunk", self.chunked_prefill_steps_total),
                ("ember_healthy", "gauge", "1 if the engine loop is healthy", int(self.healthy)),
            ):  # fmt: skip
                lines += [f"# HELP {name} {help_}", f"# TYPE {name} {kind}", f"{name} {value}"]
            lines += ["# HELP ember_requests_finished_total Finished requests by reason",
                      "# TYPE ember_requests_finished_total counter"]  # fmt: skip
            for reason, n in sorted(self.requests_total.items()):
                lines.append(f'ember_requests_finished_total{{reason="{reason}"}} {n}')
            lines += self.ttft.render(
                "ember_time_to_first_token_seconds", "Admission to first token"
            )
            lines += self.itl.render(
                "ember_inter_token_latency_seconds", "Time between consecutive tokens of a request"
            )
            lines += self.e2e.render("ember_e2e_request_latency_seconds", "Admission to finish")
            lines += self.step_time.render(
                "ember_engine_step_seconds", "Wall time of one engine step"
            )
            return "\n".join(lines) + "\n"
