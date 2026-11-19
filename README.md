# Ember

**An LLM inference engine written from scratch**: model forward pass, paged KV cache,
continuous-batching scheduler, OpenAI-compatible streaming server, and custom Triton kernels.
It serves Qwen3-0.6B and the hybrid Qwen3.5-0.8B (Gated DeltaNet + attention) on one 4 GB
laptop GPU (GTX 1650 Ti, no tensor cores).

On the same GPU, prompts and load generator, Ember now delivers **3.4× the throughput of
llama.cpp** and meets a latency SLO at every load tested, while reproducing Hugging Face's
greedy output token for token. Every number below links to its raw data, exact command and
commit in [EVIDENCE.md](docs/EVIDENCE.md). An animated version of these results is in
[`site/index.html`](site/index.html) (a single self-contained page; open it in a browser).

## Results

### Ember vs llama.cpp (E-20)

Qwen3-0.6B, same GPU, same 32 prompts per point, same client. llama.cpp in fp16 with its best
setting on this GPU (8 parallel slots; 16 was slower).

| | Ember (M4) | llama.cpp |
|---|---|---|
| Chat, offline throughput | **466 tok/s** | 135 tok/s |
| Long prompts (~520 tokens), offline throughput | **139 tok/s** | 41 tok/s |
| Time per output token, chat @0.25 req/s (p50) | **14.7 ms** | 28.2 ms |
| Highest load meeting the SLO (p99 TTFT ≤ 2 s, p99 TPOT ≤ 100 ms), chat | **≥ 2 req/s** | 1 req/s |
| First-token latency, long prompts @0.5 req/s (p50) | 337 ms | **135 ms** |

llama.cpp still wins first-token latency at light load: its fp16 prefill is faster than
Ember's fp32-compute design allows on this GPU ([ADR-0007](docs/ADR/0007-compute-dtype-on-tu117.md)).

### How it got there

Same workloads at every milestone ([E-8](docs/EVIDENCE.md), E-10, E-15, E-20).

| Milestone | What changed | Chat offline throughput | Chat p99 TTFT @0.25 req/s |
|---|---|---|---|
| M2 | Static batching, fp32 | 47 tok/s | 25.1 s |
| M3 | Paged KV cache + continuous batching | 90 tok/s | 0.52 s |
| M3.5 | fp16-stored weights (W16A32 Triton GEMM): 5.8× more KV | 1.6–1.9× M3 | |
| M4 | Paged-attention kernel, CUDA graphs, K-major matmuls, fused DeltaNet, prefill tiles | **466 tok/s** | 0.66 s |

The M4 decode step on Qwen3.5-0.8B went from **69–96 ms to 14–26 ms**, one change at a time
([E-15](docs/EVIDENCE.md)):

| Rows × context | Before M4 | + attention kernel | + CUDA graphs | + K-major matmuls | + fused DeltaNet |
|---|---|---|---|---|---|
| 1 × 128 | 69.1 ms | 74.3 | 15.7 | 16.2 | **14.0** |
| 8 × 400 | 88.6 ms | 79.3 | 56.1 | 35.8 | **21.9** |
| 13 × 400 | 87.7 ms | 84.0 | 75.9 | 47.7 | **26.0** |

### Correct before fast

- **Bit-exact model.** Qwen3 and Qwen3.5 forward passes match Hugging Face transformers
  bit-for-bit in fp32; 50/50 golden prompts produce identical greedy tokens, through the full
  serving engine too, including under preemption (E-5, E-9, E-13, E-14).
- **373 tests** in four tiers (CPU unit, integration, GPU kernels, real-weight golden), run by
  [`scripts/gate.sh`](scripts/gate.sh) before every push; CPU tiers also run in CI.
- **Kernels tested against references**, including property tests of the scheduler and its
  invariants (Hypothesis).

## Engineering highlights

Each one is written up as an interview story in [docs/STORIES.md](docs/STORIES.md).

- **fp16 was 6× slower than fp32 on this GPU** (no tensor cores). Measured it, then designed
  around it: weights stored in fp16, math in fp32, converted in registers by a custom Triton
  GEMM (S1, ADR-0007).
- **A light-load latency tail that was the compiler.** A Triton kernel took a per-step value as
  a compile-time constant and recompiled itself (~1 s) mid-serving. Found with a per-step
  trace, fixed, and proven with a new cold-cache benchmark mode: p99 TTFT 1,435 → 775 ms (S15).
- **Profiling killed the planned kernel.** Flash prefill attention was next on the plan;
  attention turned out to be 3–6% of prefill. Re-tiling the prefill matmuls instead cut
  long-prompt TTFT by 10%. The DeltaNet kernel I did write was exact but 4× slower (register
  spills), and is reported as a negative result (S16).
- **Honest benchmarking.** Interleaved A/B repeats with ranges, baseline commits run from git
  worktrees, regressions reported next to wins, and corrections when a result did not
  reproduce (S4, S9, S10).

## Inside

```
HTTP (FastAPI, SSE, OpenAI-style API, backpressure)
  └─ engine thread: scheduler (token budget, preemption) → block allocator (paged KV)
       → model: Qwen3 (28 attention layers) | Qwen3.5 (18 Gated DeltaNet + 6 gated attention)
       → Triton kernels: paged decode attention, W16A32 GEMM (K-major), fused DeltaNet decode
       → CUDA graphs for decode-only steps → batched sampler
```

| Path | What's there |
|---|---|
| [`ember/model/`](ember/model) | Qwen3 and Qwen3.5 written from scratch (RoPE, QK-norm, GQA, gated attention, Gated DeltaNet chunked + recurrent) |
| [`ember/kv/`](ember/kv) | Paged KV cache, block tables, DeltaNet state-slot pool |
| [`ember/engine/`](ember/engine) | Continuous-batching engine, scheduler, CUDA graph capture, memory budgeting |
| [`ember/kernels/`](ember/kernels) | Triton kernels |
| [`ember/server/`](ember/server) | OpenAI-compatible HTTP server with streaming |
| [`bench/`](bench) | Load generator, microbenchmarks, profilers; raw results in `bench/results/` |
| [`docs/`](docs) | [Design](docs/DESIGN.md), [ADRs](docs/ADR/), [evidence log](docs/EVIDENCE.md), [learning guide](docs/learn/README.md), [stories](docs/STORIES.md) |

## Run it

WSL2 or Linux with an NVIDIA GPU and [uv](https://docs.astral.sh/uv/).

```bash
export UV_PROJECT_ENVIRONMENT=$HOME/.venvs/ember   # keep the venv off /mnt/* (ADR-0002)
uv sync --extra reference
scripts/download.sh qwen3.5-0.8b                   # pinned revision, SHA-256 verified
uv run python -m ember.server --model-dir ~/models/qwen3.5-0.8b \
  --served-model-name qwen3.5-0.8b --port 8000
```

```bash
curl -N localhost:8000/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"qwen3.5-0.8b","messages":[{"role":"user","content":"Hello!"}],"stream":true}'
```

Tests and benchmarks:

```bash
scripts/gate.sh                                     # lint, types, CPU, GPU and golden tiers
WORKLOADS="chat long" scripts/bench_serving.sh ember mylabel inf 0.5
```

## Status

| | Milestone | Status | Learn | Evidence |
|---|---|---|---|---|
| M0 | Toolchain, gate, GPU peaks | done | [01](docs/learn/01-m0-foundations.md) | E-1–E-4 |
| M1 | Correct Qwen3 forward pass + golden tests | done | [02](docs/learn/02-m1-forward-pass.md) | E-5, E-6 |
| M2 | Static batching, sampler, HTTP API, first baselines | done | [03](docs/learn/03-m2-serving.md) | E-7, E-8 |
| M3 | Paged KV cache + continuous batching | done | [04](docs/learn/04-m3-paged-kv-continuous-batching.md) | E-9, E-10 |
| M3.5 | Qwen3.5 hybrid model + W16A32 Triton GEMM | done (one open serving failure, E-14e) | [05](docs/learn/05-m3.5-fp16-weights-and-qwen3.5.md) | E-12–E-14 |
| M4 | Triton kernels + CUDA graphs | decode and prefill matmuls done; DeltaNet prefill kernel in progress | [06](docs/learn/06-m4-kernels-and-cuda-graphs.md) | E-15–E-20 |
| M5 | Prefix caching, chunked prefill, scheduling policies | planned | | |
| M6 | Speculative decoding + quantization | planned | | |
| M7 | Full benchmark report | planned | | |

Known open issue: one unexplained engine failure in an early Qwen3.5 serving run (E-14e), not
reproduced in dozens of serving runs since; Qwen3.5 serving is not yet claimed to be stable.

New to inference engines? The [learning guide](docs/learn/README.md) explains every
milestone in plain language, starting from what a KV cache is.
