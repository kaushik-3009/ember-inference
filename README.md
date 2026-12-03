<h1 align="center">Ember</h1>

<p align="center">
  <b>An LLM inference engine written from scratch</b><br>
  model forward pass · paged KV cache · continuous batching · OpenAI-compatible streaming server · custom Triton kernels
</p>

<p align="center">
  <img alt="3.4x llama.cpp throughput" src="https://img.shields.io/badge/throughput-3.4%C3%97%20llama.cpp-e8590c">
  <img alt="50/50 golden prompts exact" src="https://img.shields.io/badge/golden%20prompts-50%2F50%20exact-2b8a3e">
  <img alt="529 tests" src="https://img.shields.io/badge/tests-529-1971c2">
  <img alt="GPU" src="https://img.shields.io/badge/GPU-GTX%201650%20Ti%20%C2%B7%204%20GB-555">
  <img alt="Python" src="https://img.shields.io/badge/python-3.12-3776ab">
  <img alt="Triton" src="https://img.shields.io/badge/kernels-Triton-6741d9">
</p>

<p align="center">
  <a href="https://ember-inference.vercel.app"><img src="assets/site.png" alt="Ember results page: 3.4x llama.cpp offline throughput, 5x faster decode step, 50/50 greedy outputs identical to Hugging Face" width="860"></a>
  <br><sub>The results page: <a href="https://ember-inference.vercel.app">ember-inference.vercel.app</a> (source: <a href="site/index.html"><code>site/index.html</code></a>).</sub>
</p>

Ember serves Qwen3-0.6B and the hybrid Qwen3.5-0.8B (Gated DeltaNet + attention) on a 4 GB
laptop GPU without tensor cores. With the same GPU, prompts and load generator, it reaches
3.4× the offline throughput of llama.cpp and stays within the latency target (below) at
twice the load. Its greedy output matches Hugging Face transformers token for token. Raw benchmark data is in
[`bench/results/`](bench/results).

## Milestones

Ember was built in milestones, each measured against the previous one on the same workloads.
M0–M4 serving numbers use Qwen3-0.6B; M5 and M6 use Qwen3.5-0.8B. "Chat" is 32 requests with
~120-token prompts; "offline" means all requests sent at once.

| | What was added | What it changed |
|---|---|---|
| **M0** | Toolchain, test gate, GPU microbenchmarks | Memory bandwidth measured at 171–183 GB/s. cuBLAS fp16 matmuls ran 6× slower than fp32 on this GPU, so all compute stays in fp32 |
| **M1** | Qwen3 forward pass, golden tests | Bit-for-bit equal to Hugging Face in fp32; 50/50 golden prompts identical. 21.5 tok/s single-stream decode |
| **M2** | Static batching, sampler, OpenAI-compatible streaming server | First served baseline: chat 47 tok/s offline, p99 time to first token 25.1 s at 0.25 req/s |
| **M3** | Paged KV cache, continuous batching, preemption | Chat 47 → 90 tok/s; p99 time to first token 25.1 → 0.52 s |
| **M3.5** | Weights stored in fp16 with fp32 math (Triton GEMM); Qwen3.5 hybrid model | Weight memory halved, 5.8× more KV cache, throughput 1.6–1.9× |
| **M4** | Paged-attention kernel, CUDA graphs, K-major matmuls, fused DeltaNet kernels | Decode step 69–96 → 14–26 ms; chat 466 tok/s offline, 3.4× llama.cpp |
| **M5** | Chunked prefill, prefix caching, admission policies, swap preemption | Worst inter-token gap on long prompts 604 → 180 ms (p99); 2.8× throughput on a shared 450-token context; a light tenant's p99 time to first token 13.7 → 1.4 s behind a heavy one; preemption by swap costs 12–17 ms instead of 83–590 ms of recompute |
| **M6** | Speculative decoding (prompt lookup), INT8/INT4 weight-only quantization | On text that copies its prompt, 98–99% of drafts accepted and time per output token 21.4 → 15.6 ms at 1 req/s; verify steps run without CUDA graphs, so a cost gate keeps offline throughput at baseline and the shipped gain is 21.4 → 19.7 ms. INT8: perplexity +0.3%, weights 1,434 → 720 MiB, KV cache 5.2× larger, speed unchanged |
| **M7** | Full benchmark report. *Planned* | |

### Ember vs llama.cpp

Qwen3-0.6B, same GPU, same 32 prompts per point, same client. llama.cpp in fp16 with its best
setting on this GPU (8 parallel slots; 16 was slower).

| | Ember (M4) | llama.cpp |
|---|---|---|
| Chat, offline throughput | **466 tok/s** | 135 tok/s |
| Long prompts (~520 tokens), offline throughput | **139 tok/s** | 41 tok/s |
| Time per output token, chat @0.25 req/s (p50) | **14.7 ms** | 28.2 ms |
| Highest load meeting the SLO (p99 TTFT ≤ 2 s, p99 TPOT ≤ 100 ms), chat | **≥ 2 req/s** | 1 req/s |
| First-token latency, long prompts @0.5 req/s (p50) | 337 ms | **135 ms** |

llama.cpp has lower first-token latency at light load because its fp16 prefill is faster than
Ember's fp32 compute on this GPU.

### The M4 decode step, one change at a time

Qwen3.5-0.8B, wall time of one decode step:

| Rows × context | Before M4 | + attention kernel | + CUDA graphs | + K-major matmuls | + fused DeltaNet |
|---|---|---|---|---|---|
| 1 × 128 | 69.1 ms | 74.3 | 15.7 | 16.2 | **14.0** |
| 8 × 400 | 88.6 ms | 79.3 | 56.1 | 35.8 | **21.9** |
| 13 × 400 | 87.7 ms | 84.0 | 75.9 | 47.7 | **26.0** |

## Correctness

- Qwen3 and Qwen3.5 forward passes match Hugging Face transformers bit-for-bit in fp32. All 50
  golden prompts produce identical greedy tokens, also through the full serving engine and
  under preemption. The fused DeltaNet prefill kernel sums in a different order (logits within
  1.4e-4 of Hugging Face, same greedy tokens); it is tested against its own frozen bound, and
  the PyTorch path stays bit-exact.
- Speculative decoding keeps greedy output unchanged. Sampled output is checked with a χ²
  test against the exact target distribution, including a negative control that the test
  catches a wrong verifier.
- 529 tests in four tiers (CPU unit, integration, GPU kernels, real-weight golden), run by
  [`scripts/gate.sh`](scripts/gate.sh) before every push; the CPU tiers also run in CI. The
  scheduler has property tests (Hypothesis).

## Problems solved along the way

- **fp16 matmuls were 6× slower than fp32 on this GPU** (no tensor cores). Weights are stored
  in fp16 and converted to fp32 in registers by a custom Triton GEMM: half the weight memory,
  2.61 TFLOPS against 2.72 for plain fp32.
- **A latency tail caused by kernel recompiles.** A Triton kernel took a per-step value as a
  compile-time constant and recompiled (~1 s) during serving. A per-step trace found it; a
  cold-cache benchmark mode confirmed the fix: p99 time to first token 1,435 → 775 ms.
- **Prefill profiling.** A flash-attention prefill kernel was next on the plan, but
  attention was 3–6% of prefill time. Re-tiling the prefill matmuls cut long-prompt time to
  first token by 10%. The first fused DeltaNet prefill kernel was 4× slower than PyTorch
  (register spills); a sweep of compiled variants found a shape without spills, 2.6–6.3× faster
  per layer, cutting Qwen3.5 long-prompt time to first token another 12%.
- **Prefix caching for a hybrid model.** Sharing KV blocks covers the attention layers.
  Qwen3.5's DeltaNet layers also need a 19 MB state snapshot at the exact reuse point, taken
  during prefill at no extra cost. Benchmarks caught snapshots starving the KV pool and a batch
  of prompts evicting the one useful snapshot; both are fixed.
- **Speculative decoding with recurrent state.** Attention can ignore rejected draft tokens,
  but a DeltaNet layer folds every token into its state. Ember verifies drafts without writing
  the state, then replays only the accepted tokens, in one fused kernel per layer. The first
  version did this one sequence at a time and made serving 3–6× slower.
- **Quantized weights shrank the KV cache.** INT8 halved weight memory, yet the KV pool came out
  7× smaller: quantizing one matrix at a time on the GPU fragmented PyTorch's caching allocator
  (760 MiB in use, 2,060 MiB held). Staging the quantized matrices through the CPU fixed it:
  KV pool 951 → 4,962 blocks.
- **Benchmark method.** A/B runs are interleaved and repeated with ranges reported; baselines
  run from git worktrees at their own commits; regressions are reported next to gains.

## Inside

<p align="center"><img src="assets/architecture.svg" alt="Ember architecture: clients, FastAPI server, engine thread (scheduler, block allocator, step runner with CUDA graphs, sampler), model forward with three custom Triton kernels, and GPU memory" width="860"></p>

Purple boxes are custom Triton kernels. Per decode step the host does one copy and one graph
launch; prefill runs eagerly.

| Path | What's there |
|---|---|
| [`ember/model/`](ember/model) | Qwen3 and Qwen3.5 written from scratch (RoPE, QK-norm, GQA, gated attention, Gated DeltaNet chunked + recurrent) |
| [`ember/kv/`](ember/kv) | Paged KV cache, block tables, prefix cache, DeltaNet state-slot pool, host swap pool |
| [`ember/engine/`](ember/engine) | Continuous-batching engine, scheduler, admission policies, CUDA graph capture, memory budgeting |
| [`ember/spec/`](ember/spec) | Speculative decoding: prompt-lookup drafter, greedy and rejection-sampling verification |
| [`ember/kernels/`](ember/kernels) | Triton kernels |
| [`ember/server/`](ember/server) | OpenAI-compatible HTTP server with streaming |
| [`bench/`](bench) | Load generator, microbenchmarks, profilers; raw results in `bench/results/` |

## Run it

WSL2 or Linux with an NVIDIA GPU and [uv](https://docs.astral.sh/uv/).

```bash
export UV_PROJECT_ENVIRONMENT=$HOME/.venvs/ember   # keep the venv off /mnt/* (slow on WSL2)
uv sync --extra reference
scripts/download.sh qwen3.5-0.8b                   # pinned revision, SHA-256 verified
uv run python -m ember.server --model-dir ~/models/qwen3.5-0.8b \
  --served-model-name qwen3.5-0.8b --port 8000
```

```bash
curl -N localhost:8000/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"qwen3.5-0.8b","messages":[{"role":"user","content":"Hello!"}],"stream":true}'
```

Optional: `--speculative ngram` for speculative decoding (helps on outputs that quote the
prompt), `--weight-dtype int8` for a 5× larger KV cache at +0.3% perplexity (`int4` is
experimental: +29% perplexity).

Tests and benchmarks:

```bash
scripts/gate.sh                                     # lint, types, CPU, GPU and golden tiers
WORKLOADS="chat long" scripts/bench_serving.sh ember mylabel inf 0.5
```

Known open issue: one unexplained engine failure in an early Qwen3.5 serving run, not
reproduced in dozens of serving runs since; Qwen3.5 serving is not yet claimed to be stable.
