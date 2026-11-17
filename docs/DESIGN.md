# Ember — Design

Status: draft v1 (2026-11-17). Owner: repo author. This document comes before the code and is
updated whenever a milestone changes the design. Each significant tradeoff has an ADR in
[`docs/ADR/`](ADR/). Every number meant for a resume goes in [`docs/EVIDENCE.md`](EVIDENCE.md).

---

## 1. Problem statement

Serve an open-weights decoder-only LLM over an OpenAI-compatible HTTP API on **one NVIDIA GPU**,
with an engine written from scratch: model forward pass, KV-cache management, scheduler, sampler
and custom kernels. The engine must:

1. Be **numerically correct**: it matches Hugging Face `transformers` within stated tolerances,
   and every optimization keeps the golden tests passing.
2. Use GPU memory well. A paged KV cache, prefix sharing and preemption let more sequences
   run concurrently than a naive contiguous cache allows.
3. Keep latency predictable under load. Continuous batching, chunked prefill and pluggable
   scheduling policies control TTFT and inter-token latency tails.
4. Be **measured honestly**. Every claim has a reproducible command, the raw output and its
   limitations, and the baselines (vLLM, llama.cpp) run on the same hardware.

### 1.1 Hardware reality (this changes the plan)

| Item | Value | Source |
|---|---|---|
| GPU | NVIDIA GeForce GTX 1650 Ti (laptop), TU117, compute capability 7.5 | `nvidia-smi` 2026-11-17 |
| VRAM | 4096 MiB total, ~220 MiB already used by the desktop (WDDM) | `nvidia-smi` |
| Memory bus | GDDR6, max mem clock 6001 MHz → **~192 GB/s nominal** | derived, **to be measured in M0** |
| Compute | **No tensor cores**. FP16 runs at ~2× FP32 via half2: ~3.0 TFLOPS FP32 / ~6.1 TFLOPS FP16 nominal | vendor spec, **to be measured in M0** |
| bf16 | No native bf16 math on sm_75 | architecture |
| Driver / CUDA | 591.86 / CUDA 13.1 (driver API) | `nvidia-smi` |
| Host | Windows 11 + WSL2 Ubuntu 26.04, 8 vCPU, 7 GiB RAM visible to WSL, 16 GiB physical | `free`, `systeminfo` |

Consequences, each recorded as an ADR:

- **Precision is fp16, not bf16** ([ADR-0003](ADR/0003-numerics-fp16-and-golden-reference.md)).
  Llama/Qwen ship bf16 weights. We cast to fp16 and check for overflow during the golden tests.
- **Primary model: Llama-3.2-1B-Instruct** (2.47 GB fp16). It leaves ~1.1 GB for the KV cache and
  activations. **Dev/CI model: Qwen2.5-0.5B-Instruct** (0.99 GB, ungated, qkv-bias, different RoPE
  theta). Using two architectures stops us from hard-coding one model.
  Qwen2.5-1.5B fp16 (3.09 GB) does not fit with a useful KV cache. It becomes viable only as an
  INT8 target in M6 ([ADR-0004](ADR/0004-model-selection.md)).
- **7B/8B models do not fit on this GPU at any precision we support** (8B INT4 ≈ 4.5–5 GB). The
  engine and harness stay hardware-agnostic. Every 7B/8B run is marked **PENDING (needs ≥16 GB GPU)**
  in EVIDENCE.md and is reproducible with one command on rented hardware.
- **Without tensor cores, compute is low**, so the compute/memory ridge point sits at a small batch.
  We expect GEMMs at moderate batch sizes to be compute-bound much earlier than on an A100. This is
  an interesting roofline story, not a problem to hide.
- **WDDM watchdog (TDR)**. Windows can reset the GPU if one kernel runs about 2 s or longer. Long
  prefill kernels must be chunked. This is one more reason for chunked prefill.
- **Dev platform is WSL2** ([ADR-0002](ADR/0002-dev-platform-wsl2.md)). Official Triton and vLLM
  wheels are Linux-only.

### 1.2 Derived performance ceilings (computed, not measured)

Llama-3.2-1B fp16, decode, batch 1. Each step streams all weights once (≈2.47 GB, with the tied
embedding read once by `lm_head`):
`2.47 GB / 192 GB/s ≈ 12.9 ms/token → ≈ 78 tok/s upper bound`. At ~2.47 GFLOP/token and ~6 TFLOPS
FP16, the ridge sits at roughly **batch ≈ 30**. Above that, decode is compute-bound on this GPU.
These are targets for sanity-checking measurements. They are not results.

---

## 2. Goals and non-goals

**Goals:** the spec in the README/brief, delivered in the milestone order in §10.

**Non-goals:**
- Multi-GPU, tensor or pipeline parallelism, and multi-node serving.
- Training, fine-tuning and LoRA serving.
- Architectures beyond the Llama/Qwen2 decoder family (no MoE, no multimodal, no sliding window).
- Beam search, guided/JSON decoding, logprobs beyond top-1 (they can come later and are not scored).
- Production auth, TLS, multi-replica routing and persistence of KV across process restarts.
- Running on non-NVIDIA hardware. CPU execution exists **only** as a correctness/CI path.
- Beating vLLM on throughput. The goal is to understand and *explain* the gap with measurements.

---

## 3. Architecture

```
                 ┌──────────────────────────── API process ─────────────────────────────┐
 HTTP clients ──►│ FastAPI/uvicorn (asyncio)                                            │
  (SSE)          │  • /v1/chat/completions, /v1/completions, /health, /metrics          │
                 │  • admission: max_concurrency semaphore + bounded wait queue         │
                 │    → 429 + Retry-After when full (backpressure)                      │
                 │  • chat template + tokenizer (HF `tokenizers`)                       │
                 │  • on client disconnect → cancel(request_id)                         │
                 └───────────────┬──────────────────────────────────▲───────────────────┘
                     submit/cancel│ (thread-safe queue)              │ per-request async
                                  ▼                                  │ output queues
                 ┌──────────────────────────── Engine thread (owns GPU) ────────────────┐
                 │ loop:                                                                 │
                 │  1. drain submits/cancels                                             │
                 │  2. Scheduler.schedule() → StepPlan                                   │
                 │       policy: FCFS | shortest-prompt-first | tenant-fair (+aging)     │
                 │       token budget, max_num_seqs, chunked prefill, preemption         │
                 │          │                                                            │
                 │          ▼                                                            │
                 │     BlockManager ── BlockAllocator (free list, refcounts)             │
                 │          │          PrefixCache (chain-hash → block, LRU of ref=0)    │
                 │          │          SwapSpace (pinned CPU blocks)                     │
                 │          ▼                                                            │
                 │  3. ModelRunner.prepare(StepPlan) → flat input_ids, positions,        │
                 │       slot_mapping, block_tables, seq_lens, query_start_loc           │
                 │  4. Model.forward  (eager | CUDA-graph for decode-only batches)       │
                 │       Embedding → N × [FusedAddRMSNorm → QKV → FusedRoPE →            │
                 │       KV write → Attention(prefill: tiled flash | decode: paged) →    │
                 │       O-proj → FusedAddRMSNorm → SwiGLU MLP] → RMSNorm → lm_head      │
                 │  5. Sampler (batched GPU: penalties → temp → top-k → top-p → sample)  │
                 │       [+ speculative verify / rejection sampling in M6]               │
                 │  6. append tokens, incremental detokenize, stop checks, free blocks   │
                 │  7. publish outputs + metrics                                         │
                 └───────────────────────────────────────────────────────────────────────┘
                                  │
                         Metrics registry (Prometheus text) → /metrics
```

The **engine is a library** (`ember.engine.LLMEngine.step()`). The HTTP server is a thin adapter,
so offline benchmarks and tests drive the engine with no HTTP involved. The process and threading
model is decided in ADR-0006 (M2).

### Package layout (planned)

```
ember/
  config.py          model config parsing (HF config.json → ModelConfig)
  weights.py         safetensors loading, dtype cast, tied-embedding handling
  tokenizer.py       HF `tokenizers` + chat template rendering + incremental detokenizer
  model/
    layers.py        RMSNorm, RoPE (default + llama3 scaling), GQA attention, SwiGLU
    decoder.py       Llama/Qwen2 decoder (one implementation, config-driven)
  kv/
    allocator.py     block allocator, refcounts, free list
    block_manager.py block tables, prefix cache, COW, swap
  scheduler/         policies, StepPlan, preemption
  runner.py          input preparation, CUDA graphs
  sampling.py        batched sampler
  spec/              speculative decoding (n-gram + draft model)
  quant/             int8 / int4 weight-only
  kernels/           Triton kernels + PyTorch reference implementations
  server/            FastAPI app, SSE, admission, metrics
bench/               load generator, workloads, baseline launchers, report builder
tests/{unit,kernels,golden,integration,stat}/
scripts/             make_golden.py, gate.sh, download.sh, accept.sh
```

---

## 4. Data model

| Entity | Fields | Notes |
|---|---|---|
| `SamplingParams` | temperature, top_k, top_p, repetition_penalty, max_tokens, stop (strings), stop_token_ids, seed | validated at the API boundary |
| `Request` | id, tenant_id, arrival_time, prompt_token_ids, sampling_params, priority, cancel_flag | immutable after admission except the cancel flag |
| `Sequence` | request ref, token_ids (prompt + generated), num_computed_tokens, status ∈ {WAITING, RUNNING, PREEMPTED_SWAPPED, PREEMPTED_RECOMPUTE, FINISHED_*}, block_table: list[int], output text buffer | `num_computed_tokens` = tokens whose KV is in cache |
| `PhysicalBlock` | id, ref_count, block_hash (None until full), last_access | `block_size` tokens of K and V for **all layers** |
| `BlockAllocator` | free list (deque), blocks[], num_free | O(1) alloc/free |
| `PrefixCache` | `dict[hash → block_id]`, LRU of evictable (ref=0, hashed) blocks | hash = H(parent_hash, token_ids_of_block) |
| `SwapSpace` | pinned CPU tensor pool, CPU free list, map seq → CPU block ids | bounded size |
| `StepPlan` | list of (seq, num_new_tokens) for prefill chunks and decode, blocks to swap in/out, blocks to copy (COW) | the only interface from scheduler to runner |
| `KV tensors` | per layer: `k_cache, v_cache: [num_blocks, block_size, n_kv_heads, head_dim]` fp16 | layout decided in ADR (M3); a slot index is `block_id * block_size + offset` |

Static model state: `ModelConfig` (hidden, layers, heads, kv_heads, head_dim, intermediate,
vocab, rope_theta, rope_scaling, rms_eps, tie_embeddings, qkv_bias) and weights as plain tensors
(no `nn.Module` magic in the hot path).

---

## 5. Invariants

The code checks these with assertions in debug mode, plus property tests and scheduler
simulations.

- **I1 Block conservation.** `num_free + |{b : ref_count(b) > 0}| + |evictable cached blocks| == num_blocks`.
  Each block is in exactly one of three states: free, in-use (ref > 0), or cached-evictable
  (ref = 0, hashed, in LRU).
- **I2 No write to shared blocks.** A block with `ref_count > 1` is never written. Appending into a
  shared partial block triggers copy-on-write first.
- **I3 Only full blocks are hashed and shareable.** A block's hash covers the whole prefix (chain
  hash), so equal hashes imply equal token prefixes, up to a 2⁻¹²⁸-scale collision probability
  (ADR in M5).
- **I4 Coverage.** For every RUNNING sequence:
  `len(block_table) == ceil(num_computed_tokens_after_step / block_size)`, and the slot for token *i*
  is `block_table[i // bs] * bs + i % bs`.
- **I5 Positional correctness.** The RoPE position of a token is its absolute index in the sequence.
  It does not depend on chunking, batching, prefix-cache hits or preemption.
- **I6 Budget.** For every step: Σ new tokens ≤ `max_num_batched_tokens` and
  #seqs ≤ `max_num_seqs`.
- **I7 Residency.** The scheduler never runs a sequence whose KV is swapped out. Swap-in completes
  before the step that uses it.
- **I8 Prompt-order delivery.** Each request receives its tokens in order, each exactly once, and
  receives **exactly one** terminal event (`finish_reason` ∈ {stop, length, cancelled, error}).
- **I9 Prompt release.** Within one engine step after finish or cancel, every block of the sequence
  is dereferenced. Leaks are caught by a test asserting `num_free` returns to its initial value
  after an idle drain.
- **I10 Output equivalence.**
  - fp32 mode: every serving path (batched, paged, chunked, prefix-cached, preempted+resumed,
    CUDA graph, greedy speculative) produces **bit-identical greedy tokens** to the single-sequence
    reference path.
  - fp16 mode: logits stay within tolerance (ADR-0003). A greedy token may differ only at a
    position where the fp32 reference top-1/top-2 logit margin is below ε. Every such case is
    counted and reported, never silently accepted.
- **I11 Distribution preservation.** Speculative sampling leaves the target model's output
  distribution unchanged (exact under greedy, statistically tested under sampling).

---

## 6. Failure modes and handling

| # | Failure | Detection | Handling |
|---|---|---|---|
| F1 | Weights + activations don't fit at startup | profiling forward at max batch before KV allocation | size the KV pool from measured free memory × `gpu_mem_fraction`; refuse to start with a clear message if < 1 block per max_model_len |
| F2 | KV blocks run out mid-decode | allocator returns None | preempt the lowest-priority/most-recent sequence: **recompute** (drop blocks, requeue) or **swap** (copy to pinned CPU). Policy comparison in ADR (M5/M6). Swap space full → fall back to recompute |
| F3 | Prompt + max_tokens > max_model_len, or single prompt > total KV | validation at admission | HTTP 400 with a reason, never enqueued |
| F4 | Overload | wait queue at capacity | HTTP 429 + `Retry-After`; queue depth exported |
| F5 | Client disconnect / explicit cancel | `request.is_disconnected()` / cancel API | set cancel flag; engine frees blocks next step (I9); terminal event `cancelled` |
| F6 | Slow SSE consumer | per-request output queue high-water mark | the engine never blocks on a client. Tokens buffer up to a cap, then the request is cancelled with reason `slow_consumer` |
| F7 | Exception in the engine step | try/except around `step()` | fail in-flight requests with an `error` event, log the traceback, set `/health` unhealthy; no silent hang |
| F8 | NaN/Inf logits (fp16 overflow) | `isfinite` check on sampled rows (cheap, batched) | abort the affected request with `error`; counter `ember_nonfinite_logits_total`; the golden tests guard against systemic cases |
| F9 | Partial UTF-8 / multi-token characters | incremental detokenizer | emit text only when it decodes to complete characters (prefix-offset algorithm) |
| F10 | Stop string spanning token boundaries | stop matcher on detokenized tail | hold back up to `max(len(stop))-1` chars before emitting |
| F11 | CUDA-graph shape miss | batch size not in the captured set | pad to the next captured size, or fall back to eager. Counter exported |
| F12 | Starvation (shortest-prompt-first, tenant fairness) | wait-time histogram | aging term in the priority; tested by simulation |
| F13 | Prefix-cache eviction of a block still referenced | impossible by I1; asserted | only ref=0 blocks enter the LRU |
| F14 | Hash collision in the prefix cache | — | 128-bit+ hash. Probability documented; optional debug mode compares tokens on hit |
| F15 | GPU watchdog (WDDM TDR) on long kernels | — | chunked prefill caps per-kernel work; documented per kernel |
| F16 | Speculative draft/target vocab mismatch | config check at startup | refuse the configuration |

---

## 7. Metric definitions

All latencies use monotonic clocks. **Client-side** numbers (benchmarks) and **server-side** numbers
(`/metrics`) are reported separately and labelled. Percentiles are computed over completed requests
in the measurement window, after warmup is excluded.

| Metric | Definition |
|---|---|
| TTFT | Client: request sent → first SSE chunk with ≥1 content token received. Server: request admitted → first token handed to the output queue |
| ITL | Gap between consecutive token-bearing chunks of one request. With speculative decoding, one chunk can carry k tokens. We report both chunk-ITL and **TPOT** |
| TPOT | `(e2e_latency − TTFT) / (output_tokens − 1)` per request |
| E2E latency | Request sent → terminal chunk received |
| Output throughput | Σ output tokens / wall time of the measurement window (tokens/s) |
| Total throughput | Σ (prompt + output) tokens / wall time |
| Max sustainable rate @ SLO | Highest Poisson arrival rate (req/s) in a sweep where p99 TTFT ≤ T and p99 TPOT ≤ P. SLO values are stated per workload |
| Queue depth | Gauge: requests admitted but not yet scheduled |
| KV utilization | (blocks with ref > 0) / num_blocks. Cached-evictable blocks are reported separately |
| Prefix hit rate | Token-weighted: prompt tokens served from cache / prompt tokens looked up |
| Internal fragmentation | 1 − (tokens stored / slot capacity of allocated blocks) |
| Naive-cache waste | 1 − (tokens stored / (num_seqs × max_model_len)) for a contiguous per-sequence reservation |
| Max concurrent sequences | For a given workload length distribution and fixed KV memory, the most sequences simultaneously RUNNING |
| Acceptance rate (spec) | accepted draft tokens / proposed draft tokens. Also the mean tokens emitted per target forward |
| Kernel achieved bandwidth | bytes necessarily read + written / kernel time; reported as % of **measured** peak (M0 copy benchmark) and % of nominal |
| Kernel achieved FLOP/s | useful FLOPs / kernel time, % of measured and nominal peak |
| Perplexity | exp(mean NLL) on a fixed WikiText-2 test slice; tokenizer, context length and stride stated |

---

## 8. Test strategy

| Tier | Where | Content | Gate |
|---|---|---|---|
| **Unit** | CPU, no downloads | config parsing; RoPE variants vs HF functions; tiny **random-init** Llama/Qwen2 models (HF config, few layers) vs HF in fp32; allocator/block-manager property tests (Hypothesis); scheduler simulation with a fake model; sampler; detokenizer; stop matching | every commit, hosted CI |
| **Kernel** | GPU; tiny shapes also under `TRITON_INTERPRET=1` on CPU | each Triton kernel vs PyTorch reference over parameterized shapes/dtypes, including ragged lengths and block boundaries | GPU: local gate; interpreter: hosted CI |
| **Golden** | GPU (fp16) + CPU (fp32), real weights | (a) last-position and all-position logits vs HF on fixed prompts; (b) **50 prompts × 32 greedy tokens**, exact match; fp16 tie-margin rule per I10 | local gate on every change. Fixtures come from `scripts/make_golden.py` with pinned HF versions, so HF isn't needed at test time |
| **Equivalence** | GPU | I10: every serving path vs the reference single-sequence path | local gate from M2 onward |
| **Integration** | GPU or CPU tiny model | in-process server + `httpx`: SSE framing, cancellation frees blocks, 429 under overload, concurrent streams, OpenAI client compatibility | local gate |
| **Statistical** | CPU/GPU | speculative sampling vs direct sampling: χ² test on a toy vocab with known distributions + empirical next-token histograms on the real model | before M6 sign-off |
| **Benchmarks** | GPU | never in CI; results go only to EVIDENCE.md, with raw JSON under `bench/results/` | manual |
| **Static** | CPU | `ruff check`, `ruff format --check`, `mypy` (strict on `ember/`) | every commit |

**CI honesty note.** Hosted CI (GitHub Actions) has no GPU. Hosted CI runs unit, static and
interpreter-kernel tests. The real-weight golden, GPU kernel and equivalence tests run through
`scripts/gate.sh` on the dev GPU before every push, and a self-hosted runner on this machine is
optional. EVIDENCE.md records which tier produced which claim.

Each check is run separately (`pytest tests/unit`, `pytest tests/golden`, `ruff`, `mypy`,
`python -m bench...`). A check only counts as passed if its own output says so.

---

## 9. Benchmark methodology (summary; full detail in `bench/README.md` from M2)

- Workloads: **ShareGPT-style chat** (sampled length distributions from a public ShareGPT dump,
  seeded), **long-prompt summarization** (prompt ≈ 1.5–3k tokens, output ≈ 128), **shared-prefix
  RAG** (a common 1k-token system+context prefix, variable question suffix).
- Offline: all requests submitted at t=0; output throughput.
- Online: Poisson arrivals at fixed rates, sweeping up to saturation; TTFT/ITL/TPOT p50/p99.
- Baselines: vLLM (WSL2, same model and fp16, prefix caching on/off to match the experiment) and
  llama.cpp (`llama-server`, f16 GGUF converted from the same weights). Same prompts, same
  `max_tokens`, `ignore_eos` where supported.
- Ablations: each optimization is toggled independently with a config flag; the report shows the
  isolated delta.
- Every result records the GPU, driver, CUDA, torch/triton versions, commit SHA, config and command
  (EVIDENCE.md template).

---

## 10. Milestones (ordered; each is end-to-end before the next starts)

- [ ] **M0 — Foundations.** Repo, WSL2 toolchain (uv, Python 3.12, torch, triton), ruff/mypy/pytest
  wired up, hosted CI (CPU), model download script, **measured** HBM bandwidth and FP16/FP32 GEMM
  peak microbenchmarks recorded in EVIDENCE.md.
  *Exit:* `scripts/gate.sh` runs green with empty test suites; peaks recorded.
- [ ] **M1 — Correct single-sequence forward + greedy decode.** safetensors loader, RMSNorm,
  RoPE (default + llama3 scaling), GQA, SwiGLU, contiguous KV cache, greedy loop, tokenizer + chat
  template. Golden fixtures for Qwen2.5-0.5B and Llama-3.2-1B.
  *Exit:* logits within tolerance, 50/50 prompts exact greedy match (with the tie rule in fp16),
  tiny-model tests in hosted CI. Single-stream decode tok/s recorded as the first baseline.
- [ ] **M2 — Naive static batching + HTTP API + streaming; first benchmark baseline.** Padded batch
  forward, sampler (temperature/top-k/top-p/repetition penalty/stop), FastAPI SSE,
  cancellation, max-concurrency + 429, `/metrics` skeleton, load generator, first vLLM and
  llama.cpp baseline runs (or documented blockers).
  *Exit:* integration tests green; baseline numbers in EVIDENCE.md.
- [ ] **M3 — Paged KV cache + continuous batching.** Block allocator, block tables, slot mapping,
  iteration-level scheduler (FCFS), recompute preemption. PyTorch-reference paged attention first.
  *Exit:* I1–I10 tests green; fragmentation and max-concurrency vs naive reported.
- [ ] **M4 — Custom Triton kernels + CUDA graphs.** Paged decode attention, tiled flash prefill
  (online softmax), fused add+RMSNorm, fused RoPE; CUDA graphs for decode; profiler write-up
  before and after.
  *Exit:* per-kernel correctness + microbenchmark + roofline note; ablated end-to-end gains.
- [ ] **M5 — Prefix caching + chunked prefill + scheduling policies.** Chain-hash prefix cache with
  refcount/COW/LRU, chunked prefill with a configurable token budget, swap preemption, SPF and
  tenant-fair policies.
  *Exit:* hit rate + TTFT savings on the shared-prefix workload; p99 effects per policy; swap vs
  recompute ADR with data.
- [ ] **M6 — Speculative decoding + quantization.** n-gram/prompt-lookup drafting first, then
  draft-model drafting (Qwen2.5-0.5B → Qwen2.5-1.5B-INT8 fits in 4 GB); rejection sampling; INT8
  then INT4 weight-only (AWQ/GPTQ published weights), with perplexity next to speed and memory.
  *Exit:* greedy exact match + statistical test passing; acceptance rate and speedup per workload.
- [ ] **M7 — Full benchmark report + acceptance script.** `scripts/accept.sh`: download → golden →
  server → benchmark suite (Ember, vLLM, llama.cpp) → report with charts and ablations.
  7B/8B runs scripted and marked PENDING until a ≥16 GB GPU is available.
  *Stretch:* agent workloads (session pinning with TTL, COW fork, tool-blocked deprioritization,
  replayed multi-turn traces vs vLLM).

---

## 11. Risk register

| Risk | Impact | Mitigation / spike |
|---|---|---|
| Triton on sm_75 without tensor cores: `tl.dot` codegen/perf on TU117 | kernel milestone slower than hoped | spike in M0: run a Triton matmul + softmax smoke test; if `tl.dot` is poor, use FMA-style decode kernels (decode is memory-bound anyway) |
| vLLM support for sm_75 + 4 GB in WSL2 | no vLLM baseline on this GPU | try in M2 with `--gpu-memory-utilization`, fp16 and Qwen2.5-0.5B. If it fails, record the exact error in EVIDENCE.md, keep llama.cpp as the local baseline, and run vLLM on rented hardware |
| Llama-3.2 is a gated model on HF | download blocked | needs the user's HF token after accepting the license; Qwen2.5-0.5B (ungated) unblocks M1 meanwhile |
| fp16 overflow (weights trained in bf16) | NaN/Inf, golden failures | fp32 residual stream option; per-layer max-abs activation logging in the golden script |
| WSL2 7 GiB RAM cap | HF fp32 reference for 1B (~5 GB) + our model can't coexist | generate fixtures in a separate process, sequentially; optionally raise the WSL memory limit (user decision) |
| WSL2 GPU-profiling limits (Nsight Compute counters) | weaker kernel profiles | fall back to the PyTorch profiler + Triton `do_bench`; document the gap |
