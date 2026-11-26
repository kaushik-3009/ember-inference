# Ember — Design

Status: draft v1 (2026-11-17). Plain-language companion: [docs/learn/](learn/README.md). Owner: repo author. This document comes before the code and is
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
| Memory bus | GDDR6, 6001 MHz × 128-bit → ~192 GB/s nominal; **measured 181 GB/s read, ~172 GB/s copy** | nominal derived; measured in EVIDENCE E-1 |
| Compute | **No tensor cores**. Nominal ~3.0 TFLOPS FP32 / ~6.1 FP16. **Measured cuBLAS: fp32 2.72 TFLOPS, fp16 0.42 TFLOPS**; Triton fp16-load/fp32-FMA 2.61 TFLOPS | EVIDENCE E-2, E-4 |
| bf16 | No native bf16 math on sm_75 | architecture |
| Driver / CUDA | 591.86 / CUDA 13.1 (driver API) | `nvidia-smi` |
| Host | Windows 11 + WSL2 Ubuntu 26.04, 8 vCPU, 7 GiB RAM visible to WSL, 16 GiB physical | `free`, `systeminfo` |

Consequences, each recorded as an ADR:

- **Compute is fp32; fp16 is only a storage format**
  ([ADR-0007](ADR/0007-compute-dtype-on-tu117.md), which amends ADR-0003). Measured in M0:
  cuBLAS fp16 runs at 0.42 TFLOPS on this chip, against 2.72 TFLOPS for fp32, and collapses to
  ~7 GB/s at small-batch decode shapes. M1–M3 use fp32 weights. From M3.5, weights are stored in
  fp16 (cast from the bf16 checkpoints and checked for overflow), and our Triton GEMM does fp32
  math. KV is stored in fp16 from M3.
- **Two models, staged** ([ADR-0006](ADR/0006-staged-models-qwen3-then-qwen3.5.md)):
  - **Qwen3-0.6B** (Apr 2025, dense GQA + QK-norm, ~1.19 GB fp16, 112 KiB KV/token) is the
    model for **M1–M3**. It stays as the pure-transformer control afterwards.
  - **Qwen3.5-0.8B** (Feb 2026, text path, ~1.5 GB fp16) is added in **M3.5** and becomes the
    headline model. It is a **hybrid** model: 18 Gated DeltaNet (linear-attention) layers and
    6 gated full-attention layers. Each sequence therefore has a paged KV cache
    (12 KiB/token) *and* a fixed ~19.5 MB recurrent state
    ([ADR-0005](ADR/0005-model-selection-qwen3.5.md)).
  - **Bigger target: Qwen3.5-2B in INT8** (~2.3 GB) in M6. It is also the speculative-decoding
    target, drafted by 0.8B or the MTP head.
- **7B/8B-class models do not fit on this GPU at any precision we support.** The engine and
  harness stay hardware-agnostic. Every such run is marked **PENDING (needs ≥16 GB GPU)** in
  EVIDENCE.md and is reproducible with one command on rented hardware.
- **Without tensor cores, compute is low.** The ridge point is 2.72 TFLOPS / 181 GB/s ≈ 15
  FLOP/byte. In fp32, GEMMs become compute-bound at roughly M ≈ 30 tokens per step
  (measured: `gate_up` goes from 151 GB/s at M = 32 to 3.2 TFLOPS at M = 128, E-3). This is an
  interesting roofline story, not a problem to hide.
- **WDDM watchdog (TDR)**. Windows can reset the GPU if one kernel runs about 2 s or longer. Long
  prefill kernels must be chunked. This is one more reason for chunked prefill.
- **Dev platform is WSL2** ([ADR-0002](ADR/0002-dev-platform-wsl2.md)). Official Triton and vLLM
  wheels are Linux-only.

### 1.2 Derived performance ceilings (computed, not measured)

**Qwen3-0.6B, decode.** ≈596 M params in memory once the embedding is tied. Using the
measured 181 GB/s read bandwidth (E-1):
- **fp32 weights (M1–M3, ADR-0007):** 2.38 GB per step → ≈ 13.2 ms → **≈ 76 tok/s upper bound**
  at batch 1.
- **fp16-stored weights (W16A32, from M3.5):** 1.19 GB per step → ≈ 6.6 ms → **≈ 150 tok/s**.
- KV reads add 112 KiB × context length per sequence per step (fp16 KV). At 2k context that is
  224 MB per sequence, so **at long contexts KV traffic, not weights, dominates decode**. That is
  where paged attention efficiency matters.

**Qwen3.5-0.8B, decode (fp16-stored weights).** The text weights are estimated at ~0.76 B params ≈ 1.52 GB, which is
873 M total minus roughly 95 M of vision tower and 20 M of MTP layer. The exact count will be
taken from the checkpoint in M1. Each step streams all weights once, and the tied 248k × 1024
embedding is read once by `lm_head`. Each sequence also reads and writes its fp32 DeltaNet state:
2 × 18.9 MB ≈ 38 MB.
- Batch 1: `(1.52 GB + 0.04 GB) / 192 GB/s ≈ 8.1 ms/token → ≈ 120 tok/s upper bound`.
- Batch B: bytes ≈ 1.52 GB + B × 38 MB. The state traffic equals the weight traffic at
  **B ≈ 40**. Batching amortizes the weights but not the recurrent state, which is a structural
  difference from a pure transformer.
- At ~1.5 GFLOP/token and ~6 TFLOPS FP16, the GEMM ridge sits at roughly batch ≈ 30.

These are targets for sanity-checking measurements. They are not results.

---

## 2. Goals and non-goals

**Goals:** the spec in the README/brief, delivered in the milestone order in §10.

**Non-goals:**
- Multi-GPU, tensor or pipeline parallelism, and multi-node serving.
- Training, fine-tuning and LoRA serving.
- Architectures beyond Qwen3 dense and the Qwen3.5 hybrid family; vision/video inputs (the vision tower is not loaded); MoE variants.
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
                 │       Qwen3:   Embedding → 28 × AttnBlock (no gate, full RoPE)        │
                 │         → RMSNorm → lm_head                                           │
                 │       Qwen3.5: Embedding → 6 × [ 3 × DeltaNetBlock, 1 × AttnBlock ]   │
                 │         → RMSNorm → lm_head        (layer_types from config.json)     │
                 │       DeltaNetBlock: AddRMSNorm → in-proj → causal conv1d (conv state)│
                 │         → gated delta rule (prefill: chunked | decode: recurrent;     │
                 │           reads/writes the seq's fp32 state slot) → gated norm →      │
                 │           out-proj → AddRMSNorm → SwiGLU MLP                          │
                 │       AttnBlock: AddRMSNorm → QKV(+gate) → QK-norm → (partial) RoPE → │
                 │         KV write (paged) → Attention(prefill: tiled flash | decode:   │
                 │         paged) → sigmoid gate → O-proj → AddRMSNorm → SwiGLU MLP      │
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
model gets its own ADR in M2.

### Package layout (planned)

```
ember/
  config.py          model config parsing (HF config.json → ModelConfig)
  weights.py         safetensors loading, dtype cast, tied-embedding handling
  tokenizer.py       HF `tokenizers` + chat template rendering + incremental detokenizer
  model/
    layers.py        RMSNorm, RoPE (+ partial mRoPE in M3.5), GQA attention w/ QK-norm (+ output gate), SwiGLU
    deltanet.py      Gated DeltaNet + causal conv1d (M3.5)
    decoder.py       one config-driven decoder: Qwen3 dense, Qwen3.5 hybrid (layer_types)
  state/             DeltaNet recurrent + conv state slot pool (M3.5)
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
| `KV tensors` | per **attention** layer (6): `k_cache, v_cache: [num_blocks, block_size, n_kv_heads, head_dim]` fp16 | layout decided in ADR (M3); a slot index is `block_id * block_size + offset` |
| `StateSlotPool` | per **DeltaNet** layer (18): `ssm_state: [num_slots, 16, 128, 128]` fp32, `conv_state: [num_slots, conv_dim, 3]` fp16; free list of slot ids | one slot per RUNNING sequence; sized together with the KV pool at startup |
| `Sequence.state_slot` | int or None | the slot holding this sequence's recurrent state |
| `StateSnapshot` (M5) | block_hash → snapshot slot | recurrent state after exactly the prefix the block hash covers; enables prefix caching for hybrid layers |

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
- **I4b State coherence (hybrid layers).** A RUNNING sequence owns exactly one state slot. That
  slot's contents equal the recurrent state after exactly `num_computed_tokens` tokens. No other
  sequence writes it. A forked or prefix-hit sequence gets a *copy* of a snapshot, never an alias.
  Speculative verification commits state only for accepted tokens.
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
| F17 | State slots run out while KV blocks remain (or the reverse) | admission checks both pools | the scheduler admits a sequence only if both a slot and enough blocks are available. Preemption frees both. Pool sizes are reported separately |
| F18 | Rejected speculative tokens already applied to recurrent state | — | verification computes per-position states and commits the state at the last accepted position (or re-runs from a checkpoint). Tested by I10 under greedy |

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
| **Unit** | CPU, no downloads | config parsing; RoPE variants vs HF functions; tiny **random-init** Qwen3 (and from M3.5 Qwen3.5 text) models (HF config, few layers) vs HF in fp32; allocator/block-manager property tests (Hypothesis); scheduler simulation with a fake model; sampler; detokenizer; stop matching | every commit, hosted CI |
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

- [x] **M0 — Foundations.** (done 2026-11-17; see EVIDENCE E-1–E-4 and ADR-0007) Repo, WSL2 toolchain (uv, Python 3.12, torch, triton), ruff/mypy/pytest
  wired up, hosted CI (CPU), model download script, **measured** HBM bandwidth and FP16/FP32 GEMM
  peak microbenchmarks recorded in EVIDENCE.md.
  *Exit:* `scripts/gate.sh` runs green with empty test suites; peaks recorded.
- [x] **M1 — Correct single-sequence forward + greedy decode (Qwen3-0.6B).** (done 2026-11-17; EVIDENCE E-5, E-6) safetensors loader
  (tied-embedding dedup), RMSNorm, RoPE, GQA attention with QK-norm, SwiGLU, contiguous KV
  cache, greedy loop, tokenizer + chat template. Golden fixtures for Qwen3-0.6B.
  *Exit:* logits within tolerance, 50/50 prompts exact greedy match (with the tie rule in fp16),
  tiny-model tests in hosted CI. Single-stream decode tok/s recorded as the first baseline.
- [x] **M2 — Naive static batching + HTTP API + streaming; first benchmark baseline.** (done 2026-11-17; EVIDENCE E-7, E-8; ADR-0008) Padded batch
  forward, sampler (temperature/top-k/top-p/repetition penalty/stop), FastAPI SSE,
  cancellation, max-concurrency + 429, `/metrics` skeleton, load generator, first vLLM and
  llama.cpp baseline runs (or documented blockers).
  *Exit:* integration tests green; baseline numbers in EVIDENCE.md.
- [x] **M3 — Paged KV cache + continuous batching.** Block allocator, block tables, slot mapping,
  iteration-level scheduler (FCFS), recompute preemption. PyTorch-reference paged attention first.
  *Exit:* I1–I10 tests green; fragmentation and max-concurrency vs naive reported.
  *Done 2026-11-17:* E-9 (golden via the paged engine), E-10 (serving + capacity). Found: TPOT
  regression from prefill sharing steps with decode (→ M5 chunked prefill), and long prompts are
  KV-capacity-bound on 4 GB.
- [x] **M3.5 — Qwen3.5-0.8B hybrid support** ([ADR-0006](ADR/0006-staged-models-qwen3-then-qwen3.5.md)).
  **W16A32 Triton GEMM** (fp16-stored weights, fp32 FMA; ADR-0007; a prerequisite, because fp32
  Qwen3.5 weights do not fit), text-only weight loading (skip vision/MTP), attention output gate, partial interleaved mRoPE
  (verify it reduces to 1-D RoPE for text), Gated DeltaNet (recurrent PyTorch reference) + causal
  conv1d, `StateSlotPool`, two-pool admission control, invariant I4b.
  *Exit:* Qwen3.5 golden tests (logits + 50-prompt greedy) green. Both models serve through the
  same paged continuous-batching engine. Max concurrency is reported per model under the same
  memory budget.
  *Progress:* (a) W16A32 done 2026-11-17 (EVIDENCE E-12). (b) Qwen3.5 forward done 2026-11-17 (E-13: fp32
  bit-exact vs HF, 50/50 greedy in fp32 and W16A32); Gated DeltaNet prefill uses the chunked (UT) form
  and decode the recurrent form, as the HF reference does (ADR-0010). (c) serving done 2026-11-18
  (E-14): both models serve through one engine; 50/50 exact in the engine; at 1 GiB, 44 vs 29 chat
  and 39 vs 15 long sequences (Qwen3.5 vs Qwen3); +20% long-prompt throughput. Open: one
  unexplained engine failure in 6 Qwen3.5 serving runs (E-14e).
- [ ] **M4 — Custom Triton kernels + CUDA graphs.** Paged decode attention, tiled flash prefill
  (online softmax), fused add+RMSNorm, fused RoPE, **chunked gated-delta-rule prefill and fused
  recurrent decode update**; CUDA graphs for decode; profiler write-up before and after.
  *Exit:* per-kernel correctness + microbenchmark + roofline note; ablated end-to-end gains.
  *Progress (decode half done, E-15):* M4a paged decode attention (`fa835b4`), M4b CUDA graphs
  for pure-decode steps (`a38e86b`), M4c K-major W16A32 + fused recurrent DeltaNet decode
  (`d538812`); ADR-0011. Qwen3.5 decode step 69–96 → 14–26 ms; serving 2.8× chat and 1.53×
  long-prompt offline throughput, light-load TPOT p50 ~5× lower; still 50/50 exact. Costs:
  KV pool −33% (graph pool + scratch reserve). A light-load TTFT tail (mid-serving JIT
  compiles of the attention kernel) was found and fixed in `e9cb081` (E-16).
  Prefill (E-19): attention is only 3-6% of a Qwen3.5 prefill, so flash prefill is dropped;
  prefill matmuls moved from fp32 dequant + cuBLAS to Triton tiles (long-prompt TTFT -10%,
  throughput +8%); a first chunked DeltaNet prefill kernel was 4x slower (register spills).
  E-21: a sweep of chunk size / slice / warps found a spill-free shape (16-token chunks, 8
  warps); the fused prefill kernel is now 2.6-6.3x faster per layer than the PyTorch chunked
  rule and serves by default (fp32 logits within 1.4e-4 of HF, greedy 50/50 exact; the PyTorch
  path is still gated bit-exact). Remaining: fused add+RMSNorm / RoPE.
- [x] **M5 — Prefix caching + chunked prefill + scheduling policies.** Chain-hash prefix cache with
  refcount/COW/LRU, **DeltaNet state snapshots at block boundaries** (interval traded against
  memory; ADR), chunked prefill with a configurable token budget, swap preemption, SPF and
  tenant-fair policies.
  *Exit:* hit rate + TTFT savings on the shared-prefix workload; p99 effects per policy; swap vs
  recompute ADR with data.
  *Progress:* (a) chunked prefill done 2026-11-26 (E-22, `6dfe9b1`): budget 256 cuts the decode
  stall (ITL p99) 604 → 180 ms on long prompts for +18% light-load TTFT; default unchanged
  (budget = max_model_len). Golden 50/50 exact with chunking. (b) prefix caching done
  2026-11-26 (E-23, ADR-0012, `3e525cd`): chain-hashed KV blocks + DeltaNet state snapshots at
  branch points and prompt ends (proven/speculative eviction, 2 slots); shared 450-token context:
  throughput 2.8x, TTFT p99 8.4 → 1.1 s; chat unchanged; on by default. Golden 50/50 exact on
  follow-up turns. (c) admission policies done 2026-11-26 (E-25, ADR-0013): fcfs, spf (with
  aging) and tenant-fair; on a two-tenant backlog the light tenant's TTFT p99 13.7 → 1.4 s
  at no throughput cost; `fair` is the server default. (d) swap preemption done 2026-11-26
  (E-26, ADR-0013 §5): KV + DeltaNet state to host memory and back, 12-17 ms per round trip
  vs 83-590 ms of recompute; +4-6% throughput when preempting; the server default.
  *Done 2026-11-26.* Open: a host-memory tier for prefix-cache snapshots (E-24).
- [ ] **M6 — Speculative decoding + quantization.** n-gram/prompt-lookup drafting first, then
  MTP-head and draft-model drafting (Qwen3.5-0.8B → Qwen3.5-2B-INT8 fits in 4 GB); rejection
  sampling with recurrent-state rollback; INT8 then INT4 weight-only (AWQ/GPTQ published weights
  if available for Qwen3.5, else our own GPTQ-style pass), with perplexity next to speed and
  memory.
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
| ~~Triton on sm_75 without tensor cores~~ **Resolved in M0** | — | Triton works on sm_75 (vector add 178 GB/s, bit-exact). fp16 `tl.dot` is tile-fragile; fp16-load/fp32-FMA reaches 2.61 TFLOPS (E-4). cuBLAS fp16 is the real problem (E-2/E-3) → ADR-0007 |
| vLLM support for sm_75 + 4 GB in WSL2 | no vLLM baseline on this GPU | try in M2 with `--gpu-memory-utilization`, fp16 and Qwen3-0.6B (Qwen3.5-0.8B re-checked in M3.5). If it fails, record the exact error in EVIDENCE.md, keep llama.cpp as the local baseline, and run vLLM on rented hardware |
| HF `transformers` support for `qwen3_5` | golden reference unavailable | the config was written with 4.57.0.dev0; pin the first released version that includes `qwen3_5` and record it with the fixtures |
| Gated DeltaNet reference speed (recurrent PyTorch is O(T) Python steps) | slow golden runs | acceptable for M1 (prompts ≤ 512 tokens); chunked Triton kernel in M4 |
| Baselines may not support hybrid Qwen3.5 on sm_75 | missing comparison | check in M2; record exact errors; rent hardware if needed |
| fp16 overflow (weights trained in bf16) | NaN/Inf, golden failures | DeltaNet state already fp32; fp32 residual stream option; per-layer max-abs activation logging in the golden script |
| WSL2 7 GiB RAM cap | HF fp32 reference (~3.5 GB) + our model must not coexist | generate fixtures in a separate process, sequentially; optionally raise the WSL memory limit (user decision) |
| WSL2 GPU-profiling limits (Nsight Compute counters) | weaker kernel profiles | fall back to the PyTorch profiler + Triton `do_bench`; document the gap |
