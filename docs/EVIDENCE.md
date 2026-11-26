# Evidence log

Rules:
- Every number that could appear on a resume or in the README has an entry here.
- Each entry records the date, commit SHA, hardware and config, exact command, input size, raw
  result (or a path to the raw JSON under `bench/results/`) and limitations.
- Nothing is estimated or extrapolated here. Derived ceilings live in DESIGN.md and are labelled
  as such.
- Runs that need hardware we don't have are listed with status **PENDING**, together with the
  command that will produce them.

## Environment snapshot (2026-11-17, before any code)

| Field | Value |
|---|---|
| GPU | NVIDIA GeForce GTX 1650 Ti (laptop), compute capability 7.5, 4096 MiB |
| Driver | 591.86 (WDDM), CUDA driver API 13.1 |
| OS | Windows 11 Home 10.0.26300 + WSL2 Ubuntu 26.04.1 LTS |
| WSL resources | 8 vCPU, 7 GiB RAM (a 5 GB cap is configured in `.wslconfig`; it applies after the next WSL restart) |
| Command | `nvidia-smi --query-gpu=name,compute_cap,memory.total,clocks.max.memory,clocks.max.sm --format=csv` |
| Raw | `NVIDIA GeForce GTX 1650 Ti, 7.5, 4096 MiB, 6001 MHz, 2100 MHz` |

---

## Entry template

```
### E-<n>: <short claim>
- Date:
- Commit:
- Hardware: (GPU, driver, CUDA, torch, triton versions)
- Model / precision:
- Config: (engine flags)
- Command:
- Input size: (num prompts, length distribution, rates)
- Raw result: (inline or bench/results/<file>.json)
- Limitations:
- Status: MEASURED | PENDING
```

## Entries

Common to E-1 through E-4:
- Date: 2026-11-17.
- Commit: `1be6ab7` (clean tree; `git_dirty: false` in every JSON).
- Hardware: GTX 1650 Ti laptop (TU117, sm_75, 16 SMs, 4 GiB), driver 591.86, WSL2 Ubuntu 26.04.
- Software: Python 3.12.16, torch 2.11.0+cu128 (CUDA 12.8 runtime), triton 3.6.0.
- Clocks: `nvidia-smi` read 1890 MHz SM / 6000 MHz memory right after the runs (60 °C,
  21 W). Clocks were not locked; this is a laptop GPU under default boost behaviour.
- Raw JSON files are in `bench/results/` and include the full environment block.

### E-1: Achievable DRAM bandwidth ≈ 171–183 GB/s (89–95% of the 192 GB/s nominal)
- Command: `python -m bench.peaks --iters 50`
- Input: fp16 buffers of 64, 256 and 512 MiB, 5 warmup + 50 timed iterations each, timed with
  CUDA events.
- Raw (`bench/results/peaks_20261117T024153Z.json`), median:

  | Size | copy (read + write counted) | read-only (`sum`) |
  |---|---|---|
  | 64 MiB | 167.8 GB/s | 159.4 GB/s |
  | 256 MiB | 172.5 GB/s | 178.6 GB/s |
  | 512 MiB | 170.8 GB/s | 181.2 GB/s |

  Triton vector add (`bench/results/triton_smoke_20261117T024206Z.json`): 177.7 GB/s.
- **Peak to use as the denominator in later "% of peak" claims: 181 GB/s (read) and
  ~172 GB/s (copy).** Nominal is 192 GB/s (6001 MHz GDDR6 × 128-bit, derived).
- Limitations: unlocked clocks; a single run per size (medians over 50 iterations); no L2
  effects isolated (the buffers are far larger than L2).

### E-2: cuBLAS dense GEMM — fp32 1.75–2.72 TFLOPS, fp16 0.42 TFLOPS
- Command: `python -m bench.peaks --iters 50` (same run as E-1)
- Input: square n × n, n ∈ {1024, 2048, 4096}, `torch.matmul`, 5 warmup + 50 timed iterations.
- Raw, median TFLOPS (FLOPs = 2n³):

  | n | fp32 | fp16 |
  |---|---|---|
  | 1024 | 1.75 | 0.41 |
  | 2048 | 2.72 | 0.42 |
  | 4096 | 1.75 | 0.42 |

- Limitations: n = 4096 fp32 drops back to 1.75. Likely thermal or boost behaviour over the
  78 ms kernels, or a cuBLAS heuristic; not investigated. Nominal is ~3.0 TFLOPS fp32 and
  ~6.1 fp16 (vendor figures at 1485 MHz boost); fp16 does not come close on this part.

### E-3: At serving shapes, cuBLAS fp16 collapses for M ≥ 2; fp32 is fastest
- Command: `python -m bench.gemm_dtypes`
- Input: Qwen3-0.6B projection shapes [M × K] × [K × N], M ∈ {1, 8, 32, 128, 512, 2048}
  (lm_head only up to M = 128), with `triton.testing.do_bench` (10 warmup, 100 ms rep).
- Raw: `bench/results/gemm_dtypes_20261117T024228Z.json`. Excerpt, `gate_up` (K=1024, N=6144):

  | M | fp32 | fp16 | fp16 + `allow_fp16_accumulation` | bf16 |
  |---|---|---|---|---|
  | 1 | 0.162 ms (155 GB/s) | 0.109 ms (116 GB/s) | 1.805 ms (7.0 GB/s) | 0.109 ms (116 GB/s) |
  | 8 | 0.156 ms (163 GB/s) | **1.940 ms (6.5 GB/s)** | 1.804 ms | 0.154 ms (83 GB/s) |
  | 32 | 0.172 ms (2.34 TF) | 1.971 ms (0.20 TF) | 2.406 ms | 0.263 ms (1.53 TF) |
  | 128 | 0.497 ms (3.24 TF) | 3.925 ms (0.41 TF) | 3.610 ms | 0.930 ms (1.73 TF) |
  | 2048 | 9.496 ms (2.71 TF) | 61.812 ms (0.42 TF) | 57.453 ms | 15.923 ms (1.62 TF) |

  `lm_head` (K=1024, N=151936): M=1 fp32 3.454 ms (180 GB/s), fp16 2.653 ms (117 GB/s);
  M=8 fp32 3.776 ms, fp16 **48.133 ms**.
- Limitations: cuBLAS heuristics depend on the version (CUDA 12.8 runtime bundled with torch).
  We did not identify which cuBLAS kernel gets selected (that needs Nsight Compute). Isolated
  GEMMs with weights already resident; no surrounding model.

### E-4: Triton fp16-load / fp32-FMA GEMM reaches 2.61 TFLOPS (6.2× cuBLAS fp16, 0.96× cuBLAS fp32)
- Command: `python -m bench.triton_smoke`
- Input: 2048 × 2048 × 2048, fp16 inputs and output, fp32 accumulation; tiles listed below;
  `triton.testing.do_bench` (25 warmup, 200 ms rep).
- Raw: `bench/results/triton_smoke_20261117T024206Z.json`.

  | Kernel | Best tile (BM×BN×BK) | TFLOPS |
  |---|---|---|
  | Triton fp16 → fp32 upcast, `tl.dot(input_precision="ieee")` | 64×128×32 | **2.61** |
  | Triton fp16 `tl.dot` | 64×64×16 | 2.08 (0.68 at 64×64×32, 0.06 at 128×64×32) |
  | cuBLAS fp16 (`torch.matmul`) | — | 0.42 |
  | cuBLAS fp32 (E-2, n = 2048) | — | 2.72 |

- Correctness: vector add is bit-exact against torch. The matmul output equals fp32 cuBLAS
  rounded to fp16 (max |Δ| = 0). Against fp64, max |Δ| = 0.0626 for outputs up to |234|, which
  is within the fp16 rounding step. 28,239 of 4,194,304 elements differ from cuBLAS-fp16 by one
  fp16 rounding step. The committed test `tests/kernels/test_triton_smoke.py` checks every
  element against an fp64 reference with an explicit bound (½ ulp output rounding plus fp32
  accumulation error) for 3 shapes × 2 variants: `pytest tests/kernels -m gpu` → **6 passed**.
- Limitations: a square shape only; no autotuning beyond 6 hand-picked tiles; the decode shapes
  (M ≤ 32) are not measured for Triton yet (M3.5 / M4). This is a smoke kernel, not the
  engine's GEMM.

### E-5: Qwen3-0.6B fp32 forward pass matches HF transformers bit-for-bit; 50/50 greedy prompts exact
- Date: 2026-11-17. Commit: `81e3334` (clean tree).
- Hardware/software: as E-1–E-4. Reference: transformers 5.23.0, eager attention, fp32 weights
  and activations on the same GPU (`tests/golden/fixtures/qwen3-0.6b/meta.json`). Model revision
  `Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca`.
- Commands: `python scripts/make_golden.py --model-dir ~/models/qwen3-0.6b --out tests/golden/fixtures/qwen3-0.6b`
  (fixtures generated once), then `python -m pytest tests/golden -q -s`.
- Input: 50 prompts (30 raw text, 20 chat-templated with `enable_thinking=False`; 4–43 prompt
  tokens) × up to 32 greedy tokens (stopping at EOS). Logit comparison on the first 8 prompts:
  full vocabulary (151,936) at the last position, plus HF's top-32 tokens at every position.
- Raw result: `53 passed in 92.37s`. Logits max |Δ| = **0.000e+00** at the last position (full
  vocab) and for the top-32 at all positions. Greedy: **50/50 prompts identical**. This includes
  prompt 6, whose smallest HF top-1/top-2 margin is 0.0004 logits, and prompt 49 at 0.0039.
  Tokenizer + chat template: the ids and rendered text match HF on all 50.
  CPU unit tier (`pytest tests/unit`): 18 passed. A tiny random-init Qwen3 matches HF within
  atol 1e-5 on CPU, including chunked prefill in 4 different chunkings.
- Limitations: bit-exactness holds because our fp32 path issues the same cuBLAS calls as HF's
  eager path on the same GPU. It shows the math and operation order match. It does not show
  robustness to different kernels: that is the job of the fp16-storage tolerance tier
  (ADR-0003/0007) from M3.5 on. The prompts are short (≤ 43 tokens); long-context positions are
  covered only by the unit tests (up to position 40,000 in the RoPE test) and the M1 benchmark.
  Only 32 new tokens per prompt.

### E-6: M1 single-stream baseline — Ember 21.5 tok/s decode at 128-token context (27–33% of bandwidth ceiling); host-bound and noisy
- Date: 2026-11-17. Commit: `81e3334` (clean tree). Hardware/software as E-1–E-4.
- Model / precision: Qwen3-0.6B, fp32 weights + fp32 KV (ADR-0007), batch 1, greedy.
- Command: `python -m bench.decode_single` (defaults: prompt lengths 128 and 1024, 256 new
  tokens, EOS ignored, 5 repeats, warmup of 128 tokens).
- Input: synthetic prompts (uniform random token ids, seed 0).
- Raw: `bench/results/decode_single_20261117T033823Z.json`. Medians over 5 repeats [min–max of
  per-run decode tok/s]:

  | Engine | Prefill 128 tok | Prefill 1024 tok | Decode @128 ctx | Decode @1024 ctx |
  |---|---|---|---|---|
  | Ember (M1) | 70.0 ms | 797.3 ms | **21.5** [16.2–23.1] | 17.1 [16.7–18.1] |
  | HF transformers, eager | 104.5 ms | 982.0 ms | 15.9 [14.8–16.4] | 15.8 [15.1–17.0] |
  | HF transformers, sdpa | 116.2 ms | 1005.6 ms | 16.2 [12.0–18.7] | **19.3** [18.6–20.5] |

  Ember decode at the median as a fraction of measured bandwidth (bytes = 2.38 GB weights + fp32
  KV at mid-run context): **33% at 128 context, 27% at 1024**. The derived ceiling at batch 1
  with fp32 weights is ≈ 76 tok/s (DESIGN §1.2).
- Diagnosis (measured, not yet profiled precisely): the decode step is **host-bound**. The SM
  clock was sampled every 200 ms during each measurement, and the "GPU idle" throttle flag was
  set in 35% (128 ctx) and 94% (1024 ctx) of samples. The SM clock ranged 1155–1890 MHz. An
  earlier exploratory run (not recorded as evidence) saw 945–1890 MHz and 13.6–21.6 tok/s for
  the same command across 3 process launches.
- Where we lose: at 1024 context, HF sdpa (19.3) beats Ember (17.1). Our M1 attention
  materializes `repeat_interleave`d K/V (2× the KV bytes per layer, every step) and runs
  unfused matmul/softmax. sdpa avoids both.
- Limitations: unlocked clocks on a laptop GPU (locking needs admin rights, not done); large
  run-to-run spread, so differences under ~20% between engines are **not** significant here;
  synthetic prompts; batch 1 only; fp32 everywhere; HF decode time is derived as
  (total − separately-timed prefill), while Ember's is timed per step (each with a device sync).
  The two methods are not identical.
- **No claim** that Ember is faster than HF at decode. At 128 context the medians favour Ember,
  but the ranges overlap with HF sdpa, and at 1024 sdpa wins. Prefill medians favour Ember by
  19–40%, but that is not a claim worth making until the measurement is less noisy.

### E-7: Static batching reproduces single-sequence greedy output (fp32); serving API behaviour
- Date: 2026-11-17. Commit: `4b29532` (batching), tests re-run green at `fa4edeb`.
- Commands: `pytest tests/golden/test_batch_equivalence.py` (GPU, real weights);
  `pytest tests/unit tests/integration` (CPU, tiny random model; also in hosted CI).
- Raw: static batches of 8 and 25 reproduce **all 50** golden greedy sequences
  (`2 passed`). Unit and integration: `50 passed`. These cover batched prefill logits vs
  single (atol 1e-5), streaming == non-streaming text, seeded sampling reproducibility, stop
  strings spanning tokens, client disconnect → cancel, 429 at max concurrency, the `/metrics`
  series, sampler χ² (7 dof, p > 0.001) and repetition penalty == HF.
- Limitations: fp32 only. In fp32 the batched GEMM shapes did not flip any of the 1,600 greedy
  tokens here; that is an observation on this GPU/cuBLAS, not a guarantee (batch invariance is
  not promised by cuBLAS). Hosted CI: run 44027031568 (`a1a3579`) ran only `tests/unit`
  (41 passed); the integration tests were added to CI in the following commit.

### E-8: M2 serving baseline — Ember (static batching) vs vLLM vs llama.cpp on the same GPU and prompts
- Date: 2026-11-17. Commit: `6c4c499` (clean). GPU, driver and OS as E-1. Engines:
  - **Ember** M2: static batching, max batch 8, fp32 weights + fp32 KV, memory budget for
    KV + activations = free VRAM − 384 MiB = **529 MiB** at startup.
  - **vLLM 0.34.0** (torch 2.14.0+cu130): `--dtype float16 --max-model-len 1024
    --gpu-memory-utilization 0.75 --kv-cache-memory 1000000000`. It chose the TRITON_ATTN backend
    (its log: FlashAttention-2 needs compute capability ≥ 8) and used CUDA graphs (default).
    The defaults fail to start on this GPU: utilization 0.85 > 3.18 GiB free, and automatic KV
    sizing left 8 blocks after graph capture.
  - **llama.cpp** commit `d3c3e242c16b8cbf51400fad410cd69b22d64f35`, built with CUDA 12.4,
    sm_75: `llama-server -ngl 99 --parallel 8 --ctx-size 8192 --cont-batching --jinja` on an
    **f16** GGUF converted from the same checkpoint. (The f32 GGUF is 3.0 GB because GGUF stores
    the tied output matrix separately, and does not fit with a KV cache.)
- Command: `scripts/bench_compare.sh m2` (→ `scripts/bench_serving.sh` per engine →
  `python -m bench.loadgen`).
- Input: seeded synthetic workloads, identical on all engines. Verified from each server's
  `usage`: the same prompt token counts and exactly the requested output tokens on every
  engine (`ignore_eos`). **chat**: 32 requests, prompt median 120 tokens (39–460), output
  lognormal median ~128 (16–256), 4,811 output tokens in total. **long**: 32 requests, prompt
  median 520 tokens (469–569), 64 output tokens each. Chat template with
  `enable_thinking=false` on all engines. Rates: offline (all at t=0) and Poisson 0.25 / 0.5 /
  1 / 2 req/s. Temperature 0. All **960/960 requests succeeded** (0 errors, 0 HTTP 429).
- Raw: `bench/results/loadgen_{ember,vllm,llamacpp}-m2_*.json` (30 files, with per-request data
  and GPU clock samples). Excerpt (client-side; TTFT p50 / p99, TPOT p50 / p99 in ms; output
  tok/s over the run's wall time):

  | Engine | chat offline tok/s | chat @0.25: TTFT p50/p99 | chat @0.25: TPOT p50/p99 | chat @1: TTFT p99 | long @0.5: TTFT p50/p99 | long @0.5: TPOT p50/p99 |
  |---|---|---|---|---|---|---|
  | Ember M2 (fp32, static) | 47.0 | 4,762 / 25,141 | 50.7 / 79.2 | 82,958 | 9,564 / 17,545 | 55.5 / 63.2 |
  | vLLM 0.34 (fp16) | 73.1 | 578 / 1,488 | 202.2 / 217.6 | 2,129 | 6,125 / 23,265 | 484.0 / 549.0 |
  | llama.cpp (f16) | **116.0** | **133 / 330** | **41.0 / 79.5** | 2,005 | **102 / 343** | **18.2 / 29.8** |

- **Max request rate holding an SLO** (SLO defined in this entry and kept fixed for later
  milestones: p99 TTFT ≤ 2 s **and** p99 TPOT ≤ 100 ms; highest tested rate that meets it):

  | Engine | chat | long |
  |---|---|---|
  | Ember M2 | none ≥ 0.25 req/s (p99 TTFT 25 s at 0.25) | 0.25 req/s (p99 TTFT 7.4 s ✗) → **none** |
  | vLLM (fp16) | none (p99 TPOT ≥ 218 ms at every rate) | none |
  | llama.cpp (f16) | **0.5 req/s** (at 1.0, p99 TTFT 2.005 s ✗) | **≥ 2 req/s** (the highest rate tested) |

- Where Ember loses, and why (diagnosed from M0/M1 measurements, not yet profiled):
  1. **Head-of-line blocking.** Static batching makes new requests wait for the whole running
     batch, so TTFT is dominated by queueing even at 0.25 req/s. Continuous batching (M3)
     targets this.
  2. **fp32 weights and KV** (ADR-0007) double the bytes per decode step, and the 529 MiB
     budget for fp32 KV + activations caps the batch size (long prompts fit few per batch).
     fp16 KV (M3) and W16A32 weights (M3.5) target this.
  3. **Host-bound decode steps** (E-6): CUDA graphs come in M4.
- Where vLLM loses on this GPU: TPOT ≈ 200 ms at batch ≤ 8. That is consistent with E-3
  (cuBLAS fp16 GEMMs at small M run at ~7 GB/s on TU117), but not profiled. vLLM still beats
  Ember on offline throughput and TTFT thanks to continuous batching. This is **not**
  representative of vLLM on supported GPUs.
- llama.cpp's TTFT of ~100–140 ms for ~520-token prompts implies ≈ 4.6 TFLOPS effective in
  prefill (2 × ~0.44 B non-embedding params × 520 tokens / 0.1 s), about 75% of the nominal
  fp16 rate. That is plausible for its fp16 CUDA kernels, but not profiled.
- Limitations: precision differs (Ember fp32 vs the baselines in fp16), so this is a
  system-level comparison on this GPU, not a kernel comparison. vLLM in fp32 was not run (time).
  Synthetic prompts, not ShareGPT. 32 requests per point (p99 ≈ the worst request). One run per
  point, laptop GPU with unlocked clocks (sampled in each JSON). The machine was otherwise idle
  (no compile or install running), unlike an earlier discarded run. The SLO is an engineering
  choice for this report, not a standard.

### E-9: Paged KV + continuous batching reproduces the golden tokens — fp32 KV 50/50 exact (also under preemption); fp16 KV 49/50 with 1 tie exemption
- Date: 2026-11-17. Commit: `49380ed` (engine code identical to `db27182`). GPU, driver and OS as E-1.
- Command: `pytest tests/golden/test_paged_engine.py -q -s`
- Config: Qwen3-0.6B, fp32 weights and compute; ContinuousBatchEngine with `max_model_len=512`,
  `max_num_seqs=16`, `max_num_batched_tokens=1024`, block size 16. All 50 golden prompts are
  submitted at once, greedy, `ignore_eos`, `max_tokens` = fixture length (32).
- Input: the 50 frozen HF fixtures from E-5.
- Raw result (printed by the test):
  - fp32 KV, pool sized from VRAM: `fp32 KV: 50/50 exact, 0 preemptions`
  - fp32 KV, pool forced to 40 blocks: `fp32 KV: 50/50 exact, 7 preemptions`
  - fp16 KV: `fp16 KV: 49/50 exact`; exempt: `prompt 6: diff at step 0, HF top-2 margin 0.0004`.
    That is inside the ADR-0003 tie rule (margin < 0.05). The budget is frozen at 2 in
    `tests/golden/tolerances.toml`.
- Limitations:
  - "Exact under preemption" was measured on one workload with 7 preemptions; it is not
    guaranteed. A recompute prefill uses different GEMM shapes than step-by-step decode, and
    that can flip a near-tie. The test prints the reference margin if it ever does.
  - Only 32 generated tokens per prompt.

### E-10: M3 serving — continuous batching cuts chat p99 TTFT from 25 s to 0.52 s at 0.25 req/s and doubles offline throughput; no gain on long prompts (KV-capacity-bound). TPOT claim corrected in E-11
- Date: 2026-11-17. Engine code: `db27182`. The result JSONs after the first one show
  `git_dirty: true`; the only tracked change during the runs was `docs/STORIES.md` (prose).
  GPU, driver and OS as E-1. Machine otherwise idle (only file writes in an editor).
- Command: `ENGINES=ember scripts/bench_compare.sh m3`, then
  `EMBER_ARGS="--kv-dtype float32" ENGINES=ember scripts/bench_compare.sh m3-kv32`.
- Config: fp32 weights/compute; `--max-model-len 1024`, `max_num_seqs=32`,
  `max_num_batched_tokens=1024`, block size 16. KV pool sized at startup by a profiling run
  (worst-case prefill + full decode batch + sampling), whose measured peak was 252 MiB
  (277 MiB reserved with 10% margin):
  - fp16 KV: **143 blocks = 2,288 tokens (250 MiB)**;
  - fp32 KV: 71 blocks = 1,136 tokens (248 MiB).
- Input: identical to E-8 (same seeds, 32 requests per run, chat and long workloads, offline +
  Poisson 0.25/0.5/1/2 req/s, temperature 0, `ignore_eos`). 640/640 requests succeeded, 0 errors,
  0 HTTP 429.
- Raw: `bench/results/loadgen_ember-m3{,-kv32}_*.json`, server metric traces
  `bench/results/metrics_ember-m3{,-kv32}_*.tsv` (running / waiting / KV usage / cumulative
  preemptions every 0.5 s), capacity accounting `bench/results/capacity_m3_{chat,long}.json`.
- Result, fp16 KV (the default), M2 from E-8 for comparison. Client-side, ms; tok/s over the run's
  wall time; "running" = mean running sequences in the server trace; preemptions within the run:

  | Workload @ rate | M2 TTFT p50 / p99 | **M3 TTFT p50 / p99** | M2 TPOT p50 / p99 | **M3 TPOT p50 / p99** | M2 → M3 tok/s | M3 running / preemptions |
  |---|---|---|---|---|---|---|
  | chat offline | 40,261 / 98,384 | 14,408 / 37,034 | 52.6 / 65.3 | 77.2 / 128.8 | 47.0 → **89.8** | 5.7 / 10 |
  | chat @0.25 | 4,762 / 25,141 | **173 / 523** | 50.7 / 79.2 | 67.7 / 107.0 | 35.6 → 41.0 | 2.9 / 0 |
  | chat @0.5 | 24,770 / 62,109 | **202 / 519** | 58.4 / 103.9 | 85.4 / 96.1 | 38.4 → 72.8 | 5.0 / 1 |
  | chat @1 | 37,302 / 82,958 | 2,341 / 20,542 | 62.1 / 76.6 | 99.2 / 145.6 | 39.1 → 70.0 | 5.3 / 11 |
  | chat @2 | 45,839 / 95,985 | 13,167 / 34,932 | 62.8 / 70.0 | 105.7 / 259.4 | 39.3 → 70.5 | 5.7 / 16 |
  | long offline | 34,264 / 70,333 | 33,028 / 64,567 | 59.4 / 73.5 | 117.7 / 147.6 | 27.7 → 28.8 | 3.3 / 7 |
  | long @0.25 | 2,322 / 7,430 | 588 / 7,063 | 57.3 / 62.3 | 134.6 / 161.5 | 18.2 → 17.2 | 2.3 / 4 |
  | long @0.5 | 9,564 / 17,545 | 8,460 / 22,828 | 55.5 / 63.2 | 138.3 / 172.9 | 28.6 → 25.0 | 3.3 / 8 |
  | long @1 | 24,502 / 52,230 | 27,900 / 52,977 | 66.8 / 76.5 | 151.6 / 205.4 | 25.1 → 23.5 | 3.3 / 7 |
  | long @2 | 30,303 / 58,088 | 29,585 / 59,454 | 57.2 / 71.3 | 134.4 / 183.6 | 27.6 → 25.7 | 3.3 / 7 |

- **SLO** (E-8 definition: p99 TTFT ≤ 2 s and p99 TPOT ≤ 100 ms):
  - chat: **0.5 req/s passes** (519 ms / 96.1 ms). 0.25 req/s narrowly *fails* on TPOT p99
    (107.0 ms), so the result is not monotone in rate; treat the margin as noise-level. M2 passed
    none. llama.cpp (E-8) passes 0.5.
  - long: none (0.25 req/s: p99 TTFT 7.1 s), the same as M2.
- **fp32 KV** (half the pool, 1,136 tokens): worse than fp16 KV everywhere on chat, e.g. offline
  29.9 tok/s, TTFT p99 at 0.25 req/s 44.8 s, 15–23 preemptions per run. In an isolated microbench
  (same commit, same GPU) a decode step costs the same with fp16 and fp32 KV (8 rows at context
  400: 59.8 vs 56.9 ms), so the difference comes from capacity (more preemption and queueing),
  not from the dtype.
- **Capacity accounting** (`bench/capacity.py`, arithmetic over the benchmark's real request
  lengths, 250 MiB of KV):
  - chat: the M2 slab reserves 477 slots per request (prompt + max_tokens padded to the batch
    maximum, batches of 8). Paged uses 317.5 at completion and 241.6 averaged over the request's
    life. That is **2.0× less** reserved KV per request; internal fragmentation is **2.7%**.
    Sequences that fit in 250 MiB: 2 (M2 slab, fp32) → 9 (paged, time-averaged, fp16).
    Measured peak concurrently running: **13** (offline chat; M2's cap was 8).
  - long: 625.5 → 559.5 slots (1.1×); fragmentation 1.4%. Only ~4 long sequences fit at once
    in the pool (peak running 4 in every long run), so the scheduler cannot help much here.
- Limitations and observations:
  - **Ember still loses to llama.cpp** on latency (E-8: offline chat 116 tok/s, TTFT p99 at
    0.25 req/s 330 ms, long TTFT p50 ≈ 100 ms).
  - **TPOT got worse** (chat @0.25: p50 50.7 → 67.7 ms; long: 55–67 → 134–152 ms). Two causes
    consistent with the data, neither profiled yet:
    - more rows per decode step (the step is host-bound, E-6, and every row adds attention
      gather work);
    - a prefill shares its step with the running decodes, so every decoding sequence waits for
      it (an isolated 600-token prefill takes 380 ms). Chunked prefill (M5) and CUDA graphs
      plus a paged-attention kernel (M4) target these.
  - With `ignore_eos` and `max_tokens` = actual output length, the M2 slab wastes nothing on
    early stops. With real EOS behaviour, paging gains more than measured here.
  - nvidia-smi reported the idle-throttle reason in 20–95% of clock samples (most in the fp32 KV
    runs). That suggests GPU idle time inside steps (host overhead), but it has not been profiled.
  - Single run per configuration; no repeat variance.
- **Correction (2026-11-17, see E-11):**
  - The long-workload rows above did not reproduce. Two reruns of long @0.5 req/s gave TPOT p50
    80.1 and 97.2 ms and TTFT p99 7.3 and 6.9 s, against 138.3 ms and 22.8 s here.
  - The claim "TPOT got worse than M2" is **not established**. In isolation the paged decode
    step costs the same as M2's; the in-server step time varies by about ±25% over minutes,
    because the engine is host-bound.
  - The chat improvements (TTFT, throughput, capacity) are much larger than that noise, and
    stand.

### E-11: The M3 decode step is host-bound (GPU waits on Python launches); paged ≈ static step cost; prefill-in-step costs 17% of decode time on long prompts
- Date: 2026-11-17. Commits:
  - `3a5a635`: profiler (clean);
  - `5caca70`: engine with `EMBER_STEP_TRACE` (clean); the trace writes host timestamps only
    and adds no syncs.
- GPU, driver and OS as E-1.
- **(a) Isolated step profile.** `python -m bench.profile_step --iters 20`, raw
  `bench/results/profile_step_20261117T081551Z.json`.
  - Method: phases timed with syncs. Then an unsynchronized loop, as the engine runs it.
    GPU busy time is the sum of the profiler's raw kineto device records (one per
    kernel/memcpy), so nested ops are not double-counted.
  - Results: unsynced wall ms per step / GPU busy ms (busy %) / device ops per step.

    | Step | M3 paged (fp16 KV) | M2 static (fp32 slab) |
    |---|---|---|
    | decode 1 row, ctx 128 | 50.2 / 18.8 (37%) / 1,823 | 60.0 / 18.4 (31%) / 1,639 |
    | decode 1 row, ctx 400 | 58.8 / 20.2 (34%) / 1,823 | 52.8 / 19.5 (37%) / 1,639 |
    | decode 8 rows, ctx 128 | 67.7 / 34.4 (51%) / 1,890 | 59.1 / 39.8 (67%) / 1,706 |
    | decode 8 rows, ctx 400 | 69.1 / 53.2 (77%) / 1,890 | 78.8 / 70.9 (90%) / 1,706 |
    | decode 13 rows, ctx 400 | 102.3 / 68.7 (67%) / 1,947 | — |
    | prefill 520 alone | 349.5 / 345.3 (99%) / 1,879 | — |
    | decode 8×400 + prefill 520 | 383.5 / 376.7 (98%) / 2,368 | — |
    | decode 8×400 + prefill 128 | 137.1 / 128.7 (94%) / 2,536 | — |

    Building step inputs takes 0.7–3.8 ms; sampling plus `.tolist()` 0.5–2.3 ms. Clocks:
    SM median 1,605 MHz (min 405), idle-throttle reason in 32% of samples.
- **(b) In-server step traces.** `EMBER_STEP_TRACE=... scripts/bench_serving.sh ember m3-trace
  <rate>` with `WORKLOADS=long` @0.5 and `WORKLOADS=chat` @0.25, one fresh server each, 32
  requests, same E-8 workloads. Raw: `bench/results/steptrace_m3-trace_*.tsv` and
  `loadgen_m3-trace_*.json`.
  - The GPU wait (`.tolist()`) has a median of **0.1 ms**. The GPU finishes before Python
    finishes launching the step, so the whole step time is host time.
  - Pure decode steps: median **59 ms (long)** and **66 ms (chat)**, flat in rows from 1 to 7.
  - Steps containing a prefill: 39 of 871 (long, median 531 prefill tokens, **378 ms**) and 33
    of 1,878 (chat, median 119 tokens, 113 ms). Weighted by decoding rows, they are **17%** of
    decode-row time on long and **3%** on chat.
  - Client results of these runs: long @0.5 TTFT p50/p99 439/7,256 ms, TPOT p50/p99
    80.1/111.5 ms; chat @0.25 TTFT 165/516 ms, TPOT 69.3/99.0 ms.
- **(c) Same server, chat then long** (`m3-seq`: chat offline, chat @0.5, long offline,
  long @0.5; raw `steptrace_m3-seq.tsv`, `loadgen_m3-seq_*.json`):
  - long @0.5 TTFT 1,174/6,913 ms, TPOT 97.2/119.5 ms;
  - chat @0.5 TTFT p99 1,121 ms, TPOT p99 105.1 ms (E-10: 519 / 96.1);
  - median pure-decode step time over the server's life: 55–93 ms by segment, with no
    monotone drift.
- **Conclusions:**
  1. Decode is bound by kernel-launch and host overhead (~1,800–1,950 device ops per step,
     ~30 µs each), not by the GPU. That makes **CUDA graphs (M4) the main decode lever**.
     Fewer, fused kernels (paged attention, M4) come second.
  2. Paging did not make the step slower. It adds ~11–14% more device ops than M2, and is
     faster at 8 rows × ctx 400 because the gather replaces the slab's full-length attention.
  3. Prefill sharing a step with decodes costs 17% of decode time on long prompts. Chunked
     prefill (M5) bounds it.
  4. **Single serving runs are noisy at this scale.** Host speed varies, and near saturation
     queueing amplifies it. E-10's long rows are an outlier. Later serving claims need ≥3
     repeats.
- Limitations:
  - The "~30 µs per op" figure is wall ÷ ops, not a measured launch latency.
  - One more traced long run was made and discarded: its trace file was empty (64 KB buffer,
    killed server; fixed in `5caca70`).
  - The cause of the slow E-10 long runs is unknown.

### E-12: W16A32 (fp16-stored weights, fp32 math) halves weight memory at no accuracy cost; serving throughput 1.6–1.9× from the 5.8× larger KV pool, but each decode step is ~10–16 ms slower (Triton launch overhead)
- Date: 2026-11-17. GPU, driver and OS as E-1; torch 2.11.0+cu128, triton 3.6.0.
- Model / precision: Qwen3-0.6B. Weights stored in fp16 (cast from the bf16 checkpoint), every
  matmul in fp32 (`ember/kernels/w16a32.py`). KV in fp16 (as E-9/E-10).
- **(a) bf16 → fp16 storage is nearly exact.** Command:
  `python -m bench.fp16_exactness --model-dir ~/models/qwen3-0.6b` at `83b9574` (clean).
  Raw: `bench/results/fp16_exactness_20261117T094651Z.json`.
  - 751,632,384 elements, all bf16.
  - **120,378 (0.016%)** change when stored in fp16. All of them have |x| ≤ 7.6e-6 (fp16's
    subnormal range).
  - **0 values** above the fp16 maximum.
- **(b) Kernel sweep.** Command: `python -m bench.w16a32_gemm` at `ed9ffac` (clean). Raw:
  `bench/results/w16a32_gemm_20261117T090225Z.json`.
  - GPU time per call via `triton.testing.do_bench_cudagraph` (CUDA-graph replay, clocks kept
    up). SM clock median 1,890 MHz.
  - Results: µs per call, cuBLAS fp32 (fp32 weights) → W16A32 default config, and speed-up.

    | Linear (N×K) | M=1 | M=2 | M=4 | M=8 | M=16 | M=64 | M=520 |
    |---|---|---|---|---|---|---|---|
    | q_proj 2048×1024 | 49→31 (1.60×) | 1.11× | 0.97× | 0.91× | 0.81× | 0.73× | 0.93× |
    | gate/up 3072×1024 | 71→42 (1.71×) | 1.30× | 0.98× | 0.80× | 0.64× | 0.70× | 0.93× |
    | down 1024×3072 | 72→42 (1.74×) | 1.31× | 0.80× | 0.89× | 0.59× | 0.79× | 0.92× |
    | lm_head 151936×1024 | 3,346→1,780 (1.88×) | 1.32× | 1.01× | 1.04× | 0.79× | 0.65× | 0.64× |

    k/v and o_proj follow the same pattern (1.47–1.68× at M=1, 0.60–0.91× at M≥4).
  - **Host cost per call** (1,000 unsynced calls, 1×1024×1024): **58.4 µs** for W16A32 vs
    **26.3 µs** for F.linear.
  - Reading: W16A32 wins only where the work is pure weight streaming (M ≤ 2). For M ≥ 4 our
    tiles, or the dequantize-then-cuBLAS path, are 0.6–1.0× of cuBLAS on fp32 weights. The
    gain there is memory, not speed.
- **(c) Accuracy.** `pytest tests/golden/test_w16a32_golden.py` at `f90760b`, against the E-5
  HF fp32 fixtures:
  - max |Δlogit| = 6.7e-5 (last position, full vocabulary) and 2.2e-4 (top-32 at every
    position), with **0 top-1 changes**;
  - greedy **50/50** exact single-sequence; **49/50** in the serving configuration (paged
    engine, fp16 KV). The one exemption is prompt 6 at a 0.0004 margin, the same fp16-KV tie
    as E-9.
  - Frozen as `[qwen3-0_6b.w16a32]` in `tests/golden/tolerances.toml`.
- **(d) Memory.** Weights go from 2.2 GiB to **1.11 GiB**. With the same startup profiling, the
  KV pool grows from 143 blocks (2,288 tokens) to **836 blocks (13,376 tokens)**.
- **(e) Serving A/B, 3 interleaved repeats.** `scripts/bench_repeat.sh w16ab 3 inf 0.5 --
  "--weight-dtype float16" -- "--weight-dtype float32"` at `c8e92cd`. Every one of the 24 runs
  is `git_dirty: false` and 32/32 succeeded. Same E-8 workloads (chat, long), 32 requests,
  fresh server per run, configs alternated. Raw: `bench/results/loadgen_w16ab-c{1,2}-rep{1,2,3}_*.json`
  and `metrics_w16ab-*.tsv`. Values are median [min..max] over the 3 repeats; c1 = fp16
  weights, c2 = fp32 weights.

    | Workload | Metric | fp16 weights (W16A32) | fp32 weights |
    |---|---|---|---|
    | chat, offline | throughput tok/s | **135.1** [131.1..136.0] | 84.3 [83.6..88.8] |
    | | TTFT p99 ms | **3,689** [3,671..3,719] | 39,562 [38,364..40,519] |
    | | TPOT p50 ms | 165.8 [158.9..167.3] | 83.0 [80.7..84.5] |
    | | peak running / preemptions per run | 32 / 0 | 13–14 / 17–20 |
    | chat, 0.5 req/s | TTFT p99 ms | **515** [476..585] | 1,316 [872..1,744] |
    | | TPOT p50 ms | 87.0 [85.4..88.4] | **70.5** [69.3..73.2] |
    | | TPOT p99 ms | **99.7** [94.7..103.9] | 128.3 [124.7..132.0] |
    | long, offline | throughput tok/s | **68.5** [67.7..68.5] | 35.3 [35.1..37.4] |
    | | TTFT p99 ms | **23,330** [23,315..23,531] | 53,330 [51,091..54,425] |
    | | peak running | 24 | 4 |
    | long, 0.5 req/s | TTFT p99 ms | **1,231** [1,158..1,280] | 7,443 [7,347..8,326] |
    | | TPOT p50 ms | 91.5 [84.4..96.2] | **75.6** [75.5..78.1] |

  - Throughput is **1.6× (chat) and 1.9× (long)** with fp16 weights, and tail TTFT drops
    3–10×. Cause: the bigger pool runs 32 rather than 13 chat requests (24 rather than 4 long)
    at once, with no preemptions.
  - Offline TPOT doubles (166 vs 83 ms) because each step carries 2–6× more rows. That is the
    throughput/latency trade of a fuller batch, not a regression.
  - At 0.5 req/s, with similar batch sizes (peak 9–10 running), **TPOT p50 is 21–23% worse
    with fp16 weights**. The spreads do not overlap.
- **(f) Why the per-step cost rose.** `python -m bench.profile_step --weight-dtype {float16,float32}`
  at `490abf4` (clean). Raw: `bench/results/profile_step_20261117T094323Z.json` (fp16) and
  `..._094548Z.json` (fp32). Forward wall ms, fp16 vs fp32 weights:

    | Decode rows × ctx | 1×128 | 4×128 | 8×128 | 13×128 | 13×400 |
    |---|---|---|---|---|---|
    | forward ms, fp16 weights | 63.1 | 71.7 | 80.0 | 84.1 | 96.3 |
    | forward ms, fp32 weights | 53.4 | 61.9 | 71.3 | 69.8 | 81.2 |

  - Device ops per step are about the same (1,824 vs 1,823 at 1 row). The step is launch-bound
    (E-11), so the ~32 µs extra host cost per Triton call × 197 linears ≈ **6.3 ms** explains
    most of the +10 ms. The rest is consistent with the M ≥ 4 kernels being slower than cuBLAS
    (b).
  - The kernels' M=1 GPU-time advantage does not show: the GPU is idle most of a launch-bound
    step (idle-throttle in 50% of clock samples), so kernel time is not the bottleneck.
- **Decision:** keep fp16 weights as the serving default (`--weight-dtype float16`). Capacity
  dominates under load, and the per-token loss is a launch-overhead problem that CUDA graphs
  (M4) remove. `--weight-dtype float32` remains for latency-sensitive, low-concurrency use.
- Limitations:
  - One GPU, laptop clocks not locked.
  - The +6.3 ms estimate is microbenchmark launch cost × call count, not a trace of the server.
  - (c) was measured in the test run, not saved as a JSON.
  - 3 repeats bound the run-to-run spread but are not a statistical test.

### E-13: Qwen3.5-0.8B hybrid forward (Gated DeltaNet + gated attention) matches HF fp32 bit-for-bit; 50/50 greedy exact in fp32 and with fp16-stored weights
- Date: 2026-11-17. GPU, driver and OS as E-1; torch 2.11.0+cu128, transformers 5.23.0 (reference
  only).
- Model: `Qwen/Qwen3.5-0.8B@2fc06364715b967f1860aea9cf38778875588b17` (pinned in
  `scripts/download.sh`, SHA-256 verified). Text model only: 752,393,024 params. Skipped:
  vision tower (100.6 M) and MTP head (20.5 M). fp32 text weights take 2.80 GiB on the GPU.
- **(a) bf16 → fp16 storage.** `python -m bench.fp16_exactness --model-dir ~/models/qwen3.5-0.8b`
  at `5bbbe59` (clean). Raw: `bench/results/fp16_exactness_20261117T095502Z.json`.
  - Of the 751,894,528 elements Ember stores in fp16, **266,897 (0.035%)** change, all with
    |x| ≤ 7.6e-6. **0** overflow.
  - The checkpoint's own fp32 tensors (A_log, the DeltaNet norm) would change up to 1.12 in
    fp16. Ember keeps them in fp32.
  - Re-run on Qwen3-0.6B with the same split (`..._095450Z.json`): stored-in-fp16 subset
    120,378 of 751,566,848 changed, matching E-12(a).
- **(b) Tiny random model vs HF (CPU, fp32).** `pytest tests/unit/test_qwen3_5_tiny.py
  tests/unit/test_deltanet.py`, 20 tests.
  - Prefill logits (1, 5, 64 and 100 tokens) match HF to ≤ 1e-5. 100 tokens covers 2 DeltaNet
    chunks.
  - 20 steps of greedy decode match HF `generate`, both logits and tokens.
  - Chunked == recurrent == an independent textbook recurrence.
  - Split prompts equal one-shot to 1e-4; incremental causal conv is exact.
  - Lesson: HF `generate` infers an attention mask from `pad_token_id` when none is given. A
    pad id that occurs in the prompt silently masks tokens. Both the test and `make_golden.py`
    now pass an explicit all-ones mask.
- **(c) Golden fixtures.** `python scripts/make_golden.py --model-dir ~/models/qwen3.5-0.8b
  --out tests/golden/fixtures/qwen3.5-0.8b` at `fdd994c`.
  - Reference: HF `Qwen3_5ForCausalLM` in fp32, eager, same GPU, torch fallbacks for
    DeltaNet (no fla/causal_conv1d installed).
  - Stop tokens: [248046 `<|im_end|>`, 248044 `<|endoftext|>`]. The model ships no
    generation_config.
  - Same 50 prompts as E-5, 32 new tokens each. Smallest HF top-1/top-2 margin is 0.0020
    (prompt 36).
- **(d) Golden results.** `pytest tests/golden/test_qwen3_5_golden.py -s` at `0100ff9`; full gate 7/7 PASS (golden 118 passed). Tolerances frozen
  as `[qwen3_5-0_8b.*]`.

  | Precision | max \|Δlogit\| last pos., full vocab | max \|Δ\| top-32, all positions | top-1 changes | greedy 50 prompts |
  |---|---|---|---|---|
  | fp32 weights, fp32 compute | **0** | **0** | 0 | **50/50 exact** |
  | fp16-stored weights (W16A32) | 3.96e-5 | 8.11e-5 | 0 | **50/50 exact**, 0 tie exemptions |

  - fp32 is bit-identical to HF on the same GPU, including through the chunked (UT-transform)
    DeltaNet prefill and the recurrent decode. The reason: we mirror the reference's operation
    order and its prefill/decode split (ADR-0010).
  - Tokenizer + chat template (non-thinking): 50/50 identical to HF.
- Limitations:
  - Single-sequence reference path only. Batched serving (paged KV + state slots) is M3.5c.
  - The reference runs DeltaNet through HF's torch fallbacks. Bit-equality with the
    fla/causal_conv1d CUDA kernels is not claimed.
  - No performance numbers yet.
- Status: MEASURED.

### E-14: Serving Qwen3.5-0.8B (paged KV + DeltaNet state slots): 50/50 exact in the engine; vs Qwen3-0.6B, +9% chat and +20% long-prompt offline throughput from 2.1× the KV tokens; one unexplained engine failure in 6 runs
- Date: 2026-11-17/18. GPU, driver and OS as E-1. Code: `9c54124` (M3.5c), ADR-0010.
- **(a) Correctness.** `scripts/gate.sh` at `9c54124`'s tree: 7/7 PASS (unit 87, integration
  18, kernels 34, golden 121).
  - Tiny random model (CPU), `tests/unit/test_qwen3_5_paged.py`: mixed prefill+decode steps
    over scrambled blocks and slots, with pools pre-filled with garbage, equal the
    single-sequence path to 1e-5. The engine's greedy output equals the single-sequence output
    for 10 staggered requests: roomy pool, a tight KV pool (preempts), and 2 slots.
  - Scheduler property test (Hypothesis, 150 random workloads) now also runs with a slot pool
    and checks I4b after every step.
  - Real weights, `tests/golden/test_qwen3_5_paged_engine.py`. All 50 golden prompts are
    submitted at once, with `debug_checks` (I1, I4, I4b) after every step:

    | Config | Result |
    |---|---|
    | fp32 weights + fp32 KV, 200 blocks / 16 slots | **50/50 exact** vs HF, 0 exemptions |
    | fp32, 8 blocks (128 tokens) / 4 slots, max_model_len 96 | **50/50 exact**, **23 preemptions** (recompute + slot reuse) |
    | fp16-stored weights + fp16 KV (serving defaults), 200 / 16 | **50/50 exact**, 0 exemptions |

    Frozen as `[qwen3_5-0_8b.paged_fp32]` (0 exemptions) and `[...paged_w16a32_fp16kv]` (1).
- **(b) Memory plan at startup** (serving defaults: fp16 weights, fp16 KV, max_model_len 1024,
  max_num_seqs 32). Raw: `bench/results/server_hyb-c{1,2}-rep*.log`.

  | | Qwen3-0.6B | Qwen3.5-0.8B |
  |---|---|---|
  | activations reserved (profiled peak +10%) | 278 MiB | 446 MiB |
  | state slots | — | 32 × 19.3 MiB = **616 MiB** |
  | KV pool | 835 blocks = 1,461 MiB = **13,360 tokens** | 1,728 blocks = 324 MiB = **27,648 tokens** |
  | running-seq cap | 32 (max_num_seqs) | 32 (= slots) |

  The KV/token figures are 112 KiB (Qwen3, 28 layers) and 12 KiB (Qwen3.5, 6 attention
  layers). Qwen3.5's larger activation reserve comes from the profiled 32-row decode step,
  whose DeltaNet gather holds 32 slot states of one layer at a time.
- **(c) Serving A/B, 3 interleaved repeats.** `scripts/bench_repeat.sh hyb 3 inf 0.5 --
  "model=qwen3-0.6b" -- "model=qwen3.5-0.8b"` at `9c54124`. All 24 result files are
  `git_dirty: false`. Same E-8 workloads, 32 requests, fresh server per run. Raw:
  `bench/results/loadgen_hyb-c{1,2}-rep{1,2,3}_*.json`, `metrics_hyb-*.tsv`. Values are
  median [min..max] over successful runs. c1 = Qwen3-0.6B (3 runs), c2 = Qwen3.5-0.8B (**2
  runs**; see (e)).

  | Workload | Metric | Qwen3-0.6B | Qwen3.5-0.8B |
  |---|---|---|---|
  | chat, offline | throughput tok/s | 130.4 [123.9..138.5] | **142.5** [137.5..142.6] (3 runs) |
  | | TTFT p99 ms | **3,765** [3,618..3,807] | 4,729 [4,660..4,779] |
  | | TPOT p50 ms | 163.9 [162.2..178.1] | **153.7** [152.6..154.2] |
  | | peak running; peak KV use | 32; 0.52 | 32; 0.25 (slots 1.00) |
  | chat, 0.5 req/s | TTFT p99 ms | **493** [491..498] | 644 [615..672] |
  | | TPOT p50 ms | 77.8 [76.1..91.3] | 78.3 [77.7..78.9] |
  | long, offline | throughput tok/s | 68.3 [67.1..69.5] | **82.3** [80.5..84.2] |
  | | TTFT p99 ms | 23,514 [23,245..23,888] | **15,371** [15,365..15,378] |
  | | TPOT p50 ms | 271.9 [268.8..277.8] | 248.3 [239.0..257.6] |
  | | peak running; peak KV use; preemptions | 24; **1.00**; 1 per run | **32**; 0.67 (slots 1.00); 0 |
  | long, 0.5 req/s | TTFT p99 ms | **1,138** [1,133..1,148] | 1,272 [1,243..1,301] |
  | | TPOT p50 ms | 95.3 [82.9..102.1] | 95.5 [80.3..110.6] |

  - **Long prompts:** Qwen3 fills its KV pool (peak use 1.00) at 24 running sequences and
    preempts. Qwen3.5 runs all 32 at once with a third of its KV unused; its limit is the 32
    state slots. That is the +20% throughput and the 35% lower TTFT p99.
  - **Chat:** both models hit the 32-sequence cap, so capacity does not differ. Qwen3.5 decodes
    a little faster per step (TPOT p50 154 vs 164 ms) despite 0.75 B vs 0.6 B parameters. This
    is consistent with fewer attention layers reading less context per token. It was not
    profiled, so this is not a measured cause.
  - **Light load (0.5 req/s):** no capacity pressure, and TPOT is equal. Qwen3.5's TTFT is
    higher (chat p99 644 vs 493 ms). That is plausibly its one-sequence-at-a-time DeltaNet
    prefill (a Python loop over prompts, 18 layers), but it has not been profiled.
- **(d) Capacity at the same budget (arithmetic).** `python -m bench.hybrid_capacity
  --budget-mib 1024 --dense ~/models/qwen3-0.6b <c1 rep1 rinf> --hybrid ~/models/qwen3.5-0.8b
  <c2 rep1 rinf>`, per workload. Raw: `bench/results/hybrid_capacity_20261118T0028{45,48}Z.json`.
  These were computed on a tree with uncommitted server/loadgen changes; the capacity code is
  unchanged since `9c54124`. The script counts real per-request token counts, KV
  block-rounded at completion, with sizes taken from the configs.

  | Workload (mean tokens/seq) | Qwen3-0.6B MiB/seq → seqs in 1 GiB | Qwen3.5-0.8B MiB/seq (state share) → seqs |
  |---|---|---|
  | chat (309) | 34.7 → **29** | 23.0 (84%) → **44** |
  | long (583) | 64.8 → **15** | 26.2 (74%) → **39** |

  Break-even is about 200 tokens per sequence: 19.3 MiB of state ÷ (112 − 12) KiB/token.
  Shorter than that, a dense model fits more sequences; longer, the hybrid wins, increasingly
  so. At these lengths most of a Qwen3.5 sequence's memory is its fixed state, so **state
  slots are the binding resource**, as ADR-0010 predicted.
- **(e) Failure: Qwen3.5 repeat 3.** After its chat-offline run succeeded, the next run (chat
  0.5 req/s) failed. 6 requests got a first token, then all 32 ended `finish_reason=error`,
  as did every request of the two runs after it (`succeeded=0`). After a failure every step
  failed again, which is the signature of a sticky CUDA error (for example an illegal memory
  access), not of a Python exception. **The cause is unknown.** The server log was in `/tmp`
  and was lost to a WSL restart, and the client saw no message.
  - Not reproduced since: `CUDA_LAUNCH_BLOCKING=1` stress at full load (3,000 steps, 734
    finished requests, invariants checked every step) and light load (3,000 steps, 151
    requests), plus 3 more real chat 0.5 req/s server runs (96/96 ok).
  - Fix for diagnosis, not for the bug (`57c910d`): failed requests now carry the exception
    text, the bench writes it to the result JSON, and `bench_serving.sh` keeps the full server
    log when a step fails.
  - Open, listed under Pending runs. Until it is explained, Qwen3.5 serving is not claimed to be
    stable.
- Limitations:
  - Qwen3.5 has 2 successful repeats, not 3.
  - The DeltaNet serving path is the M3-style reference (gather/scatter of whole slot states,
    per-prompt Python loop). Kernels are M4.
  - Throughput comparisons are across different models (different sizes and tokenizers, the
    same words). This is a systems comparison, not a quality one.
- Status: MEASURED, with (e) OPEN.

### E-15: M4 decode kernels + CUDA graphs: Qwen3.5 decode step 69–96 ms → 14–26 ms; serving 2.8× chat and 1.5× long-prompt offline throughput, 5× lower light-load TPOT; light-load chat TTFT p99 got worse
- Date: 2026-11-18.
- Commits:
  - `fa835b4`: M4a paged decode attention.
  - `a38e86b`: M4b CUDA graphs.
  - `d538812`: M4c K-major W16A32 and fused DeltaNet decode.
  - `834f470`: bench harness, adding `src=` worktree configs.
  - "Before M4" means `0904dab` for profiles and `66d4600` for serving (the E-14 code, run from a
    git worktree).
- Hardware/software: as E-1 (GTX 1650 Ti 4 GiB, WSL2, torch 2.11.0+cu128, triton 3.6.0).
  Clocks not locked.
- Model / precision: Qwen3.5-0.8B (Qwen3-0.6B where noted), fp16 weights (W16A32), fp16 KV.
- **(a) Attention microbenchmark.**
  - Command: `python -m bench.paged_attention` at `fa835b4`.
  - Raw: `bench/results/paged_attention_20261118T041354Z.json`.
  - Setup: kernel vs the M3 gather path, per layer, over 1–13 rows and 128–1,000 tokens of
    context.
  - Results:
    - GPU time: **2.4–7.9× lower** with the kernel.
    - Host time: 150–380 µs vs 455–7,147 µs.
    - Launches: 3–4 vs 15–17.
    - Effective bandwidth: 15–101 GB/s.
- **(b) Decode step profiles.**
  - Command: `python -m bench.profile_step --model-dir <m> --kv-dtype float16 --weight-dtype
    float16 [--attention ...] [--cuda-graphs] [--deltanet ...]`, 20 iterations.
  - Wall time is unsynced host ms per step.
  - Raw: `bench/results/profile_step_20261118T<time>Z.json`. Every run was on a clean tree.

  Qwen3.5-0.8B, wall ms per step (rows × context tokens):

  | Config (commit, raw time) | 1×128 | 1×400 | 4×128 | 4×400 | 8×128 | 8×400 | 13×128 | 13×400 | prefill 520 |
  |---|---|---|---|---|---|---|---|---|---|
  | before M4 (`0904dab`, 034955) | 69.1 | 88.6 | 80.6 | 96.3 | 73.2 | 88.6 | 90.9 | 87.7 | 424.9 |
  | + kernel attention, no graphs (`fa835b4`, 041625) | 74.3 | 68.9 | 60.7 | 70.4 | 74.5 | 79.3 | 83.3 | 84.0 | 425.6 |
  | + CUDA graphs (`a38e86b`, 043722) | 15.7 | 15.7 | 32.8 | 33.0 | 55.9 | 56.1 | 74.9 | 75.9 | 424.3 |
  | + K-major matmul, reference DeltaNet (`d538812`, 060204) | 16.2 | 16.6 | 25.7 | 25.9 | 35.5 | 35.8 | 47.0 | 47.7 | 421.4 |
  | + fused DeltaNet = all of M4 (`d538812`, 055954) | **14.0** | **13.9** | **18.3** | **18.5** | **21.9** | **21.9** | **25.1** | **26.0** | 416.2 |

  - **GPU busy fraction:**
    - Before M4 the GPU was busy 32–87% of the step; with graphs, 91–98%.
    - The 141% at 1×128 in 055954 (and 108% in 060204) is a profiler artifact: graph-replayed
      kernel time is counted past the unsynced wall window. It is not a real number.
  - **Qwen3-0.6B:**
    - With graphs (`a38e86b`, 043932): 11.9 / 11.9 / 21.5 / 22.9 / 33.7 / 35.8 / 43.6 / 47.7.
    - All of M4 (`d538812`, 060413): **12.9 / 12.9 / 15.9 / 17.3 / 18.2 / 20.4 / 20.3 /
      24.1**; prefill 520 takes 354.6 ms.
    - The no-graph Qwen3 runs (044258 reference, 044552 kernel) had a noisy host: the
      reference ranged 96–158 ms per step, with the GPU as little as 34% busy. They are not
      used as a Qwen3 baseline.
- **(c) K-major W16A32 sweep.**
  - Command: `python -m bench.w16a32_kmajor`.
  - Raw: `bench/results/w16a32_kmajor_20261118T053253Z.json` (M = 1, 8) and `..054552Z.json`
    (the other M values).
  - What is measured: GPU time of all linears in one Qwen3.5 decode step (each shape × its uses
    per step), in ms.

  | M (rows) | row-major M3.5 kernel | best single K-major config | roofline |
  |---|---|---|---|
  | 1 | 9.86 | 11.45 (best per shape 9.76) | 8.35 |
  | 2 | 13.18 | 12.74 | 8.35 |
  | 4 | 21.32 | 14.28 | 8.35 |
  | 8 | 36.97 | **17.79** | 8.35 |
  | 12 | 45.25 | 16.35 | 8.35 |
  | 16 | 48.52 | 18.60 | 8.35 |
  | 24 | 66.04 | 24.96 | 10.94 |
  | 32 | 66.63 | **25.92** | 14.58 |

  `default_kmajor_config` encodes the per-M winners. At M ≤ 2 it picks a different config for
  the very wide lm_head (248,320 outputs), which tracks the best-per-shape figure at M = 1
  rather than the single-config one.
- **(d) Fused DeltaNet ablation.**
  - Source: rows 4 and 5 of the (b) table, same commit, `--deltanet reference` vs `kernel`.
  - Wall ms per step:
    - 8 rows: 35.5 → 21.9.
    - 13 rows: 47.0 → 25.1.
    - 1 row: 16.2 → 14.0.
- **(e) Serving A/B.**
  - Command, at `834f470`: `scripts/bench_repeat.sh m4ab 3 inf 0.5 -- "model=qwen3.5-0.8b
    src=$HOME/ember-m35" -- "model=qwen3.5-0.8b"`.
  - Configs: c1 = pre-M4 (`66d4600`, from a worktree); c2 = M4.
  - Both used default flags (`--max-batch-size 8 --max-model-len 1024`), 32 requests per run,
    interleaved c1 c2 c1 c2 ...
  - **All 24 runs: 32/32 requests succeeded.**
  - Raw: `bench/results/loadgen_m4ab-c{1,2}-rep{1,2,3}_*.json`, `metrics_m4ab-*.tsv`,
    `server_m4ab-*.log`.
  - Values are median [min..max] of 3 runs.

  | Workload | Metric | before M4 | M4 |
  |---|---|---|---|
  | chat, offline | throughput tok/s | 131.3 [125.5..134.8] | **372.8** [334.2..373.2] (2.8×) |
  | | TTFT p99 ms | 4,954 | **4,051** |
  | | TPOT p50 ms | 160.2 | **52.2** |
  | chat, 0.5 req/s | TTFT p50 ms | 299.5 | **223.0** |
  | | TTFT p99 ms | **694.0** [667.8..726.5] | 1,001.7 [776.3..1,939.3] |
  | | TPOT p50 ms | 111.5 [103.1..113.6] | **19.7** [18.5..21.5] |
  | | TPOT p99 ms | 126.4 | **40.1** [26.2..73.0] |
  | long, offline | throughput tok/s | 82.0 [81.6..82.6] | **125.5** [123.2..127.1] (1.53×) |
  | | TTFT p99 ms | 15,478 | **13,375** |
  | | TPOT p50 ms | 245.2 | **141.0** |
  | | peak KV use; preemptions per run | **0.67; 0/0/0** | 1.00; 1/0/1 |
  | long, 0.5 req/s | TTFT p50 / p99 ms | 501.8 / 1,309.8 | 443.0 / 1,327.6 |
  | | TPOT p50 ms | 114.6 | **21.3** |
  | | TPOT p99 ms | 140.8 [136.9..155.8] | **44.8** [44.2..72.2] |

  - **Memory cost of M4.**
    - KV pool, from the server logs: before M4, 1,728 KV blocks (27,648 tokens). With M4,
      **1,157 blocks (18,512 tokens), 33% fewer**.
    - Why it shrank: the CUDA graph pool (92 MiB, measured at startup) and the scratch block
      and slot come out of the KV budget.
    - Effect on long prompts: M4 now fills its KV pool (peak 1.00) and preempted in 2 of 3
      runs. Before M4 the pool peaked at 0.67.
    - M4 still gets 1.53× the long-prompt throughput, but KV capacity is now the long-prompt
      limit.
  - **Regression: chat TTFT p99 at 0.5 req/s.** Per-request TTFTs show a burst of slow
    requests, not a general shift:
    - In M4 rep 1, four requests (the 5th, 6th, 10th and 11th) waited 1.25–1.48 s, which made
      that run's p99 1,939 ms.
    - Reps 2 and 3 had p99 1,002 and 776 ms. That is still above every pre-M4 run (668–726 ms).
    - The median TTFT improved.
    - **The cause is not identified.** Two unmeasured candidates: steps that mix a prompt with
      decode rows are not graphed, and the prompt path now converts each K-major weight back to
      fp32 on every step (M > 32). Listed under Pending runs.
  - **E-14(e) update.**
    - 24 more Qwen3.5 serving runs, 12 of them on the E-14 code, had no engine failure.
    - The c1 runs also give 3 clean repeats of the pre-M4 Qwen3.5 numbers.
    - E-14(e) stays open.
- **Correctness at `d538812`.** The golden suite passed 121 tests:
  - Qwen3 fp32: 50/50, both with a roomy pool and a tight one (7 preemptions).
  - Qwen3 fp16 KV: 49/50, the same exempted tie as before M4.
  - Qwen3.5 fp32: 50/50 roomy, and tight with 23 preemptions.
  - W16A32 + fp16 KV: 50/50.
  - Unit and kernel tests: 222 passed.
- Limitations:
  - (c) ran at `a38e86b` with the K-major kernel not yet committed (`git_dirty: true`). The
    kernel later committed in `d538812` is the one measured. The (b) profiles and (e) serving
    runs are on clean commits.
  - Profile wall times are unsynced host times over 20 iterations. Busy fractions over 100% are
    artifacts (see b).
  - The graph pool size (92 MiB for Qwen3.5) comes from the c2 server log, with 8 running rows
    and 32 state slots. Other configs give other sizes.
  - Prefill is unchanged by M4: prefill 520 stays at about 416–425 ms throughout.
- Status: MEASURED. The light-load chat TTFT p99 regression is explained and fixed in E-16.

### E-16: The E-15 light-load TTFT tail was mid-serving Triton JIT compiles of the attention kernel; fixed, cold-start chat TTFT p99 1,435 → 775 ms
- Date: 2026-11-18.
- Commits:
  - `455bc8b`: M4 as in E-15, used for the diagnosis.
  - `e9cb081`: the fix (partition count no longer a compile-time constant).
  - `005a00e`: harness option `FRESH_TRITON_CACHE=1`.
- Hardware/software, model: as E-15 (Qwen3.5-0.8B, fp16 weights and KV).
- **(a) Diagnosis: step trace.**
  - Command: `EMBER_STEP_TRACE=<file> EMBER_MODEL=qwen3.5-0.8b WORKLOADS=chat
    scripts/bench_serving.sh ember ttft-{cold,warm} inf 0.5` at `455bc8b`.
  - Two servers in a row shared one private Triton cache directory: the first started with
    it empty, the second with it filled by the first.
  - Raw: `bench/results/steptrace_ttft-{cold,warm}.tsv` and `loadgen_ttft-*`.
  - TTFT p99 at 0.5 req/s: 1,339 ms (cold) and 1,316 ms (warm). The tail is there with a
    warm cache too.
  - In the trace, non-graphed steps with 1–3 decode rows plus a small prompt took **0.9–1.3 s
    of host launch time**, with ~0.1 ms of GPU wait. Similar pure-prompt steps took 0.1–0.3 s.
    Examples from the warm run: `rows=2 pf=158 launch=1305 ms`, `rows=2 pf=87 launch=1288
    ms`, `rows=1 pf=92 launch=1148 ms`.
  - Host time with an idle GPU in an otherwise normal step points at compilation.
- **(b) Cause.**
  - `_paged_decode_kernel` took the partition count as `tl.constexpr`, so Triton compiles one
    variant per distinct value. The merge kernel did the same.
  - CUDA-graphed steps use fixed table widths, so they only ever see a few values. Eager steps
    (any step that includes a prompt) see a new block-table width and row count almost every
    step, so new values keep appearing as contexts grow.
  - Microbenchmark, first call per shape (Qwen3.5 attention shapes): 966–1,243 ms when the
    variant had never been compiled, 7.5–14 ms when it came from the disk cache, 0.2–0.5 ms
    after that.
  - The old kernel had 56 compiled variants after a 4×22-shape sweep, and 60 after new shapes
    (that is the new regression test failing on the old code).
- **(c) Fix (`e9cb081`).**
  - The partition count is now the grid's 3rd dimension (`tl.num_programs(2)`), with only a
    `SPLIT` bool compiled in.
  - The merge kernel takes it at run time, with `PP = max(16, next_pow2)` compiled in.
  - The table stride and partition length are marked `do_not_specialize`.
  - Result: **4 variants over 256 shapes**.
  - Kernel GPU time vs E-15a: 0.93–1.01× on all 18 shapes. Raw:
    `bench/results/paged_attention_20261118T070125Z.json`, measured on an uncommitted tree
    (`git_dirty: true`) holding exactly the kernel committed in `e9cb081`.
  - Test: `test_compiled_variants_do_not_grow_with_context_or_rows`.
  - Gate at `005a00e`: all checks passed, golden 121 passed.
- **(d) Serving A/B, each server starting with an empty Triton cache (like a fresh deployment).**
  - Command: `FRESH_TRITON_CACHE=1 scripts/bench_repeat.sh coldjit 3 0.5 -- "model=qwen3.5-0.8b
    src=$HOME/ember-m4pre" -- "model=qwen3.5-0.8b"` at `005a00e`.
  - c1 = before the fix (`455bc8b` worktree), c2 = the fix.
  - All 12 runs: 32/32 succeeded.
  - Raw: `bench/results/loadgen_coldjit-*`.
  - Values are median [min..max] of 3 runs.

  | Workload (0.5 req/s) | Metric | before fix | fix |
  |---|---|---|---|
  | chat | TTFT p50 ms | 567.7 [567.0..878.5] | **158.9** [158.2..185.5] |
  | | TTFT p99 ms | 1,434.8 [1,321.5..1,687.3] | **774.6** [762.5..776.4] |
  | | TPOT p50 / p99 ms | 24.2 / 51.5 | **17.9 / 25.2** |
  | long | TTFT p50 ms | 438.0 | 436.6 |
  | | TTFT p99 ms | 1,736.5 [1,597.0..1,813.7] | **1,346.2** [1,338.3..1,352.7] |
  | | TPOT p50 ms | 22.5 | 20.9 |

- **(e) Same A/B with the shared, already-warm `~/.triton` cache.**
  - Command: `scripts/bench_repeat.sh jitfix 3 inf 0.5 -- ...` at `e9cb081`.
  - Raw: `bench/results/loadgen_jitfix-*`.
  - The two versions are **indistinguishable**:
    - chat 0.5 TTFT p99: 714–757 ms (before) vs 706–774 ms (fix);
    - chat offline throughput: 377–381 vs 372–379 tok/s;
    - long offline: 128–131 vs 127–129 tok/s.
  - By then earlier runs had compiled most variants into the disk cache, which hides the
    problem. That is why (d) needed the harness option.
- **What E-15(e) was.** A mix of first-time compiles (~1 s each; M4 rep 1's burst) and
  disk-cache loads (8–14 ms each, many per run; reps 2–3).
- **Against pre-M4 (cross-session, so indicative only).**
  - Light-load chat TTFT p99 is now 762–776 ms (cold) or 706–774 ms (warm), vs 668–727 ms for
    the pre-M4 code in E-15(e). That is roughly parity, maybe ~10% above.
  - Long-prompt TTFT p99 is 1,338–1,353 vs 1,310 ms.
  - A same-session A/B against pre-M4 was not rerun.
- Limitations:
  - The other Triton kernels (W16A32, DeltaNet) were not audited the same way. Their
    constexprs depend on M buckets and model shapes, which are bounded, and the trace showed
    no other slow steps. A per-kernel variant count after a serving run would confirm it.
  - Startup (graph capture) with an empty cache takes longer. Startup time was not measured.
- Status: MEASURED; E-15 TTFT regression RESOLVED.

### E-17: Audit of every Triton kernel for mid-serving compiles; one left (index dtype), fixed
- Date: 2026-11-19. Model and hardware as E-16.
- Method: start the server with an empty, kept `TRITON_CACHE_DIR`, record when `/health` first
  succeeds, run chat and long at inf, 0.5 and 2 req/s (32 requests each, all succeeded), then
  count compiled variants per kernel before and after ready (`bench/triton_variants.py`).
  Raw: `bench/results/loadgen_jitaudit*`.
- **Before (`1a374dc`):**

  | Kernel | at startup | during serving |
  |---|---|---|
  | `_w16a32_kmajor_kernel` | 44 | 0 |
  | `_paged_decode_kernel` | 3 | **1** (2.9 s after ready: the first offline chat batch) |
  | `_merge_kernel` | 2 | 0 |
  | `_gdn_decode_kernel` | 1 | 0 |

- **Cause.** Comparing the variants' compiled signatures: the eager path built block tables
  and context lengths as **int32**, the CUDA-graph buffer holds them as **int64**, and Triton
  compiles one variant per pointer dtype. So paged attention had 2 dtypes × split on/off = 4
  variants. Warmup compiled 3; the 4th (int32, split) waited for the first real eager step
  with a long enough context.
- **Fix.** One dtype on both paths (`ember.kv.paged.DECODE_INDEX_DTYPE = int64`).
  Test: `test_eager_decode_indices_use_the_graph_dtype`.
- **After (working tree with the fix, committed with this entry):** paged attention 2 variants,
  all kernels **0 compiled during serving**. Serving numbers match the before run within
  run-to-run noise (one run each, e.g. chat 0.5 req/s TTFT p99 688 vs 763 ms, long 1,345 vs
  1,333 ms); this audit counts compiles, it is not a latency A/B.
- **Other kernels are bounded.** W16A32 (44 variants) compiles in tile sizes, model dims, M
  buckets and the split-K count, all fixed by the model; DeltaNet only in model dims. Triton
  also specializes plain integer arguments (`== 1`, divisible by 16), which multiplies by at
  most a small constant.
- **Gate.** All checks pass except one golden test, `test_greedy_serving_config`, which fails
  with a negative KV-block budget ("only -45 KV blocks fit") **identically on `1a374dc`
  without this change**. It passes alone. Cause: the budget comes from free GPU memory, which
  memory held by earlier golden tests in the same process and other Windows GPU apps reduce.
  Not fixed here.
- Status: MEASURED; no mid-serving compiles remain in the measured workloads. The golden
  failure is fixed in E-18.

### E-18: Golden tests failed on a too-small auto-sized KV pool; engine budget fixed, exactness tests use a fixed pool
- Date: 2026-11-19. Same failure on `1a374dc` and `e797567` (E-17).
- **Symptom.** In the full golden suite, an exactness test built an engine whose KV pool came
  out at -45 or 0 blocks (a 512-token sequence needs 33) and raised. Which test failed varied
  between runs (`test_greedy_serving_config`, then `test_paged_engine_fp16_kv_within_tie_budget`).
  Each passes alone.
- **What was measured** (a probe fixture printing GPU memory when the failing test started):
  PyTorch had **2,432–2,560 MiB reserved but only 1,145–1,202 MiB allocated**; `mem_get_info`
  reported 487–693 MiB free. Deleting an engine frees its memory (checked: allocated returns
  to within 8 MiB; `gc.collect()` frees nothing more), so this is not a leak. It is PyTorch's
  caching allocator keeping freed blocks from earlier tests.
- **Two causes.**
  1. The engines' default budget is `mem_get_info().free − 384 MiB`. `mem_get_info` counts
     PyTorch's own cached-but-unused blocks as used, so ~1.3 GB of leftovers vanished from the
     budget. Fix: `torch.cuda.empty_cache()` before measuring, in both engines. Test:
     `tests/kernels/test_memory_budget.py` (fails on the old code for both engines).
  2. Even with (1), the fp32 model (~2.4 GB of weights) on a 4 GB card shared with the Windows
     desktop leaves a budget near zero, and what other apps hold varies from run to run. These
     tests check exact output, not sizing. Fix: they use a fixed pool of 64 blocks
     (`GOLDEN_POOL_BLOCKS`; the 16 longest cases need 60 at once, so nothing is preempted).
     Auto-sizing keeps its own test (`pool-from-vram`).
- **No effect on the server.** A Qwen3.5-0.8B server's pool at startup is the same with and
  without (1): 1,157 blocks (18,512 tokens), 32 state slots. Earlier benchmark numbers stand.
- **Gate:** all checks pass, golden included.
- Status: FIXED.

### E-19: Where Qwen3.5 prefill time goes; prefill matmuls on Triton tiles (long-prompt TTFT −10%, throughput +8%); a first DeltaNet prefill kernel was 4× slower
- Date: 2026-11-19. Model and hardware as E-15 (Qwen3.5-0.8B, fp16 weights and KV, GTX 1650).
- **(a) Profile of one prefill step by component.** Every model-level function wrapped with a
  synchronize before and after (prefill is GPU-bound, so this attributes GPU time; the syncs
  add some overhead, so totals are ~20% above clean timings). Script kept in the session, not
  committed; the clean numbers below are what to cite.

  | Prompt | linear projections | MLP | DeltaNet chunked rule | attention | rest |
  |---|---|---|---|---|---|
  | 128 | 23% | 17% | 28% | 3% | 29% (norms, conv, RoPE, glue) |
  | 520 | 28% | 28% | 23% | 3% | 18% |
  | 1,000 | 29% | 27% | 24% | 6% | 14% |

  - **Attention is 3–6% of prefill.** A flash-prefill attention kernel, first on the M4 plan,
    would save at most that. It is dropped from M4.
  - Matmuls are ~55%. Roofline for a 520-token prompt: ~516 M body parameters × 2 × 520 ≈
    537 GFLOP, ≥ 207 ms at the measured 2.6 TFLOPS fp32 peak (E-4); they took ~285 ms, i.e.
    already ~73% of peak. The visible waste was the "dequant" path (M3.5, E-12) for M > 32:
    convert each fp16 weight to fp32 in slices on every call, then cuBLAS fp32.
  - The PyTorch chunked DeltaNet rule: ~30 GFLOP of real work per 520-token prompt (≈ 10–15
    ms at peak) took ~95 ms over 18 layers, in **133 GPU ops per layer** (copies/transposes,
    two batched triangular solves, small matmuls).
- **(b) Matmul tiles for prefill sizes.** `python -m bench.w16a32_prefill` at `c1e7182`: every
  linear of a Qwen3.5 prefill step, 24 K-major `kdot` tiles vs dequant, scored by the step
  total. Raw: `bench/results/w16a32_prefill_20261119T052041Z.json`.

  | M (prompt tokens) | dequant + cuBLAS, ms/step | best tile | ms/step | speedup |
  |---|---|---|---|---|
  | 48 | 52.5 | 32×64×16 | 42.1 | 1.25× |
  | 64 | 50.4 | 64×64×32 | 30.8 | 1.64× |
  | 128 | 65.9 | 128×64×32 (64×128×32: 54.6) | 54.1 | 1.22× |
  | 256 | 130.3 | 64×128×32 | 97.9 | 1.33× |
  | 520 | 279.7 | 64×128×32 | 227.3 | 1.23× |
  | 1,024 | 465.1 | 128×128×16 (64×128×32: 393.2) | 381.1 | 1.22× |

  - Rule now in `default_kmajor_config`: M ≤ 48 → 32×64×16, ≤ 64 → 64×64×32, else
    64×128×32, split-K off. The vocab-wide `lm_head` keeps dequant above 32 rows (at prefill
    it only sees the last tokens, so that path was not measured).
  - These tiles run at ~2.4 TFLOPS on the MLP shapes, close to the fp32 peak.
  - Whole prefill forward, same process, new tiles vs dequant (median of 9):
    64 tokens 99.3 → 93.0 ms (1.07×), 128: 115.0 → 103.4 (1.11×), 256: 200.3 → 168.5
    (1.19×), 520: 414.8 → 366.6 (1.13×), 1,000: 674.3 → 650.9 (1.04×). The gain at 1,000 is
    smaller than the matmul sweep predicts; 128×128×16 and 64×128×32 were within ±2% of each
    other there, and the gap was not investigated.
  - Tests: four prefill shapes added to `test_kmajor_matches_fp64` (one per tile bracket,
    ragged sizes included).
- **(c) Serving A/B.** `EMBER_MODEL=qwen3.5-0.8b scripts/bench_repeat.sh pftiles 3 inf 0.5 --
  "model=qwen3.5-0.8b src=$HOME/ember-base" -- "model=qwen3.5-0.8b"` at `c1e7182`; c1 = `813e918`
  (main before this change), c2 = this change. Raw: `bench/results/loadgen_pftiles-*`.
  Median [min..max] of 3.

  | Workload | Metric | before (dequant) | Triton tiles |
  |---|---|---|---|
  | long, offline | output tok/s | 126.7 [116.3..127.2] | **137.3** [136.8..138.0] |
  | | TTFT p50 ms | 6,678 [6,648..7,284] | **6,007** [5,992..6,036] |
  | | TTFT p99 ms | 13,490 [13,412..14,528] | **12,208** [12,164..12,242] |
  | long, 0.5 req/s | TTFT p50 ms | 448.2 [447.6..474.7] | **397.4** [395.4..441.0] |
  | | TTFT p99 ms | 1,414.6 [1,354.8..1,416.3] | **1,270.9** [1,208.7..1,329.7] |
  | chat, offline | output tok/s | 362.1 [295.6..367.1] | 378.8 [342.9..379.0] |
  | | TTFT p50 ms | 2,418 [2,148..3,709] | 2,108 [2,058..2,538] |
  | chat, 0.5 req/s | TTFT p50 ms | 206.6 [171.3..330.6] | 170.3 [161.5..192.9] |
  | | TTFT p99 ms | 641.0 [579.5..760.6] | 701.8 [545.8..721.9] |
  | | TPOT p50 ms | 19.0 [18.4..23.1] | 18.9 [18.3..19.0] |

  - Long prompts: ~8% more throughput and ~10% lower TTFT at both rates, ranges not
    overlapping. Chat: offline throughput +5% and TTFT p50 lower, but the ranges overlap
    (chat prompts are short, so prefill matmuls are a smaller share). Chat TTFT p99 at 0.5
    req/s: no difference within noise. Decode (TPOT) unchanged, as expected (M ≤ 32 untouched).
  - Baseline repeat 2 was slow on every workload (system noise; it is the min of most c1
    ranges). In that run one long-prompt request failed on the client with `ReadError('')`
    (connection dropped; status 0; nothing in the server log; every other request of the run
    succeeded). This is **not** the E-14(e) signature (a sticky CUDA error that failed all later
    requests), and it was on the baseline code. Not investigated further.
- **(d) Negative result: a first Triton chunked-DeltaNet prefill kernel was 4× slower than
  PyTorch.** Two kernels (per-chunk prep with the 64×64 triangular inverse in registers; a
  sequential scan with the state in registers) matched the chunked reference and the
  token-by-token recurrence (21 tests, rtol 1e-4), and compiled nothing for new prompt
  lengths. But at T = 520 one layer took 17.2 ms vs 4.4 ms for the reference (T = 16: 2.1 vs
  1.6 ms).
  - Cause, from the compiled kernels: fp32 `tl.dot` on Turing (no tensor-core path for fp32)
    holds whole operand tiles in registers. Both kernels **spilled 400–1,730 registers** (prep:
    64 regs, 1,730 spills at 4 warps; scan: 255 regs, 428 spills at its best config). The first
    prep version also needed 96 KB of shared memory (TU117 has 64 KB) until the head dim was
    streamed in 32-wide slices.
  - Replacing the 63-step forward substitution with the product form of the inverse,
    (I+N)⁻¹ = (I−N)(I+N²)(I+N⁴)…, made prep slower (6.7 → 13.3 ms): more dots, more spills.
  - Ceiling if fixed: ~1.6 GFLOP per layer at T = 520; a kernel at 2× the reference would save
    ~40 ms per 520-token prompt (~10%). Not wired in; the code is kept on branch
    `wip/deltanet-prefill-kernel` for a spill-free redesign (state in shared memory, smaller
    operand slices).
- **Gate at this commit:** all checks pass (see commit).
- Status: MEASURED.

### E-20: Ember (M4) vs llama.cpp on the E-8 workloads: 3.4× the offline throughput and the SLO held at every tested rate; llama.cpp still has 2–2.5× lower light-load TTFT
- Date: 2026-11-19. Ember at `76bd231` (clean: M4 + E-19 prefill tiles), Qwen3-0.6B, fp16-stored
  weights (fp32 math, W16A32), fp16 KV, serving defaults (`--max-batch-size 8 --max-model-len
  1024`, up to 32 running sequences). llama.cpp: the same build as E-8 (`d3c3e24`, CUDA 12.4,
  sm_75), same command (`--parallel 8 --ctx-size 8192 --cont-batching`, f16 GGUF). GPU, driver,
  OS as E-1. Machine otherwise idle.
- Command: `ENGINES='ember llamacpp' scripts/bench_compare.sh m4p` (rates inf, 0.25, 0.5, 1, 2).
  Workloads identical to E-8 (same seeds; chat: prompt median 120, output median ~128; long:
  prompt median 520, 64 output tokens). All **640/640 requests succeeded**. One run per point.
  Raw: `bench/results/loadgen_{ember,llamacpp}-m4p_*.json`.

  | Workload @ rate | Ember tok/s | llama.cpp tok/s | Ember TTFT p50 / p99 ms | llama.cpp TTFT p50 / p99 ms | Ember TPOT p50 / p99 ms | llama.cpp TPOT p50 / p99 ms |
  |---|---|---|---|---|---|---|
  | chat offline | **466.4** | 135.4 | **1,859 / 2,799** | 12,286 / 31,464 | **39.0 / 75.4** | 46.2 / 80.7 |
  | chat @0.25 | 46.3 | 44.3 | 189 / 664 | **97 / 279** | **14.7 / 21.2** | 28.2 / 56.4 |
  | chat @0.5 | 89.4 | 81.5 | 129 / 619 | **90 / 248** | **16.5 / 22.3** | 40.3 / 51.8 |
  | chat @1 | 164.0 | 138.5 | 119 / **421** | 122 / 1,937 | **18.9 / 23.7** | 40.7 / 58.8 |
  | chat @2 | **269.9** | 182.8 | **143 / 432** | 1,520 / 5,923 | **26.1 / 33.0** | 34.6 / 39.7 |
  | long offline | **139.1** | 40.6 | **5,202 / 13,010** | 21,798 / 47,657 | 118.3 / **149.7** | 113.2 / 190.2 |
  | long @0.25 | 19.7 | 19.7 | 358 / 1,072 | **157 / 473** | **14.8 / 28.7** | 17.5 / 44.3 |
  | long @0.5 | 38.9 | 38.8 | 337 / 1,011 | **135 / 375** | **18.6 / 35.3** | 22.2 / 39.9 |
  | long @1 | 74.6 | 72.3 | 341 / 936 | **109 / 306** | **26.4** / 58.1 | 27.2 / **53.8** |
  | long @2 | 129.3 | 126.4 | 488 / 1,319 | **158** / 1,374 | 56.0 / 91.0 | **43.7 / 53.9** |

- **SLO** (E-8 definition, unchanged: p99 TTFT ≤ 2 s and p99 TPOT ≤ 100 ms; highest tested rate
  that meets it):

  | Engine | chat | long |
  |---|---|---|
  | Ember M2 (E-8) | none | none |
  | Ember M3 (E-10) | 0.5 req/s | none |
  | **Ember M4 (this entry)** | **≥ 2 req/s** (highest tested) | **≥ 2 req/s** |
  | llama.cpp (this entry) | 1 req/s (p99 TTFT 1,937 ms; 2 req/s: 5,923 ms ✗) | ≥ 2 req/s |
  | llama.cpp (E-8) | 0.5 req/s (1 req/s: 2,005 ms ✗) | ≥ 2 req/s |

  llama.cpp's chat result moved from 0.5 to 1 req/s between E-8 and here on a 2.005 vs 1.937 s
  margin: noise-level, same build and command.
- **Fairness check: more llama.cpp slots.** `--parallel 8` caps llama.cpp at 8 concurrent
  sequences, while Ember runs up to 32. Re-run with `LLAMA_PARALLEL=16` (ctx 16,384), offline
  and 2 req/s (raw: `loadgen_llamacpp-m4p-p16_*`): chat offline **109.1** tok/s (TPOT p50 102.2
  ms), chat @2 150.1 tok/s (TTFT p99 5,099 ms), long offline 40.5, long @2 127.3. Every number
  is the same or worse than with 8 slots, so 8 is llama.cpp's better setting on this GPU and
  the comparison above uses it. 32 slots × 1,024 tokens of f16 KV would not fit in 4 GiB.
- **Reading.**
  - Ember wins offline throughput by 3.4× (chat and long) and decode speed at light load
    (TPOT p50 14.7 vs 28.2 ms at chat 0.25 req/s), and holds the SLO at every tested rate.
    The drivers are M3 (continuous batching, up to 32 sequences) and M4 (CUDA graphs, decode
    kernels): E-10, E-15.
  - **llama.cpp wins first-token latency at light load**: TTFT p50 2–2.5× lower on long
    prompts (135 vs 337 ms at 0.5 req/s), and p99 about half on chat. That is prefill speed:
    E-8 estimated ~4.6 TFLOPS effective for llama.cpp's fp16 prefill, above the 2.6 TFLOPS fp32
    peak Ember's W16A32 design is limited to (ADR-0007, E-19).
  - Against E-8 (M2), Ember's chat offline throughput went 47.0 → 466.4 tok/s (9.9×) and chat
    p99 TTFT at 0.25 req/s 25,141 → 664 ms.
- Limitations: one run per point (E-11 measured ±25% run-to-run drift for host-bound configs;
  the throughput gaps here are 3×, far outside that, the light-load TTFT gaps 2–2.5×). Precision
  differs (Ember computes in fp32 with fp16-stored weights; llama.cpp in fp16). 32 requests per
  point, synthetic prompts, laptop GPU with unlocked clocks. This is a system comparison on this
  GPU, not representative of llama.cpp on GPUs with fast fp16.
- Status: MEASURED.

### E-21: A spill-free fused DeltaNet prefill kernel: 2.6–6.3× faster per layer than the PyTorch chunked rule, whole prefill 1.12–1.69× faster, Qwen3.5 long-prompt TTFT −12%; logits within 1.4e-4 of HF in fp32, greedy 50/50 exact
- Date: 2026-11-19. Model and hardware as E-15 (Qwen3.5-0.8B, GTX 1650 Ti), machine otherwise
  idle. Kernel: `ember/kernels/deltanet_prefill.py` (the E-19(d) design: per-chunk prep with the
  triangular inverse in product form, then a sequential scan with the state in registers), now
  with 16-token chunks and 8 warps for both kernels; wired into `Qwen35Model._dn_sequence` for
  every multi-token or fresh-sequence call when `deltanet_kernel` is on (default on CUDA), at
  `f8fb469`.
- **(a) Launch-shape sweep.** `python -m bench.deltanet_prefill_sweep` (T = 520, Qwen3.5 heads;
  registers and spills from the compiled kernel, time from `triton.testing.do_bench`). Raw:
  `bench/results/deltanet_prefill_sweep_20261119.txt` (run before the script was tidied for lint;
  same launches).

  | Kernel | C = 64 (E-19d) | C = 32 best | **C = 16 best** |
  |---|---|---|---|
  | prep | 1,154–3,612 spills, ≥ 13.3 ms | 8 warps: 0 spills, 1.09 ms | **8 warps: 0 spills, 0.67 ms** |
  | scan (best BV × warps) | BV 32, 8 warps: 428 spills, 3.95 ms | BV 16, 8 warps: 50 spills, 1.58 ms | **BV 32, 8 warps: 50 spills, 0.96 ms** |

  - Smaller chunks shrink the C×C and C×Dk operand tiles that fp32 `tl.dot` holds in registers
    on Turing; 8 warps spread each tile over twice the threads. At 4 warps, C = 16 still
    spilled (scan BV 32: 430 spills, 9.6 ms), so both changes were needed.
  - More chunks means more sequential scan steps (33 vs 9 at T = 520); the sweep shows that is
    cheaper than the spills it removes.
- **(b) Kernel vs reference, one layer.** `python -m bench.deltanet_prefill` (both sides start
  from the post-conv rows and update the state in place; median of 20). Raw:
  `bench/results/deltanet_prefill_20261119T071701Z.json` (run before the model wiring commit;
  kernel code identical to `f8fb469`).

  | T | PyTorch chunked, ms | kernel, ms | speedup | × 18 layers |
  |---|---|---|---|---|
  | 16 | 2.18 | 0.38 | 5.7× | 39 → 7 ms |
  | 64 | 2.23 | 0.41 | 5.4× | 40 → 7 ms |
  | 128 | 4.28 | 0.68 | 6.3× | 77 → 12 ms |
  | 256 | 3.58 | 1.04 | 3.5× | 64 → 19 ms |
  | 520 | 4.88 | 1.74 | 2.8× | 88 → 31 ms |
  | 1,000 | 7.97 | 3.11 | 2.6× | 143 → 56 ms |
  | 2,000 | 15.8 | 6.1 | 2.6× | 284 → 110 ms |

  The first design (E-19d) took 17.2 ms at T = 520.
- **(c) Whole prefill forward.** `python -m bench.deltanet_prefill_forward` at `f8fb469`: one
  sequence through `forward_paged` (W16A32, fp16 KV), kernel on/off alternated in one process,
  median of 9 interleaved pairs. Output copied here (not saved as a file):

  | Prompt | reference, ms | kernel, ms | speedup |
  |---|---|---|---|
  | 16 | 88.6 | 52.3 | 1.69× |
  | 64 | 71.6 | 50.3 | 1.42× |
  | 128 | 95.0 | 81.6 | 1.16× |
  | 256 | 169.0 | 147.7 | 1.14× |
  | 520 | 365.7 | 320.4 | 1.14× |
  | 1,000 | 661.0 | 585.9 | 1.13× |
  | 2,000 | 1,398.2 | 1,248.6 | 1.12× |

  - The saving matches (b): ~45 ms at 520 tokens vs 57 ms predicted from the per-layer bench.
    Short prompts gain most in relative terms: the reference's ~133 launches per layer cost
    about the same at any length.
- **(d) Exactness.** `pytest tests/golden/test_qwen3_5_golden.py tests/golden/test_qwen3_5_paged_engine.py
  tests/kernels/test_deltanet_prefill.py -s`, kernel on.
  - Kernel unit tests: 21/21 (3 head layouts × 6 lengths vs the chunked reference and the
    token-by-token recurrence, rtol 1e-4; strided input rows; no compile for new lengths).
  - fp32 logits vs HF: max|diff| **1.38e-4** at the last position (full vocab), 6.7e-5 top-k at
    all positions, 0 top-1 changes. The reference path measured 0 (E-13) and still does. This
    failed the frozen fp32 bound (1e-4). Decision: the `fp32` logits test now runs the PyTorch
    path (still 0), and a new `fp32_kernel` case gates the kernel at 5e-4 (≈ 4× measured, as for
    W16A32), 0 top-1 changes, frozen in `tolerances.toml`. W16A32 logits: 9.3e-5 (was 4.0e-5,
    bound 1e-3).
  - Greedy, kernel on: 50/50 exact in fp32 and W16A32 single-sequence, and in the paged engine
    (fp32 roomy pool; fp32 tight pool with 23 preemptions; W16A32 + fp16 KV), 0 tie
    exemptions everywhere.
- **(e) Serving A/B.** `EMBER_MODEL=qwen3.5-0.8b scripts/bench_repeat.sh gdnpf 3 inf 0.5 --
  "model=qwen3.5-0.8b src=$HOME/ember-base" -- "model=qwen3.5-0.8b"` at `f8fb469`; c1 = `02af73d`
  (main: PyTorch chunked prefill), c2 = this change. Raw: `bench/results/loadgen_gdnpf-*`,
  `metrics_gdnpf-*`. **384/384 requests succeeded**, 0 preemptions. Median [min..max] of 3.

  | Workload | Metric | PyTorch prefill | fused kernel |
  |---|---|---|---|
  | long, offline | output tok/s | 138.7 [133.6..139.4] | **152.7** [152.1..152.7] |
  | | TTFT p50 ms | 5,952 [5,880..6,546] | **5,296** [5,293..5,334] |
  | | TTFT p99 ms | 12,089 [12,028..12,666] | **10,758** [10,752..10,807] |
  | long, 0.5 req/s | TTFT p50 ms | 393.5 [393.3..394.4] | **345.7** [344.3..347.1] |
  | | TTFT p99 ms | 1,167.9 [1,160.3..1,335.2] | 1,137.0 [1,045.8..1,151.9] |
  | | TPOT p50 ms | 20.6 [20.0..20.9] | **19.5** [19.4..19.6] |
  | chat, offline | output tok/s | 383.4 [381.5..386.1] | **401.7** [391.1..404.6] |
  | | TTFT p99 ms | 3,783 [3,676..3,791] | **3,139** [3,129..3,146] |
  | chat, 0.5 req/s | TTFT p50 ms | 163.3 [151.9..168.5] | **128.4** [124.5..142.3] |
  | | TTFT p99 ms | 707.0 [599.0..727.8] | 617.0 [605.7..625.4] |
  | | TPOT p50 ms | 18.3 [18.0..18.8] | **17.2** [17.0..17.3] |

  - Long prompts: TTFT −12% at 0.5 req/s and −11% offline, throughput +10%, ranges not
    overlapping. Chat: offline throughput +5%, TTFT p50 at 0.5 req/s −21%, ranges not
    overlapping; chat TTFT p99 at 0.5 req/s overlaps (no claim).
  - TPOT p50 fell ~5% too: in mixed steps decode rows wait for the prefill rows, which are now
    faster.
  - E-20 (vs llama.cpp) used Qwen3-0.6B, which has no DeltaNet layers; it is unaffected.
- **Gate:** 7/7 PASS (unit 88, integration 18, kernels 167, golden 122; 395 tests).
- Status: MEASURED.

### E-22: Chunked prefill (M5): a 256-token budget cuts the worst decode stall 3.4× (inter-token p99 604 → 180 ms on long prompts) at the cost of +18% light-load TTFT; default left unchanged
- Date: 2026-11-26. Qwen3.5-0.8B, W16A32, fp16 KV, serving defaults otherwise; GPU as E-15,
  machine otherwise idle. Code at `6dfe9b1` (branch `m5-chunked-prefill`): the scheduler splits a
  prompt that does not fit the step's remaining token budget (`--max-num-batched-tokens`)
  across steps; decode rows always go first, then running prefills, then FCFS admission. Blocks
  for the whole sequence are reserved at admission, so chunking never preempts. With a budget
  ≥ every prompt this is the previous scheduler.
- **(a) Exactness.** Hypothesis scheduler simulation (budgets 1–48, with and without preemption,
  with and without state slots): every request's tokens equal the expected sequence, I1/I4/I4b
  hold after every step. Tiny Qwen3 and Qwen3.5 engines at budget 7 (many 1-token mid-prompt
  chunks) match single-sequence greedy, roomy and preempting pools. Real weights,
  `test_qwen3_5_paged_engine.py::...[chunked-prefill]` (fp32, budget 37, so prompts split into
  odd-sized chunks next to decode rows and the DeltaNet prefill kernel resumes from mid-prompt
  state): **50/50 exact**, 0 tie exemptions.
- **(b) Serving A/B.** `EMBER_MODEL=qwen3.5-0.8b scripts/bench_repeat.sh chunkpf 3 inf 0.5 --
  "model=qwen3.5-0.8b --max-num-batched-tokens 1024" -- "... 512" -- "... 256"` at `6dfe9b1`.
  1024 = the default (`max_model_len`), where no workload prompt is ever split. Raw:
  `bench/results/loadgen_chunkpf-*`, `metrics_chunkpf-*`, `server_chunkpf-*`. Median
  [min..max] of 3. ITL = gap between consecutive streamed tokens, all requests pooled: its p99
  is the decode stall a client sees while another request's prompt is being processed.

  | Workload | Metric | budget 1024 | 512 | 256 |
  |---|---|---|---|---|
  | long, offline | ITL p99 ms | 604.1 [604.1..611.3] | 319.8 [318.4..321.2] | **180.2** [177.7..180.3] |
  | | TPOT p99 ms | 183.2 [181.8..186.6] | 179.1 [179.0..179.3] | 168.1 [167.8..180.3] |
  | | output tok/s | 155.3 [155.1..156.3] | 156.8 [156.7..156.8] | 148.5 [139.5..148.9] |
  | | TTFT p50 ms | 5,386 [5,163..5,435] | 5,253 [5,238..5,273] | 5,602 [5,570..6,455] |
  | | TTFT p99 ms | **9,937** [9,889..9,955] | 10,486 [10,477..10,505] | 11,730 [11,696..12,579] |
  | long, 0.5 req/s | ITL p99 ms | 297.9 [296.4..297.9] | 295.6 [294.1..295.9] | **157.1** [156.9..157.1] |
  | | TTFT p50 ms | **343.6** [341.4..344.7] | 423.2 [391.6..457.5] | 406.6 [403.1..461.8] |
  | | TTFT p99 ms | 1,138 [1,112..1,162] | 1,122 [1,112..1,168] | 1,119 [1,108..1,143] |
  | chat, offline | ITL p99 ms | 588.2 [580.1..589.9] | 313.1 [311.1..313.5] | **190.9** [176.2..197.8] |
  | | output tok/s | **398.2** [395.2..405.4] | 344.8 [317.6..378.1] | 388.2 [370.1..389.5] |
  | | TTFT p50 ms | 1,826 [1,668..1,977] | 3,952 [2,523..5,087] | 1,712 [1,710..1,740] |
  | | TTFT p99 ms | **3,183** [3,108..3,361] | 5,274 [3,968..6,425] | 3,939 [3,870..4,373] |
  | chat, 0.5 req/s | ITL p99 ms | 33.9 [25.8..60.5] | 26.0 [25.0..44.4] | 74.8 [67.4..75.7] |
  | | TTFT p50 ms | 132.6 [130.0..162.2] | 128.5 [125.3..135.2] | 127.6 [126.3..158.8] |
  | | TTFT p99 ms | 623.9 [607.5..671.4] | 609.1 [606.4..617.5] | 623.6 [599.2..625.7] |

- **Reading.**
  - **The win is the decode stall.** With no chunking, a 520-token prompt (or a burst of chat
    prompts) fills one ~600 ms step and every running request waits for it. Budget 256 caps
    that step: ITL p99 −70% on long prompts (both rates) and −68% on chat offline, ranges far
    apart. Budget 512 halves it offline but does nothing at long 0.5 req/s (a 520-token prompt
    becomes 512 + 8, the first chunk as long as before).
  - **The cost is first-token latency.** Each extra chunk is an extra forward pass that rereads
    every weight: long @0.5 TTFT p50 +18% (256) / +23% (512); long offline TTFT p99 +18% (256)
    and throughput −4%. Mean TPOT (per request) barely moves, because stalls are rare events
    inside a 64-token reply.
  - **Not explained:** chat offline at budget 512 had the lowest throughput and highest TTFT of
    the three, with wide ranges (TTFT p50 2.5–5.1 s), while 256 was close to 1024; and chat @0.5
    ITL p99 was higher at 256 (75 vs 34 ms) with tight ranges. Neither was investigated; a
    per-step trace (`EMBER_STEP_TRACE`) is the next measurement.
  - **Decision:** the default stays `max_num_batched_tokens = max_model_len` (no chunking for
    these workloads), because TTFT and throughput are what the E-8/E-20 comparisons measure.
    `--max-num-batched-tokens 256` is the setting for latency-sensitive streaming next to long
    prompts.
- **Failure:** 1 of 1,152 requests (budget 256, repeat 2, long @0.5) failed on the client with
  `ReadError('')`, status 0, nothing in the server log, every later request fine. Same
  signature as the one in E-19(c), which was on the pre-M4-prefill baseline code, so it is not
  specific to chunking; it is not the E-14(e) sticky engine failure. Logged under Pending runs.
- Limitations: 3 repeats; one model; synthetic prompts (chat median 120, long median 520
  tokens); no prompt longer than 1,024, so very long prompts (where a single step would blow
  the latency SLO outright) were not tested.
- **Gate:** 7/7 PASS (unit 94, integration 18, kernels 167, golden 123; 402 tests).
- Status: MEASURED.

### E-23: Prefix caching (M5, ADR-0012): on a shared 450-token context, offline throughput 2.8× and TTFT p99 8.4 → 1.1 s; at 0.5 req/s TTFT p50 290 → 110 ms; no change on chat; on by default
- Date: 2026-11-26. Qwen3.5-0.8B, W16A32, fp16 KV, serving defaults otherwise; GPU as E-15.
  Code: `5285d7c` (prefix caching, LRU snapshots), `3e525cd` (proven/speculative snapshot
  policy, default 2 snapshots), branch `m5-prefix-cache`. Full KV blocks are published under a
  BLAKE2b-128 chain hash and stay cached (LRU) after release; admission reuses the longest
  cached run of leading blocks. Qwen3.5 additionally needs a DeltaNet state snapshot at the
  start point: snapshot slots at the end of the state pool, written mid-prefill at the branch
  point and the last block boundary, copied into the sequence's slot on a hit.
- **(a) Exactness.**
  - Scheduler simulation with a fake data plane (`tests/unit/test_prefix_cache.py`, Hypothesis,
    200 examples): the "KV pool" stores token ids and the "state" is the tuple of absorbed
    tokens; every chunk checks that all earlier positions hold its own tokens, that its state is
    exactly its computed prefix, and that no write lands in a shared block; dense and hybrid,
    budgets 1–64, tight pools with preemption, 1–4 snapshot slots.
  - Tiny Qwen3 and Qwen3.5 engines (`test_prefix_engine.py`): shared system prompts, exact
    repeats, budget 7 and a preempting pool; every request equals running it alone, with hits.
  - Real weights (`test_qwen3_5_paged_engine.py::test_engine_fp32_prefix_cache_reproduces_golden`,
    fp32): per group of 6 golden prompts, the prompt, then twice a follow-up = prompt + its
    first 16 golden tokens, whose correct continuation is the rest of the golden output. The
    third pass reuses cached blocks (including generated ones) and restores snapshots taken
    mid-prefill by the second. **50/50 exact**, 0 tie exemptions, with whole prompts and at
    budget 37; 1,488 of 3,743 prompt tokens served from the cache.
- **(b) Serving A/B.** `WORKLOADS="shared chat" EMBER_MODEL=qwen3.5-0.8b scripts/bench_repeat.sh
  <label> 3 inf 0.5 -- "" -- "--enable-prefix-caching [...]"`. New workload `shared`
  (`bench/loadgen.py`): one fixed 400-word context + a 8–40-word question, 64 output tokens;
  prompts are 430–460 tokens of which ~400 are shared. `chat` shares nothing (the control).
  Raw: `bench/results/loadgen_pfx*`, `metrics_pfx*`, `server_pfx*`. Median [min..max] of 3.

  Run 3 (final: `3e525cd`, 2 snapshots, proven/speculative policy; label `pfx3`):

  | Workload | Metric | off | on |
  |---|---|---|---|
  | shared, offline | output tok/s | 182.1 [180.8..182.3] | **506.4** [500.6..509.6] |
  | | TTFT p50 ms | 4,176 [4,175..4,199] | **1,028** [727..1,061] |
  | | TTFT p99 ms | 8,439 [8,431..8,458] | **1,080** [1,057..1,091] |
  | | ITL p99 ms | 597.6 [596.8..599.6] | **72.0** [64.1..379.0] |
  | | TPOT p50 ms | 99.8 [99.7..101.3] | 47.2 [46.6..51.8] |
  | shared, 0.5 req/s | TTFT p50 ms | 290.0 [288.1..291.7] | **110.2** [90.0..110.8] |
  | | TTFT p99 ms | 923.6 [910.8..947.6] | **366.8** [352.5..384.2] |
  | | ITL p99 ms | 264.1 [263.8..265.6] | 23.1 [22.4..24.5] |
  | chat, offline | output tok/s | 406.1 [405.4..407.4] | 406.2 [405.3..406.5] |
  | | TTFT p50 / p99 ms | 1,844 / 3,082 | 1,830 / 3,096 |
  | chat, 0.5 req/s | TTFT p50 / p99 ms | 132.5 / 663.5 | 133.0 / 629.7 |
  | | ITL p99 ms | 31.7 [26.1..35.3] | 25.1 [24.8..25.2] |

  Run 1 (`5285d7c`, 8 snapshots, plain LRU; label `pfx`): shared offline 183.0 → 243.8 tok/s,
  TTFT p50 4,392 → 1,931 ms; shared @0.5 TTFT p50 287 → 97 ms; but **chat offline 406 → 320
  tok/s and TTFT p99 3.1 → 9.6 s, with 12–15 preemptions per run** (none with caching off). The
  8 snapshot slots (154 MiB) came out of the KV pool: 1,157 → 335 blocks.

  Run 2 (`b3f459b`, 2 snapshots, plain LRU; label `pfx2`; stopped after repeat 1 of "on"
  because the code changed under it): chat unchanged (401 vs 407 tok/s), but the shared
  workload lost most of its gain: offline 229 tok/s, and @0.5 TTFT p50 288 ms vs 285 off,
  i.e. no hits. Simulation with the real tokenized prompts showed why: sequential admissions
  hit with any slot count, but a step admitting several prompts made each reserve an
  end-of-prompt snapshot, and with 2 slots the second reservation evicted the shared
  branch-point snapshot itself, so every following step missed. Fixed by the
  proven/speculative policy (ADR-0012 §2): after it, 1, 2 and 8 slots hit equally often (38/40
  sequential, 32/40 in bursts of 4; the misses are the first admissions).
- **Reading.**
  - **Where the win comes from.** With ~400 of ~450 prompt tokens cached, a prefill computes
    ~50 tokens instead of ~450. Offline, prefill was most of the work (TPOT 100 ms with every
    step carrying prefills), so throughput nearly triples and the last request's first token
    comes 8× sooner. At 0.5 req/s the TTFT drops by the prefill time of the shared part
    (~180 ms), and the decode stall a prompt causes (ITL p99) drops 11× because the prompt's
    step is short.
  - **Snapshots compete with KV for memory.** One Qwen3.5 snapshot is 19.3 MiB, the size of
    ~100 KV blocks. On a 4 GB GPU that is the real cost of prefix caching for hybrid models,
    and run 1 shows it is not small. Fewer, better-chosen snapshots beat more snapshots.
  - **No cost when nothing is shared.** Chat with caching on is within noise of off at both
    rates (hashing ~30 blocks per request is negligible next to a 20–50 ms step).
  - **Decision:** on by default in the server (`--no-prefix-caching` to turn off), 2 snapshots.
- **Failures:** none in run 3 (384/384). Run 1: 1 of 384 (`ReadError('')`, chat @0.5, caching
  on, repeat 3), the same client-side signature as E-19(c)/E-22 (Pending runs).
- **Gate:** 7/7 PASS (unit 118, integration 18, kernels 167, golden 125; 428 tests).
- Limitations: one shared-prefix shape (one context, short questions); no multi-turn workload
  (exercised only by the golden test); 3 repeats; hit rate not sampled during serving (the
  `/metrics` sampler records running/waiting/KV/preemptions only).
- Status: MEASURED.

### E-24: Prefix caching on multi-turn chat: follow-up TTFT p50 −63% at light load (254 → 95 ms); little reuse with 8 conversations at once, for two different memory reasons; replies are never reused (chat template)
- Date: 2026-11-26. Qwen3.5-0.8B, serving defaults, code at `cf60c03` (prefix caching as in
  E-23 run 3). New workload `multiturn` (`bench/loadgen.py`): 8 conversations × 4 turns
  (120–180-word opener, 10–40-word follow-ups, 64-token replies); each turn resends the whole
  history with the server's actual replies, right after the previous reply ends; conversations
  start at rate/4 (offline: all 8 at once). Follow-up prompts average 369 tokens.
  `bench_serving.sh` now samples the prefix-cache counters, so each run reports its hit rate.
- Command: `WORKLOADS=multiturn EMBER_MODEL=qwen3.5-0.8b scripts/bench_repeat.sh mt 3 inf 0.5 --
  "--no-prefix-caching" -- "" -- "--num-prefix-snapshots 8"`. Raw: `bench/results/*_mt-*`.
  Median [min..max] of 3; 384/384 requests OK, no preemptions.

  | | off | on, 2 snapshots (default) | on, 8 snapshots |
  |---|---|---|---|
  | KV pool | 1,157 blocks | 951 | 335 |
  | **0.5 req/s** (1–2 conversations live) | | | |
  | prompt tokens from cache | — | 51% | 44–45% |
  | TTFT p50, follow-up turns | 254.5 [253.7..255.0] | **94.7** [90.3..97.1] | 146.9 [125.1..147.1] |
  | TTFT p99, follow-up turns | 514.7 [507.6..514.8] | 316.5 [315.6..320.4] | 221.5 [164.4..262.9] |
  | TTFT p50, first turns | 179.5 [173.0..184.1] | 148.6 [148.2..152.1] | 138.5 [134.9..147.9] |
  | **offline** (8 conversations live) | | | |
  | prompt tokens from cache | — | 6% | 10–12% |
  | TTFT p50, follow-up turns | 1,096 [1,081..1,134] | 1,093 [1,085..1,152] | 1,118 [970..1,127] |
  | output tok/s | 176.2 [176.1..177.8] | 176.4 [169.5..177.1] | 179.2 [176.5..180.6] |

- **Reading.**
  - **Replies are never reused.** Qwen3.5's chat template renders the generation prompt with an
    empty `<think>\n\n</think>\n\n`, but drops it when the same reply appears in history (checked
    by tokenizing both). Turn k+1 therefore matches turn k only up to `<|im_start|>assistant\n`,
    4 tokens before turn k's prompt ended; the reply's 64 tokens are always recomputed. The
    reusable part is everything before the latest reply, hence ~50% at best here. (vLLM has the
    same limit with this template; fixing it means rendering history the way it was generated.)
  - **Light load: the default works.** One snapshot per live conversation is enough (the
    end-of-prompt one, at the last block boundary before that 4-token divergence), and 2 slots
    hold it for 1–2 live conversations: follow-up TTFT p50 −63%.
  - **8 live conversations: two different memory limits.** With 2 snapshot slots, 8 conversations
    each need their own snapshot alive between turns, so they evict each other (6% reuse). With
    8 slots the snapshots fit, but they take the KV pool down to 335 blocks; the in-use blocks
    peak at 80% of that, leaving ~1,000 tokens of room for cached histories that total ~3,000,
    so histories are evicted between turns (10–12%). No configuration got a real win, and none
    was slower.
  - 8 snapshots at 0.5 req/s: lower p99 but higher p50 than 2; ranges are wide; not analysed.
  - **What would fix the loaded case:** cheaper snapshots. A snapshot is 19.3 MiB of fp32 GPU
    memory; keeping them in pinned host RAM (a ~3 ms copy over PCIe on a hit) would give dozens
    of slots without touching the KV pool. Logged under Pending runs.
- Limitations: synthetic conversations (random words); 4 turns; one model; the 0.5 req/s case
  has 1–2 live conversations, the offline case 8; nothing in between.
- Status: MEASURED.

### E-25: Admission policies on a two-tenant backlog: the light tenant's TTFT p99 13.7 s → 1.4 s with `fair` (no throughput cost) or `spf` (−2%); no effect without a backlog
- Date: 2026-11-26. Qwen3.5-0.8B, serving defaults (prefix caching on, no chunking), code at
  `b9eeac5` plus the uncommitted M5c policy changes (ADR-0013). New workload `mixed`
  (`bench/loadgen.py`): two tenants sent as the OpenAI `user` field. "heavy": 39 of 48
  requests, 400–500-word documents to summarize (478 prompt tokens mean), 64 output tokens.
  "light": 9 of 48, 20–60-word questions (52 tokens), 32 output tokens. Order random.
- Command: `EMBER_MODEL=qwen3.5-0.8b NUM_REQUESTS=48 WORKLOADS=mixed scripts/bench_repeat.sh pol 2
  inf 1 -- "--scheduling-policy fcfs" -- "--scheduling-policy spf" -- "--scheduling-policy
  fair"`. Raw: `bench/results/*_pol-*`. Two repeats, both shown (rep1 / rep2); 576/576 OK.

  | Offline (all 48 at t=0) | fcfs | spf | fair |
  |---|---|---|---|
  | **light TTFT p99 ms** | 13,620 / 13,757 | **1,294 / 1,350** | **1,358 / 1,360** |
  | light TTFT p50 ms | 4,362 / 4,859 | 758 / 1,303 | 1,337 / 1,339 |
  | heavy TTFT p50 ms | 6,113 / 6,044 | 6,047 / 6,054 | 6,056 / 6,670 |
  | heavy TTFT p99 ms | 14,136 / 14,105 | 14,565 / 14,571 | 14,132 / 14,175 |
  | output tok/s | 174.4 / 174.5 | 170.7 / 170.7 | 174.6 / 173.8 |
  | TPOT p50 ms | 138.7 / 130.8 | 154.3 / 153.6 | 139.7 / 140.2 |
  | preemptions | 1 / 1 | 2 / 2 | 1 / 1 |
  | **1 req/s** (peak 10–11 running) | | | |
  | light TTFT p50 / p99 ms | 116 / 460, 94 / 468 | 110 / 461, 96 / 466 | 91 / 463, 113 / 465 |
  | heavy TTFT p99 ms | 838 / 842 | 842 / 833 | 836 / 844 |
  | output tok/s | 61.7 / 61.8 | 61.7 / 61.8 | 61.7 / 61.7 |

- **Reading.**
  - **FCFS: head-of-line blocking.** Each step's token budget (1,024) holds about two document
    prefills, so draining 48 requests takes ~14 s, and a light request waits for every heavy
    request ahead of it in arrival order: its p99 equals the heavy tenant's.
  - **fair: two steps.** In the first step both counters are 0, so it admits by arrival. After
    it the heavy tenant's counter is ~1,000 tokens ahead, so every light request is admitted
    in the second step: p50 ≈ p99 ≈ 1.35 s, the time of two prefill steps.
  - **spf: one step, if it fits.** The 9 short prompts (468 tokens) all go into the first step;
    rep1's p50 of 758 ms is that step. Its throughput is 2% lower, consistently in both
    repeats, with a higher TPOT p50; the likely cause is that it front-loads the short
    requests and leaves a tail of long ones decoding in smaller batches (not traced).
  - **The heavy tenant pays almost nothing.** Its p50 and p99 are within noise for `fair`
    (rep2's 6.67 s p50 is one outlier), and +3% p99 for `spf`: the light requests are 9% of
    the requests and ~2% of the prompt tokens.
  - **Without a backlog policies don't matter.** At 1 req/s requests are admitted when they
    arrive; all three are equal within repeat noise. Light requests' p99 (~460 ms) is waiting
    for a step that is running a heavy prefill, which only chunked prefill (E-22) shortens.
  - **Decision:** `fair` is the server default (ADR-0013 §4): identical to FCFS for one tenant
    (property test), 10× better p99 for a light tenant behind a heavy one, no measured cost.
- **Gate:** 7/7 PASS (unit 127, integration 18, kernels 167, golden 125; 437 tests).
- Limitations: one shape (two tenants, 1 : 4 requests, short vs long); 2 repeats; arrivals at
  t=0 or 1 req/s, nothing in between; preemption by recompute only (swap pending).
- Status: MEASURED.

### E-26: Swap preemption: a swap round trip costs 12–17 ms vs 83–590 ms of recompute; +4–6% throughput and −5% TTFT p99 when preempting, no change otherwise
- Date: 2026-11-26. Qwen3.5-0.8B, serving defaults except a KV pool cut to 400 blocks (6,400
  tokens; default ~951) so that offline runs preempt. Code at `aea242b` plus the uncommitted
  M5d swap changes (ADR-0013 §5); swap space 1 GiB (2,173 host KV blocks + 32 host state
  slots). Workloads `long` (~560-token prompts, 64 out) and `chat` (lognormal ~128 in / ~128
  out), 48 requests each.
- Command: `EMBER_MODEL=qwen3.5-0.8b NUM_REQUESTS=48 WORKLOADS="long chat" scripts/bench_repeat.sh
  swp 3 inf 1 -- "--num-blocks 400" -- "--num-blocks 400 --preemption-mode swap"`. Raw:
  `bench/results/*_swp-*`. Median [min..max] of 3 interleaved repeats; 1,152/1,152 OK.

  | Offline | recompute | swap |
  |---|---|---|
  | **long**: preemptions (swapped) | 5–6 (0) | 5 (5) |
  | prompt tokens prefilled (incl. recompute) | 30,292 [29,796..30,392] | 27,094 (exactly the prompts) |
  | output tok/s | 127.8 [127.3..128.6] | **135.3** [133.8..135.9] |
  | TTFT p50 ms | 11,781 [11,576..11,806] | **11,056** [10,986..11,289] |
  | TTFT p99 ms | 22,747 [22,589..22,856] | **21,407** [21,311..21,637] |
  | **chat**: preemptions (swapped) | 12 (0) | 12–13 (12–13) |
  | prompt tokens prefilled | 10,577 [10,574..10,728] | 8,436 |
  | output tok/s | 349.4 [346.4..353.0] | **363.5** [362.4..366.3] |
  | TPOT p50 ms | 61.0 [60.6..61.1] | **56.9** [56.0..57.3] |
  | TTFT p99 ms | 13,645 [13,636..13,829] | **12,997** [12,197..13,036] |
  | ITL p99 ms | 587.5 [403.5..588.2] | 586.1 [585.7..592.7] |

  At 1 req/s neither workload preempted (peak KV 47–98%) and the two modes were identical
  (long 68.3 tok/s, TTFT p50 356–365 ms both; chat 151.7–151.8 tok/s, TTFT p99 440–482 ms both).

  One round trip, measured alone (`python -m bench.swap_roundtrip` on an idle GPU, median of 10; recompute = one
  prefill of the same length, median of 5):

  | Sequence | swap out | swap in | round trip | recompute |
  |---|---|---|---|---|
  | 128 tokens (19.3 MiB state + 1.5 MiB KV) | 7.0 ms | 5.1 ms | **12.1 ms** | 82.6 ms |
  | 512 tokens | 7.4 ms | 6.5 ms | **14.0 ms** | 289.6 ms |
  | 1,024 tokens (+ 12 MiB KV) | 8.9 ms | 7.7 ms | **16.6 ms** | 590.0 ms |

- **Reading.**
  - **What recompute really costs here.** Recompute prefilled 12% (long) and 25% (chat) more
    tokens than the prompts, the generated-so-far tokens of every victim included. On a hybrid
    model it can't reuse its own cached KV: resuming at position p needs a DeltaNet snapshot at
    p, and there almost never is one (0–2% of those tokens hit the prefix cache).
  - **Why swap is cheap.** ~3 GB/s over PCIe through a pinned staging buffer: 20–31 MiB per
    sequence in 12–17 ms, the cost of ~1 decode step. The state (19.3 MiB) dominates and is the
    same size whatever the length, so swap wins most for long sequences (35× at 1,024 tokens).
  - **Why the end-to-end gain is only 4–6%.** Preemptions are rare (5–13 per 48 requests), and
    a recompute inside a batched step shares that step's weight reads, so it costs less than the
    standalone prefill above. The decode stalls (ITL p99) are the long prefills of *new*
    requests, which swap doesn't touch.
  - **No cost without preemption**, and the host pool is allocated lazily (`torch.empty`), so
    RAM is used only while something is swapped out.
  - **Decision:** swap is the server default (ADR-0013 §5), falling back to recompute when the
    host pool is full.
- **Gate:** 7/7 PASS (unit 138, integration 18, kernels 167, golden 127; 450 tests).
- **Exactness:** real weights, tight pool (8 KV blocks, 4 slots), swap on: 50/50 exact with 23
  (whole prompts) and 21 (budget 37) swap round trips, every preemption swapped.
- Limitations: KV pool artificially cut to force preemption; one model; preemption counts are
  small; the swap copies are synchronous (no overlap with compute, possible only because the
  GPU is idle at step start).
- Status: MEASURED.

## Pending runs

| Claim | Needs | Command | Status |
|---|---|---|---|
| 7B/8B golden tests + serving benchmark | ≥16 GB GPU | `scripts/accept.sh --model <8B>` (M7) | PENDING |
| vLLM fp32 on this GPU (precision-matched to Ember M1–M3) | time only | `VLLM_DTYPE=float32 ENGINES=vllm scripts/bench_compare.sh m2-fp32` (KV size may need lowering) | PENDING |
| Profiles explaining vLLM's ~200 ms TPOT and llama.cpp's prefill rate | Nsight / torch profiler | — | PENDING |
| Profile of the M3 TPOT regression (decode rows vs prefill-in-step) | torch profiler | `python -m bench.profile_step` + `EMBER_STEP_TRACE` | DONE → E-11 |
| Repeat runs of E-10 for variance (≥3 per point; long @0.5 has 3 runs, see E-11) | time only | `ENGINES=ember scripts/bench_compare.sh m3-rep` | PENDING |
| W16A32 launch-overhead fix: CUDA-graph the decode step and re-run the E-12 A/B | time only | M4 | DONE → E-15 (graphs + K-major; Qwen3.5 serving A/B) |
| Explain E-14(e): Qwen3.5 engine failure in 1 of 6 serving runs (sticky; not reproduced) | an occurrence with the new logging | `scripts/bench_repeat.sh hyb 3 inf 0.5 -- "model=qwen3.5-0.8b"`; look for `bench/results/server_*_FAILED.log` | OPEN (24 more runs in E-15(e), no failure) |
| Third clean Qwen3.5 serving repeat for E-14(c) | idle machine | as above, then re-summarise | DONE → E-15(e) c1: 3/3 clean runs of the E-14 code |
| Profile Qwen3.5 TTFT at light load (per-prompt DeltaNet prefill loop?) | torch profiler | `python -m bench.profile_step` (Qwen3.5 mode added in `0904dab`) | PENDING |
| Explain E-15(e): M4 chat TTFT p99 at 0.5 req/s above pre-M4 (bursty: 776–1,939 ms vs 668–726) | per-step trace during chat at 0.5 req/s | `EMBER_STEP_TRACE=... scripts/bench_serving.sh` | DONE → E-16 (mid-serving JIT compiles; fixed) |
| M4 prefill kernels (flash-style prefill attention, chunked DeltaNet prefill) | implementation | M4 | DONE → E-19 (attention dropped: 3–6% of prefill), E-21 (DeltaNet prefill kernel) |
| Explain the client `ReadError('')` (3 of ~2,500 requests: E-19c baseline, E-22 budget 256, E-23 run 1; status 0, nothing in the server log, later requests fine) | an occurrence with client + server timestamps | rerun `scripts/bench_repeat.sh`; correlate with uvicorn access log | OPEN |
| Explain E-22's chat anomalies (budget 512 offline throughput/TTFT spread; budget 256 chat @0.5 ITL p99 75 vs 34 ms) | per-step trace | `EMBER_STEP_TRACE=... scripts/bench_serving.sh` with `--max-num-batched-tokens 512/256` | PENDING |
| Multi-turn chat workload for prefix caching (next turn = history + new message) | loadgen workload | `WORKLOADS=multiturn scripts/bench_repeat.sh` on/off | DONE → E-24 |
| Host-memory tier for DeltaNet state snapshots (many conversations live; E-24 offline got 6–12% reuse) | implementation | M5/M6 | PENDING |
| Swap vs recompute preemption (M5 exit; KV + DeltaNet state to host memory), with an A/B on a preempting workload | implementation | M5d | DONE → E-26 |
