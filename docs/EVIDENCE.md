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

## Pending runs

| Claim | Needs | Command | Status |
|---|---|---|---|
| 7B/8B golden tests + serving benchmark | ≥16 GB GPU | `scripts/accept.sh --model <8B>` (M7) | PENDING |
