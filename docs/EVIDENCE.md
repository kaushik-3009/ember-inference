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

## Pending runs

| Claim | Needs | Command | Status |
|---|---|---|---|
| 7B/8B golden tests + serving benchmark | ≥16 GB GPU | `scripts/accept.sh --model <8B>` (M7) | PENDING |
