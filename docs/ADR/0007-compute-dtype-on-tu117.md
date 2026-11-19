# ADR-0007: fp32 compute everywhere; fp32 weights for M1–M3, then fp16-stored weights via a Triton W16A32 GEMM

- Status: Accepted (2026-11-17)
- Amends: [ADR-0003](0003-numerics-fp16-and-golden-reference.md) (which assumed fp16 compute)
- Evidence: E-2, E-3, E-4 in [EVIDENCE.md](../EVIDENCE.md)

## Context
ADR-0003 chose fp16 compute because sm_75 lacks bf16 and fp16 nominally runs at 2× the fp32
rate. The M0 measurements on this GTX 1650 Ti (TU117, no tensor cores) contradict that
assumption:

| Measurement (commit 1be6ab7) | Result |
|---|---|
| cuBLAS fp16 square GEMM, n = 1024–4096 | **0.42 TFLOPS** flat (E-2) |
| cuBLAS fp32 square GEMM, n = 2048 | **2.72 TFLOPS** (E-2) |
| cuBLAS fp16, Qwen3 `gate_up` shape [M × 1024] × [1024 × 6144], M = 8 | 1.94 ms, **6.5 GB/s** effective (E-3) |
| same shape, fp32, M = 8 | 0.156 ms, 163 GB/s (E-3) |
| same shape, fp16, M = 1 (the GEMV path) | 0.109 ms, 116 GB/s. Fine (E-3) |
| `allow_fp16_accumulation = True` | no help: 0.45 TFLOPS, and M = 1 gets *worse* (7 GB/s) (E-3) |
| bf16 cuBLAS (emulated) | 1.6 TFLOPS at large M, but 17 GB/s at M = 8 for N = 1024 (E-3) |
| Triton: fp16 load → upcast → fp32 FMA `tl.dot(..., input_precision="ieee")`, 2048³ | **2.61 TFLOPS**, error vs fp64 ≤ fp16 rounding (E-4) |
| Triton: fp16 `tl.dot`, tile 64×64×32 vs 64×64×16 | 0.68 vs 2.08 TFLOPS. The fp16 MMA path is tile-fragile (E-4) |

Interpretation: TU117 has no tensor cores. cuBLAS's fp16 GEMM paths for M ≥ 2 run about 6×
slower than fp32 and are never competitive at any M ≥ 2 we measured. fp16 is worth having only
as a **storage** format: it halves the bytes, which is what memory-bound decode cares about.
The *math* should run in fp32.

## Options
1. **fp16 weights + cuBLAS fp16.** Rejected: 6–25× slower for every batched GEMM.
2. **bf16 weights + cuBLAS bf16** (the checkpoint's native dtype, no cast). Rejected as the main
   path: poor at the small-N, mid-M shapes that dominate batched decode (o_proj and down at
   M = 8–32 reach 17 GB/s).
3. **fp32 weights + cuBLAS fp32.** The fastest cuBLAS path at every M ≥ 2 we measured. It doubles
   weight memory (Qwen3-0.6B: ~2.38 GB). Batch-1 decode bandwidth is wasted on 4-byte weights:
   the derived ceiling is 2.38 GB / ~181 GB/s ≈ 76 tok/s, against ~150 tok/s with 2-byte weights.
4. **fp16-stored weights + our own Triton GEMM (W16A32).** fp16 load, fp32 FMA, fp32 accumulate.
   Measured at cuBLAS-fp32 speed (2.61 vs 2.72 TFLOPS) while reading half the weight bytes. It
   needs tuning for the decode shapes (M = 1–64), and it is our code to test.

## Decision
- **M1–M3: option 3.** fp32 weights, fp32 activations, cuBLAS fp32. Correctness comes first: our
  path matches HF fp32 directly, and the fp32 golden gate in ADR-0003 is exactly the deployment
  path. That removes the fp16 tie-rule complexity from M1.
- **KV cache stores fp16 from M3** (paged), with upcasting inside attention. That halves KV
  memory without fp16 math.
- **M3.5 adds option 4 as the first custom kernel.** A W16A32 Triton GEMM, tuned for decode
  shapes and benchmarked against cuBLAS fp32 per layer shape. Qwen3.5-0.8B at fp32 (~3 GB of
  text weights) does not fit with a useful KV cache, so this kernel is a *prerequisite* for the
  hybrid model, not an optional optimization. The same kernel is the base for INT8/INT4
  weight-only quantization in M6 (dequantize in registers, fp32 FMA).
- **ADR-0003's two-tier golden rule still holds.** The "exact" tier is fp32. The "tolerance plus
  tie rule" tier now applies to the W16A32 path (fp16-rounded weights) instead of fp16 compute.

## Consequences
- An interview story built on measurement: "On a GPU without tensor cores, cuBLAS fp16 was 6×
  slower than fp32. I wrote a mixed-precision Triton GEMM that stores fp16 and computes in fp32.
  It matches cuBLAS fp32 throughput at half the weight bytes, and it became the basis of the
  INT8/INT4 kernels."
- On tensor-core GPUs (rented hardware for the 7B/8B runs) the right choice differs: bf16/fp16
  MMA. The dtype policy is therefore a per-device config (`compute_dtype`, `weight_dtype`), not
  a constant. The fp32 path also serves as the CPU/CI path.
- The weight memory budget for M1–M3 is ~2.38 GB, leaving ~0.9–1.1 GB for KV and activations on
  this GPU. At 112 KiB/token for fp16 KV (224 KiB if stored in fp32), that is roughly
  8–9k cached tokens in total. It is enough for M1's contiguous cache and M3's paged-cache
  experiments. Concurrency numbers in M3 will be small, and they are reported as measured.
- Open question for M4: whether the decode-shape GEMMs (M ≤ 32) beat cuBLAS fp32 with split-K or
  GEMV-specialized Triton kernels. To be measured, not assumed.
- Update (M4, E-15 and E-19): answered for both ends. Decode shapes (M ≤ 32) use K-major
  Triton GEMV/`kdot` kernels (E-15). Prefill shapes (M > 32) used to convert each fp16 weight to
  fp32 and call cuBLAS fp32 ("dequant"); K-major Triton `kdot` tiles that convert in registers
  are 1.22–1.64× faster per prefill step and are now the default, except for the vocab-wide
  `lm_head` (E-19). cuBLAS fp32 remains in use only there.
