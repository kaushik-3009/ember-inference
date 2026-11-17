# 01 — M0: Foundations (and the surprise that changed the plan)

**Goal:** before writing any model code, set up a reproducible toolchain and *measure* the GPU,
so that every later "X% of peak" claim has a real denominator.

## What we built

- **Toolchain in WSL2 (Linux inside Windows):** Python 3.12 via `uv`, PyTorch 2.11 (CUDA 12.8),
  Triton 3.6, plus `gcc`, which Triton needs to compile a small launcher. *Why Linux?* Official
  Triton and vLLM ship only for Linux, and a Linux setup runs unchanged on a rented cloud GPU
  ([ADR-0002](../ADR/0002-dev-platform-wsl2.md)).
- **`scripts/download.sh`:** downloads the model pinned to an exact commit and verifies every
  file's SHA-256. A model that silently changes under you invalidates every comparison.
- **`scripts/gate.sh`:** runs lint, formatting, type checks, unit, kernel and golden tests
  *separately*, and prints each one's real result. An empty test suite prints "NO TESTS",
  never "PASS".
- **CI on GitHub:** the CPU-only tests run on every push. GitHub's machines have no GPU, so GPU
  tests run locally through the gate. The docs say this openly instead of pretending.
- **Three microbenchmarks** in `bench/`, each saving raw JSON with the full environment.

## The concepts

**Measured peak vs. spec-sheet peak.** NVIDIA's numbers are theoretical. We measured:

| | Spec sheet | Measured |
|---|---|---|
| Memory bandwidth | ~192 GB/s | **181 GB/s** read (E-1) |
| fp32 matrix multiply | ~3.0 TFLOPS | **2.72 TFLOPS** (E-2) |
| fp16 matrix multiply | ~6.1 TFLOPS | **0.42 TFLOPS** (E-2) ← the surprise |

**Precision (fp32 vs fp16).** fp16 numbers are half the size of fp32. Normally that means half
the memory traffic and faster math on modern GPUs.

## The story: fp16 was 6× *slower*

The original plan (ADR-0003) said "compute in fp16". The benchmark showed cuBLAS fp16 matrix
multiplies running at 0.42 TFLOPS, against 2.72 for fp32. At the shapes decode actually uses
(8 tokens × a weight matrix), fp16 moved data at **6.5 GB/s** instead of 163 GB/s (E-3).

Why? This GPU (GTX 1650 Ti, chip TU117) has **no tensor cores**, and cuBLAS's fp16 paths on it
appear to use poor kernels. Rather than trust a guess, we wrote a tiny Triton kernel that
**loads** fp16 (saving memory traffic) but **computes** in fp32. It reached **2.61 TFLOPS**:
6.2× cuBLAS fp16 and on par with cuBLAS fp32, while reading half the bytes (E-4).

**Decision ([ADR-0007](../ADR/0007-compute-dtype-on-tu117.md)):** compute in fp32 everywhere.
fp16 is used only as a *storage* format, and our own Triton GEMM becomes the plan for fp16
weights later (M3.5). Measuring before building saved us from designing the whole engine around
a slow path.

## Smaller lessons

- Pin everything (model commit, library versions), and record the environment in every result.
- A benchmark JSON must record whether the code had uncommitted changes. Ours was marked
  "dirty" because of untracked result files, so we fixed the check and re-ran from a clean
  commit instead of explaining it away.

## Check yourself

1. Why measure the GPU's peak instead of using the spec sheet?
2. What is the difference between *storing* in fp16 and *computing* in fp16?
3. Why was fp16 slow on this particular GPU, and how did we work around it?
4. Why can't GitHub's CI run our GPU tests, and what do we do instead?
