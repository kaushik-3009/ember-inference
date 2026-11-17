# ADR-0003: fp16 compute; golden tests against an fp32 reference with an explicit tie rule

- Status: Accepted (2026-11-17). **Compute-dtype part amended by
  [ADR-0007](0007-compute-dtype-on-tu117.md)**: measurement showed cuBLAS fp16 is 6× slower than
  fp32 on this GPU. Compute is fp32. fp16 is a storage format for weights (from M3.5) and KV
  (from M3). The golden-test methodology below stands. Its "fp16 tier" now applies to the
  fp16-stored-weight path.

## Context
Qwen3.5 is trained and shipped in bf16. sm_75 has no native bf16 arithmetic.
PyTorch either emulates it slowly or rejects it in some kernels, and Triton's bf16 support on
sm_75 is limited. The spec requires logits to match HF within a stated tolerance, plus identical
greedy tokens for at least 50 prompts.

The core difficulty: greedy decoding is a discontinuous function of the logits. Any change in
reduction order (different GEMM tiling, batching, a fused kernel) can flip an argmax where the
top-2 logits are nearly tied. Divergence then compounds. "Bit-identical to HF in fp16" is
therefore not a property any optimized engine has across all batch sizes (the batch-invariance
problem). We need a gate that is strict and honest.

## Decision
1. **Compute dtype: fp16.** Weights are cast bf16→fp16 at load. The cast is checked for overflow:
   bf16 range exceeds fp16, so any |w| > 65504 is an error. Our tests also verify that the
   activations stay finite. Accumulation is fp32 (cuBLAS default; Triton kernels accumulate in
   fp32; RMSNorm computes in fp32).
2. **Two golden gates.**
   - **fp32 gate (exactness).** Our fp32 path vs HF fp32. The logits must satisfy
     `max|Δ| ≤ 1e-3` (initial bound, tightened once measured), and greedy tokens must match
     **exactly for 50/50 prompts × 32 tokens**. This proves the *math* is right.
   - **fp16 gate (deployment precision).** Our fp16 path vs HF fp16 *and* vs HF fp32. Logits are
     compared by max-abs and by top-k agreement at stated tolerances (set after the first
     measurement and then frozen in `tests/golden/tolerances.toml`). Greedy tokens must match
     exactly, **except** at a position where the fp32 reference's top-1/top-2 margin is below
     ε = 0.05 logits. Every exemption is counted and printed, and the count must stay ≤ a
     frozen budget. Once a divergence happens, comparison stops for that prompt, because
     later tokens are conditioned on different text.
3. **Fixtures, not live HF.** `scripts/make_golden.py` runs HF once, in its own process, with
   pinned versions, and writes prompt ids, logits (fp32) and greedy continuations to
   `tests/golden/fixtures/`. Test runs need neither HF nor the RAM to hold two models. This
   matters with 7 GiB in WSL.
4. **Engine equivalence (I10).** Every later optimization is gated by comparison against our own
   reference path, with the same two-tier rule.

## Consequences
- In an interview this is defensible: "exact in fp32, tolerance plus a tie rule in fp16, and every
  exemption is counted". Overclaiming bitwise fp16 equality would be indefensible.
- fp32 runs of Qwen3.5-0.8B (~3.5 GB) do not fit on the 4 GB GPU next to the CUDA context. The
  fp32 gate runs on CPU. It is slow (minutes) but runs on every change via `gate.sh`.
- The DeltaNet recurrent state stays fp32 in every mode, as the checkpoint's `mamba_ssm_dtype`
  specifies.
- If fp16 overflow appears (Qwen models are known for large activations), the fallback is an fp32
  residual stream, recorded as an amendment to this ADR.
