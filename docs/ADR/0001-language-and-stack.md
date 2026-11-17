# ADR-0001: Python + PyTorch tensors + Triton kernels

- Status: Accepted (2026-11-17)
- Deciders: repo author

## Context
The engine must implement the forward pass, KV management, the scheduler and the kernels itself.
It may use PyTorch for tensors and reference checks, and Triton or CUDA C++ for custom kernels.
Inference frameworks (vLLM, SGLang, TRT-LLM, llama.cpp, HF `generate`) are banned from the serving
path. The work is done by one person on a 4 GB Turing GPU, and iteration speed matters.

## Options
1. **Python + PyTorch + Triton.** The host code is Python. Kernels are Triton. PyTorch supplies
   cuBLAS GEMMs, the caching allocator, CUDA graphs and the profiler.
2. **C++/CUDA end to end** (like llama.cpp). This gives the most control and the lowest host
   overhead, but it is several times more code (memory management, a tokenizer binding, an HTTP
   server). Kernel iteration is slower.
3. **Rust host + CUDA kernels** (candle/cudarc). Strong safety for the scheduler and allocator,
   but immature GPU tooling, and Triton/PyTorch reference checks have to cross an FFI boundary.

## Decision
Option 1. GEMMs stay on cuBLAS through `torch.matmul`. Writing a competitive GEMM is not the goal,
and on a GPU without tensor cores cuBLAS is the honest baseline. Custom kernels go where serving
systems actually differ: paged attention, flash prefill, fusions, and later quantized matmul.

## Consequences
- **Host overhead is the main known cost.** Python scheduling plus kernel launches can dominate
  small-batch decode. Mitigations: CUDA graphs for decode (M4), batched tensor preparation
  (no per-sequence Python loops in the hot path), and measuring the scheduler's share in profiles.
  Interview answer: "I measured that X% of decode step time is host-side. CUDA graphs removed Y%.
  The rest is the scheduler, which would move to C++/Rust next."
- Triton kernels are testable on CPU under `TRITON_INTERPRET=1`, which enables hosted CI.
- The GIL constrains the server design (see ADR-0006, M2).
- Revisit if host overhead stays above ~20% of decode step time after CUDA graphs.
