# Ember

An LLM inference engine written from scratch (forward pass, paged KV cache, scheduler, Triton
kernels) serving Qwen3-0.6B and Qwen3.5-0.8B on a single NVIDIA GPU.

- **New here? Start with the learning guide: [docs/learn/](docs/learn/README.md)**, a
  plain-language chapter per milestone.
- Interview stories (STAR, evidence-linked): [docs/STORIES.md](docs/STORIES.md)
- Design: [docs/DESIGN.md](docs/DESIGN.md)
- Decisions: [docs/ADR/](docs/ADR/)
- Every measured number: [docs/EVIDENCE.md](docs/EVIDENCE.md)

## Milestones

| | Milestone | Status | Learn | Evidence |
|---|---|---|---|---|
| M0 | Toolchain, gate, GPU peaks | done | [01](docs/learn/01-m0-foundations.md) | E-1–E-4 |
| M1 | Correct Qwen3 forward pass + golden tests | done | [02](docs/learn/02-m1-forward-pass.md) | E-5, E-6 |
| M2 | Static batching, sampler, HTTP API, first baselines | done | [03](docs/learn/03-m2-serving.md) | E-7, E-8 |
| M3 | Paged KV cache + continuous batching | done | [04](docs/learn/04-m3-paged-kv-continuous-batching.md) | E-9, E-10 |
| M3.5 | Qwen3.5 hybrid model + W16A32 Triton GEMM | done (one open serving failure, E-14e) | [05](docs/learn/05-m3.5-fp16-weights-and-qwen3.5.md) | E-12, E-13, E-14 |
| M4 | Triton kernels + CUDA graphs | decode done; prefill matmuls done, DeltaNet prefill kernel next | [06](docs/learn/06-m4-kernels-and-cuda-graphs.md) | E-15, E-16, E-19 |
| M5 | Prefix caching, chunked prefill, policies | | | |
| M6 | Speculative decoding + quantization | | | |
| M7 | Full benchmark report | | | |

Status: M0–M3.5 done; M3.5a (fp16-stored weights, W16A32) done: 1.6–1.9× serving throughput from a 5.8× larger KV pool, at ~20% higher per-token latency until CUDA graphs (E-12). M3.5b: the Qwen3.5-0.8B hybrid forward (Gated DeltaNet + gated attention) is bit-identical to Hugging Face in fp32, 50/50 greedy (E-13). M3.5c: Qwen3.5 serves through the same continuous-batching engine with a DeltaNet state-slot pool, still 50/50 exact; on long prompts it fits 2.6× more sequences per GiB than Qwen3 (39 vs 15, state included) and gives +20% throughput, with one serving failure still unexplained (E-14). M4 (decode half): a paged attention kernel, CUDA graphs, K-major fp16 matmuls and a fused DeltaNet update cut a Qwen3.5 decode step from 69–96 ms to 14–26 ms; serving throughput is 2.8× (chat) and 1.5× (long prompts), at the cost of a 33% smaller KV pool (E-15). A light-load TTFT tail turned out to be mid-serving JIT compiles of the attention kernel and is fixed (E-16). Prefill matmuls on Triton tiles: long-prompt TTFT −10%, throughput +8% (E-19). Next: a spill-free DeltaNet prefill kernel. Continuous batching cut chat p99 TTFT at 0.25 req/s from 25 s to 0.52 s (EVIDENCE E-10), but Ember still trails llama.cpp. Profiling (E-11) shows decode is bound by Python kernel launches, not the GPU. The learning guide explains why.

## Dev setup (WSL2 / Linux)

```bash
export UV_PROJECT_ENVIRONMENT=$HOME/.venvs/ember   # keep the venv off /mnt/* (ADR-0002)
uv sync --extra reference
```
