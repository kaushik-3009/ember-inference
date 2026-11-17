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
| M3 | Paged KV cache + continuous batching | in progress | | |
| M3.5 | Qwen3.5 hybrid model + W16A32 Triton GEMM | | | |
| M4 | Triton kernels + CUDA graphs | | | |
| M5 | Prefix caching, chunked prefill, policies | | | |
| M6 | Speculative decoding + quantization | | | |
| M7 | Full benchmark report | | | |

Status: M0–M2 done; M3 in progress. Ember currently loses to llama.cpp and vLLM on latency (EVIDENCE E-8) — see the learning guide for why.

## Dev setup (WSL2 / Linux)

```bash
export UV_PROJECT_ENVIRONMENT=$HOME/.venvs/ember   # keep the venv off /mnt/* (ADR-0002)
uv sync --extra reference
```
