# Ember

An LLM inference engine written from scratch (forward pass, paged KV cache, scheduler, Triton
kernels) serving Qwen3-0.6B and Qwen3.5-0.8B on a single NVIDIA GPU.

- Design: [docs/DESIGN.md](docs/DESIGN.md)
- Decisions: [docs/ADR/](docs/ADR/)
- Every measured number: [docs/EVIDENCE.md](docs/EVIDENCE.md)

Status: M0 (foundations) in progress.

## Dev setup (WSL2 / Linux)

```bash
export UV_PROJECT_ENVIRONMENT=$HOME/.venvs/ember   # keep the venv off /mnt/* (ADR-0002)
uv sync --extra reference
```
