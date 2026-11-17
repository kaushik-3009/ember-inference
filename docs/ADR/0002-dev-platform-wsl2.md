# ADR-0002: Develop and benchmark inside WSL2 on a GTX 1650 Ti; cloud runs for large models

- Status: Accepted (2026-11-17)

## Context
The only GPU available is a laptop GTX 1650 Ti (TU117, sm_75, 4 GB, no tensor cores) on Windows 11.
Native Windows has no official Triton or vLLM wheels. WSL2 Ubuntu is installed and can see the GPU
(`nvidia-smi` works in WSL). WSL has 7 GiB RAM and 8 vCPUs.

## Options
1. **Native Windows** with the community `triton-windows` fork. No vLLM baseline, and the
   toolchain differs from what a reviewer would run.
2. **WSL2 Ubuntu.** Official Linux wheels for torch, triton and vLLM; same commands as a Linux
   cloud box. Costs: a GPU-paravirtualization layer (small launch-latency overhead), limited
   Nsight Compute counter access, and the WDDM watchdog still applies.
3. **Cloud GPU only.** Real numbers on a modern GPU, but every iteration costs money, and the
   "build from scratch on modest hardware" story is lost.
4. **Kaggle T4 notebooks for benchmarks, local GPU for development** (considered 2026-11-17,
   **declined by the user**). The T4 offers ~1.7× the bandwidth (spec), fp16 tensor cores and
   16 GB, so Qwen3.5-2B fp16, 7B/8B INT4 and a vLLM baseline would fit. Costs: ephemeral
   sessions, a ~30 GPU-hour weekly quota (reported by third parties, not documented by Kaggle),
   queueing, and a second hardware target to keep green. Decision: one GPU, measured honestly.
   The harness stays portable, so a T4 or another cloud run can be added later without porting.

## Decision
Option 2 for all development and the primary benchmarks. Everything is scripted so it runs
unchanged on a Linux cloud GPU (A10G/L4/4090/A100). Those runs are marked PENDING in EVIDENCE.md
until someone executes them. The Python venv and model weights live on the WSL ext4 filesystem,
not `/mnt/d`, because the 9P mount slows reading multi-GB safetensors files.

## Consequences
- Absolute numbers are small (≈192 GB/s nominal bandwidth). Results are therefore also expressed
  as **% of measured peak** and **relative to vLLM/llama.cpp on the same GPU**, which carry over
  across hardware.
- 7B/8B targets are only reachable on rented hardware.
- WSL2 virtualization overhead on kernel launches is a confounder for the CUDA-graph gain. It is
  noted in that measurement's limitations.
