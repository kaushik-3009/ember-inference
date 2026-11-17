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
| WSL resources | 8 vCPU, 7 GiB RAM |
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

_None yet. The first entries (measured memory bandwidth and GEMM peaks) come in M0._

## Pending runs

| Claim | Needs | Command | Status |
|---|---|---|---|
| 7B/8B golden tests + serving benchmark | ≥16 GB GPU | `scripts/accept.sh --model <8B>` (M7) | PENDING |
