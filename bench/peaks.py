"""M0: measure this GPU's achievable memory bandwidth and dense GEMM throughput.

These are the denominators for every later "% of peak" claim. Usage:

    python -m bench.peaks [--iters 50]

Method
- Bandwidth: device-to-device copy (`dst.copy_(src)`), counting bytes read + written
  (2 x size). Several sizes; we report the best median, which is what a streaming kernel can
  hope to reach. Also a pure-read reduction (`src.sum()`), counting 1 x size.
- GEMM: `torch.matmul` on square fp16 and fp32 matrices, FLOPs = 2*M*N*K. cuBLAS is the
  practical ceiling here because this GPU has no tensor cores.
- Timing: CUDA events around each iteration after warmup. We report median, min and p90.
"""

from __future__ import annotations

import argparse
import statistics
from collections.abc import Callable
from typing import Any

import torch

from bench.envinfo import write_result


def time_cuda(fn: Callable[[], object], iters: int, warmup: int = 5) -> list[float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times_ms: list[float] = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times_ms.append(start.elapsed_time(end))
    return times_ms


def summarize(times_ms: list[float]) -> dict[str, float]:
    s = sorted(times_ms)
    return {
        "median_ms": statistics.median(s),
        "min_ms": s[0],
        "p90_ms": s[int(0.9 * (len(s) - 1))],
    }


def _bandwidth_case(mib: int, iters: int) -> dict[str, Any]:
    n = mib * 1024 * 1024 // 2  # fp16 elements
    src = torch.randn(n, device="cuda", dtype=torch.float16)
    dst = torch.empty_like(src)
    nbytes = src.numel() * src.element_size()
    copy = summarize(time_cuda(lambda: dst.copy_(src), iters))
    read = summarize(time_cuda(lambda: src.sum(dtype=torch.float32), iters))
    return {
        "size_mib": mib,
        "copy": copy,
        "copy_GBps_median": 2 * nbytes / (copy["median_ms"] * 1e-3) / 1e9,
        "read_sum": read,
        "read_GBps_median": nbytes / (read["median_ms"] * 1e-3) / 1e9,
    }


def bandwidth(iters: int) -> list[dict[str, Any]]:
    rows = []
    for mib in (64, 256, 512):
        rows.append(_bandwidth_case(mib, iters))
        torch.cuda.empty_cache()
    return rows


def _gemm_case(n: int, dtype: torch.dtype, iters: int) -> dict[str, Any]:
    a = torch.randn(n, n, device="cuda", dtype=dtype)
    b = torch.randn(n, n, device="cuda", dtype=dtype)
    t = summarize(time_cuda(lambda: a @ b, iters))
    return {
        "dtype": str(dtype).removeprefix("torch."),
        "n": n,
        **t,
        "TFLOPS_median": 2 * n**3 / (t["median_ms"] * 1e-3) / 1e12,
    }


def gemm(iters: int) -> list[dict[str, Any]]:
    rows = []
    for dtype in (torch.float16, torch.float32):
        for n in (1024, 2048, 4096):
            rows.append(_gemm_case(n, dtype, iters))
            torch.cuda.empty_cache()
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=50)
    args = ap.parse_args()
    assert torch.cuda.is_available(), "needs a CUDA GPU"

    bw = bandwidth(args.iters)
    gm = gemm(args.iters)
    path = write_result("peaks", {"iters": args.iters, "bandwidth": bw, "gemm": gm})

    for r in bw:
        print(
            f"bw  {r['size_mib']:>4} MiB  copy {r['copy_GBps_median']:7.1f} GB/s"
            f"   read {r['read_GBps_median']:7.1f} GB/s"
        )
    for r in gm:
        print(
            f"gemm {r['dtype']:>8} n={r['n']:<5} {r['TFLOPS_median']:6.2f} TFLOPS  ({r['median_ms']:.2f} ms)"
        )
    print(f"raw: {path}")


if __name__ == "__main__":
    main()
