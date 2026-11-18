"""Paged decode attention: M4 Triton kernel vs the M3 gather reference, one attention layer.

    python -m bench.paged_attention

For each model's head layout (Qwen3-0.6B 16q/8kv x 128, Qwen3.5-0.8B 8q/2kv x 256), fp16 KV,
and decode rows x context, reports:
  gpu_us    GPU time per call (`triton.testing.do_bench_cudagraph`: graph replay, no host cost)
  host_us   wall time per call in an unsynchronized loop (what a launch-bound step pays)
  launches  device ops per call
  GB/s      K+V bytes read / gpu time, against ~180 GB/s measured DRAM bandwidth (E-1)
Blocks of each row are scattered over the pool (shuffled ids), as on a live server.
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import torch
import triton
from torch.autograd import DeviceType  # type: ignore[attr-defined]
from torch.profiler import ProfilerActivity, profile

from bench.envinfo import ClockSampler, write_result
from ember.kv.paged import PagedKVCache, SeqChunk, build_step_inputs, paged_attention

BS = 16
LAYOUTS = {"qwen3-0.6b": (16, 8, 128), "qwen3.5-0.8b": (8, 2, 256)}


def bench_case(h: int, kvh: int, d: int, rows: int, ctx: int, kernel: bool) -> dict[str, Any]:
    nb = -(-ctx // BS)
    kv = PagedKVCache(1, rows * nb + 1, BS, kvh, d, torch.float16, "cuda")
    kv.k.normal_()
    kv.v.normal_()
    perm = torch.randperm(rows * nb, generator=torch.Generator().manual_seed(rows + ctx)).tolist()
    chunks = [SeqChunk([1], ctx - 1, perm[r * nb : (r + 1) * nb]) for r in range(rows)]
    inp = build_step_inputs(chunks, BS, "cuda", 1 << 30, decode_kernel=kernel)
    q = torch.randn(rows, h, d, device="cuda")

    def call() -> None:
        paged_attention(q, kv, 0, inp, d**-0.5)

    gpu_ms = triton.testing.do_bench_cudagraph(call, rep=200)
    for _ in range(10):
        call()
    torch.cuda.synchronize()
    n = 200
    t0 = time.perf_counter()
    for _ in range(n):
        call()
    host_us = (time.perf_counter() - t0) / n * 1e6
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        call()
        torch.cuda.synchronize()
    launches = sum(
        1 for e in prof.profiler.kineto_results.events() if e.device_type() == DeviceType.CUDA
    )
    kv_bytes = 2 * rows * ctx * kvh * d * 2
    return {
        "gpu_us": gpu_ms * 1e3,
        "host_us": host_us,
        "launches": launches,
        "kv_GBps": kv_bytes / (gpu_ms * 1e-3) / 1e9,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="+", default=[1, 8, 32])
    ap.add_argument("--ctx", type=int, nargs="+", default=[128, 400, 1000])
    a = ap.parse_args()
    results = []
    with ClockSampler() as clocks:
        for name, (h, kvh, d) in LAYOUTS.items():
            for rows in a.rows:
                for ctx in a.ctx:
                    ref = bench_case(h, kvh, d, rows, ctx, kernel=False)
                    ker = bench_case(h, kvh, d, rows, ctx, kernel=True)
                    results.append(
                        {"layout": name, "rows": rows, "ctx": ctx, "reference": ref, "kernel": ker}
                    )
                    print(
                        f"{name:13s} rows={rows:3d} ctx={ctx:5d} | gpu us ref {ref['gpu_us']:8.1f}"
                        f" ker {ker['gpu_us']:7.1f} ({ref['gpu_us'] / ker['gpu_us']:4.1f}x) | host"
                        f" us ref {ref['host_us']:7.1f} ker {ker['host_us']:6.1f} | launches"
                        f" {ref['launches']:2d}->{ker['launches']} | kernel {ker['kv_GBps']:5.1f}"
                        " GB/s"
                    )
    path = write_result("paged_attention", {"clocks": clocks.summary(), "results": results})
    print(f"clocks: {clocks.summary()}")
    print(f"raw: {path}")


if __name__ == "__main__":
    main()
