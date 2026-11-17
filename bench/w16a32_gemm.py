"""W16A32 Triton linear vs cuBLAS fp32 (F.linear) at Qwen3-0.6B shapes; picks tile configs.

    python -m bench.w16a32_gemm

GPU time per call: triton.testing.do_bench_cudagraph (calls captured in a CUDA graph and
replayed back to back, so the GPU never idles and clocks stay up; median). Launch overhead: wall time of
1,000 back-to-back unsynchronized calls on a tiny shape, divided by 1,000; the M3 decode step is
launch-bound (EVIDENCE E-11), so per-call host cost matters as much as GPU time.
"""

from __future__ import annotations

import time
from typing import Any

import torch
import torch.nn.functional as F
import triton
from triton.runtime.errors import OutOfResources

from bench.envinfo import ClockSampler, write_result
from ember.kernels.w16a32 import TileConfig, default_config, w16a32_linear

# (name, N, K) of Qwen3-0.6B's linears; lm_head is the tied embedding.
LINEARS = [
    ("q_proj", 2048, 1024), ("k_or_v_proj", 1024, 1024), ("o_proj", 1024, 2048),
    ("gate_or_up", 3072, 1024), ("down_proj", 1024, 3072), ("lm_head", 151936, 1024),
]  # fmt: skip
MS = [1, 2, 4, 8, 16, 64, 520]


def _pow2(m: int) -> int:
    return 1 << (m - 1).bit_length()


CANDIDATES = {
    "gemv": [TileConfig(0, bn, bk, w, 2, "gemv") for bn, bk in ((8, 256), (16, 128), (16, 256),
             (32, 64), (32, 128), (64, 64)) for w in (2, 4)],
    "small": [TileConfig(16, bn, bk, w) for bn in (16, 32, 64, 128) for bk in (64, 128)
              for w in (2, 4)],
    "mid": [TileConfig(32, 64, 64), TileConfig(32, 32, 64), TileConfig(64, 64, 32),
            TileConfig(32, 64, 32), TileConfig(16, 64, 64)],
    "large": [TileConfig(64, 64, 32), TileConfig(64, 128, 32), TileConfig(128, 64, 32),
              TileConfig(64, 64, 64), TileConfig(32, 64, 64)],
}  # fmt: skip


def _bench(fn: Any) -> float:
    """GPU time per call from CUDA-graph replay: back-to-back kernels keep the clocks up and
    exclude host launch cost (measured separately below)."""
    return float(triton.testing.do_bench_cudagraph(fn, rep=50))


def _try_bench(fn: Any) -> float | None:
    """None if the tile does not fit this GPU (64 KiB shared memory on TU117)."""
    try:
        return _bench(fn)
    except OutOfResources:
        return None


def launch_overhead_us(fn: Any, n: int = 1000) -> float:
    for _ in range(20):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    t = time.perf_counter() - t0
    torch.cuda.synchronize()
    return t / n * 1e6


def main() -> None:
    torch.manual_seed(0)
    rows: list[dict[str, Any]] = []
    with ClockSampler() as clocks:
        for name, n, k in LINEARS:
            w16 = (torch.randn(n, k, device="cuda") * 0.05).half()
            w32 = w16.float()
            for m in MS:
                x = torch.randn(m, k, device="cuda")
                t_cublas = _bench(lambda x=x, w32=w32: F.linear(x, w32))
                if m <= 8:
                    pool = [c._replace(bm=_pow2(m)) for c in CANDIDATES["gemv"]]
                    pool += CANDIDATES["small"]
                else:
                    pool = CANDIDATES["small" if m <= 16 else "mid" if m <= 64 else "large"]
                pool = [*pool, TileConfig(0, 0, 0, mode="dequant")]
                timed = [(c, _try_bench(lambda c=c, x=x, w=w16: w16a32_linear(x, w, config=c)))
                         for c in pool]  # fmt: skip
                cands = [(c, t) for c, t in timed if t is not None]
                best_cfg, t_best = min(cands, key=lambda ct: ct[1])
                dflt = default_config(m, n, k)
                t_default = _bench(lambda x=x, w=w16, c=dflt: w16a32_linear(x, w, config=c))
                w_bytes_16, w_bytes_32 = n * k * 2, n * k * 4
                row = {
                    "linear": name, "M": m, "N": n, "K": k,
                    "cublas_fp32_ms": t_cublas, "w16a32_default_ms": t_default,
                    "default_cfg": dflt._asdict(), "best_ms": t_best,
                    "best_cfg": best_cfg._asdict(),
                    "speedup_default_vs_cublas": t_cublas / t_default,
                    "cublas_GBps_weights": w_bytes_32 / (t_cublas * 1e-3) / 1e9,
                    "w16a32_GBps_weights": w_bytes_16 / (t_default * 1e-3) / 1e9,
                }  # fmt: skip
                rows.append(row)
                print(
                    f"{name:12s} M={m:4d}  cuBLAS fp32 {t_cublas * 1e3:8.1f} us  "
                    f"W16A32 default {t_default * 1e3:8.1f} us ({t_cublas / t_default:4.2f}x)  "
                    f"best {t_best * 1e3:8.1f} us {tuple(best_cfg)}"
                )
            del w16, w32
            torch.cuda.empty_cache()
        x = torch.randn(1, 1024, device="cuda")
        w16 = torch.randn(1024, 1024, device="cuda").half()
        w32 = w16.float()
        overhead = {
            "F.linear_fp32_us": launch_overhead_us(lambda: F.linear(x, w32)),
            "w16a32_linear_us": launch_overhead_us(lambda: w16a32_linear(x, w16)),
        }
    print(f"host cost per call (1x1024x1024, unsynced): {overhead}")
    path = write_result(
        "w16a32_gemm", {"rows": rows, "launch_overhead": overhead, "clocks": clocks.summary()}
    )
    print(f"clocks: {clocks.summary()}\nraw: {path}")


if __name__ == "__main__":
    main()
