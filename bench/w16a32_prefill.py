"""W16A32 at prefill sizes (M > 32): K-major Triton `kdot` tiles vs the M3.5 "dequant" path
(convert the fp16 weight to fp32 in slices, then cuBLAS fp32).

    python -m bench.w16a32_prefill [--ms 48 64 128 256 520 1024]

For each M, every candidate tile is timed (`do_bench`, GPU-bound) on every linear of one
Qwen3.5-0.8B prefill step, and scored by the step total (each shape weighted by how often it
runs per step). The winner per M is what `default_kmajor_config` should encode for M > 32.
"""

from __future__ import annotations

import argparse
import itertools
from typing import Any

import torch
import triton

from bench.envinfo import ClockSampler, write_result
from ember.kernels.layout import to_kmajor
from ember.kernels.w16a32 import TileConfig, w16a32_linear

# (name, N, K, uses per Qwen3.5-0.8B forward); lm_head only runs on the last token at prefill.
STEP = [
    ("dn_in_qkv", 6144, 1024, 18), ("dn_in_z", 2048, 1024, 18), ("dn_in_b_or_a", 16, 1024, 36),
    ("dn_out", 1024, 2048, 18), ("attn_q", 4096, 1024, 6), ("attn_k_or_v", 512, 1024, 12),
    ("attn_o", 1024, 2048, 6), ("mlp_gate_or_up", 3584, 1024, 48), ("mlp_down", 1024, 3584, 24),
]  # fmt: skip

DEQUANT = TileConfig(0, 0, 0, mode="dequant")


def candidates() -> list[TileConfig]:
    return [
        TileConfig(bm, bn, bk, w, mode="kdot", split_k=1)
        for bm, bn, bk, w in itertools.product((32, 64, 128), (64, 128, 256), (16, 32), (4, 8))
        if bm * bn <= 128 * 128
    ]


def bench(x: torch.Tensor, w: torch.Tensor, cfg: TileConfig) -> float | None:
    try:
        return float(triton.testing.do_bench(lambda: w16a32_linear(x, w, None, cfg), rep=40)) * 1e3
    except Exception:  # tile does not fit (shared memory / registers)
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ms", type=int, nargs="+", default=[48, 64, 128, 256, 520, 1024])
    args = ap.parse_args()
    weights = {
        name: to_kmajor((torch.randn(n, k, device="cuda") * 0.02).half())
        for name, n, k, _ in STEP
    }
    results: list[dict[str, Any]] = []
    with ClockSampler() as clocks:
        for m in args.ms:
            xs = {k: torch.randn(m, k, device="cuda") for k in {k for _, _, k, _ in STEP}}
            per: dict[str, dict[str, float | None]] = {}
            for name, _, k, _ in STEP:
                per[name] = {"dequant": bench(xs[k], weights[name], DEQUANT)}
                for c in candidates():
                    per[name][f"{c.bm}x{c.bn}x{c.bk}w{c.num_warps}"] = bench(
                        xs[k], weights[name], c
                    )
            totals = {}
            for cfg in per[STEP[0][0]]:
                ts = [per[name][cfg] for name, *_ in STEP]
                if all(t is not None for t in ts):
                    totals[cfg] = sum(t * uses for t, (*_, uses) in zip(ts, STEP, strict=True))  # type: ignore[operator]
            best = min(totals, key=totals.__getitem__)
            row = {
                "M": m,
                "dequant_step_us": round(totals["dequant"]),
                "best": best,
                "best_step_us": round(totals[best]),
                "speedup": round(totals["dequant"] / totals[best], 3),
                "per_shape_us": {
                    n: {"dequant": round(per[n]["dequant"] or 0), best: round(per[n][best] or 0)}
                    for n, *_ in STEP
                },
                "top5": sorted(totals.items(), key=lambda kv: kv[1])[:5],
            }
            results.append(row)
            print({k: v for k, v in row.items() if k != "per_shape_us"})
    print(write_result("w16a32_prefill", {"clocks": clocks.summary(), "results": results}))


if __name__ == "__main__":
    main()
