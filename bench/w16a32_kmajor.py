"""W16A32 with K-major weights (M4): pick tile configs per decode batch size, against the
row-major M3.5 kernel and the roofline.

    python -m bench.w16a32_kmajor [--ms 1 2 4 8 12 16 24 32]

For each M, every candidate config is timed (`do_bench_cudagraph`, GPU time) on every linear of
one Qwen3.5-0.8B decode step, and scored by the step total (each shape weighted by how often it
runs per step). The winner per M is what `default_kmajor_config` should encode. Also reported
per shape: the M3.5 row-major default, the best K-major config for that shape alone, and the
roofline max(bytes / 180 GB/s, flops / 3.3 TFLOPS) (E-1 bandwidth; TU117 fp32 FMA peak at
~1.6 GHz).
"""

from __future__ import annotations

import argparse
import itertools
from typing import Any

import torch
import triton

from bench.envinfo import ClockSampler, write_result
from ember.kernels.layout import to_kmajor
from ember.kernels.w16a32 import TileConfig, default_config, default_kmajor_config, w16a32_linear

# (name, N, K, uses per Qwen3.5-0.8B decode step)
STEP = [
    ("dn_in_qkv", 6144, 1024, 18), ("dn_in_z", 2048, 1024, 18), ("dn_in_b_or_a", 16, 1024, 36),
    ("dn_out", 1024, 2048, 18), ("attn_q", 4096, 1024, 6), ("attn_k_or_v", 512, 1024, 12),
    ("attn_o", 1024, 2048, 6), ("mlp_gate_or_up", 3584, 1024, 48), ("mlp_down", 1024, 3584, 24),
    ("lm_head", 248320, 1024, 1),
]  # fmt: skip


def candidates(m: int) -> list[TileConfig]:
    out = []
    bm = 1 << (m - 1).bit_length()
    if m <= 16:
        for bn, bk, w in itertools.product((64, 128, 256), (8, 16), (1, 2, 4)):
            if bm * bn // (32 * w) <= 128:
                out.append(TileConfig(bm, bn, bk, w, mode="r1"))
    for bmd, bn, bk, w in itertools.product((16, 32), (64, 128, 256), (16, 32), (2, 4)):
        if bmd >= m or bmd == 32:
            out.append(TileConfig(bmd, bn, bk, w, mode="kdot"))
    return out


def roofline_us(m: int, n: int, k: int) -> float:
    return max(n * k * 2 / 180e9, 2 * m * n * k / 3.3e12) * 1e6


def bench(x: torch.Tensor, w: torch.Tensor, cfg: TileConfig | None) -> float | None:
    try:
        return (
            float(triton.testing.do_bench_cudagraph(lambda: w16a32_linear(x, w, None, cfg), rep=20))
            * 1e3
        )
    except Exception:  # tile does not fit (shared memory / registers) or is invalid
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ms", type=int, nargs="+", default=[1, 2, 4, 8, 12, 16, 24, 32])
    a = ap.parse_args()
    weights = {}
    for name, n, k, _ in STEP:
        w = (torch.randn(n, k, device="cuda") * 0.05).half()
        weights[name] = (w, to_kmajor(w))
    results: list[dict[str, Any]] = []
    with ClockSampler() as clocks:
        for m in a.ms:
            x = {k: torch.randn(m, k, device="cuda") for k in {s[2] for s in STEP}}
            cands = candidates(m)
            per_cfg: dict[int, dict[str, float]] = {i: {} for i in range(len(cands))}
            rows = []
            for name, n, k, uses in STEP:
                w_row, w_k = weights[name]
                old = bench(x[k], w_row, default_config(m, n, k))
                cur = bench(x[k], w_k, default_kmajor_config(m, n, k))
                best = (float("inf"), -1)
                for i, c in enumerate(cands):
                    t = bench(x[k], w_k, c)
                    if t is not None:
                        per_cfg[i][name] = t
                        best = min(best, (t, i))
                rows.append({"shape": name, "n": n, "k": k, "uses": uses, "row_major_us": old,
                             "kmajor_default_us": cur, "best_us": best[0],
                             "best_cfg": cands[best[1]]._asdict(), "roofline_us": roofline_us(m, n, k)})  # fmt: skip
            complete = [i for i, d in per_cfg.items() if len(d) == len(STEP)]
            step_us = {i: sum(per_cfg[i][s[0]] * s[3] for s in STEP) for i in complete}
            win = min(complete, key=lambda i: step_us[i])
            total = {
                "row_major_default": sum((r["row_major_us"] or 0) * r["uses"] for r in rows),
                "kmajor_default": sum((r["kmajor_default_us"] or 0) * r["uses"] for r in rows),
                "best_single_config": step_us[win],
                "best_per_shape": sum(r["best_us"] * r["uses"] for r in rows),
                "roofline": sum(r["roofline_us"] * r["uses"] for r in rows),
            }
            results.append(
                {"m": m, "winner": cands[win]._asdict(), "step_total_us": total, "shapes": rows}
            )
            print(f"M={m:2d} step linears (ms): row-major {total['row_major_default'] / 1e3:6.2f} | "
                  f"kmajor default {total['kmajor_default'] / 1e3:6.2f} | best config "
                  f"{total['best_single_config'] / 1e3:6.2f} | best per shape "
                  f"{total['best_per_shape'] / 1e3:6.2f} | roofline {total['roofline'] / 1e3:5.2f} "
                  f"| winner {cands[win]}", flush=True)  # fmt: skip
    path = write_result("w16a32_kmajor", {"clocks": clocks.summary(), "results": results})
    print(f"clocks: {clocks.summary()}")
    print(f"raw: {path}")


if __name__ == "__main__":
    main()
