"""Chunked DeltaNet prefill: M4 Triton kernel vs the PyTorch chunked reference, one layer.

    python -m bench.deltanet_prefill

Qwen3.5-0.8B layout (16 heads, Dk = Dv = 128), one sequence, prompt lengths T. Both sides start
from the post-conv projection rows `mixed` [T, conv_dim] plus g, beta [T, H], as the model has
them, and update a recurrent state in place; the reference side includes the reshape /
transpose work the model does before calling it. Reports per layer:
  ms        median wall time per call, synchronised (prefill is GPU-bound)
  speedup   reference ms / kernel ms
  GFLOP/s   useful FLOPs (2 * T * H * Dk * Dv * 6, the delta-rule matmuls per token) / time
x18 for the 18 DeltaNet layers of Qwen3.5-0.8B.
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable
from typing import Any

import torch

from bench.envinfo import ClockSampler, write_result
from ember.kernels.deltanet_prefill import gdn_prefill
from ember.model.deltanet import gated_delta_rule_chunked

HK = HV = 16
DK = DV = 128
LAYERS = 18


def _time(fn: Callable[[], Any], iters: int = 20) -> float:
    for _ in range(3):
        fn()
    ts = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(ts)


def main() -> None:
    results = []
    with ClockSampler() as clocks:
        for t in (16, 64, 128, 256, 520, 1000, 2000):
            mixed = torch.randn(t, 2 * HK * DK + HV * DV, device="cuda")
            g = -torch.rand(t, HV, device="cuda") * 0.5
            beta = torch.rand(t, HV, device="cuda")
            state = torch.randn(HV, DK, DV, device="cuda") * 0.1

            def ref() -> None:
                q, k, v = torch.split(mixed, [HK * DK, HK * DK, HV * DV], dim=-1)
                out, new = gated_delta_rule_chunked(
                    q.reshape(1, t, HK, DK), k.reshape(1, t, HK, DK), v.reshape(1, t, HV, DV),
                    g[None], beta[None], state[None],
                )  # fmt: skip
                state.copy_(new[0])

            def ker() -> None:
                gdn_prefill(mixed, g, beta, state, HK, DK, DV)

            ref_ms, ker_ms = _time(ref), _time(ker)
            flops = 2 * t * HV * DK * DV * 6
            row = {
                "T": t,
                "ref_ms": round(ref_ms, 3),
                "kernel_ms": round(ker_ms, 3),
                "speedup": round(ref_ms / ker_ms, 2),
                "kernel_gflops": round(flops / ker_ms / 1e6, 1),
                "x18_ref_ms": round(LAYERS * ref_ms, 1),
                "x18_kernel_ms": round(LAYERS * ker_ms, 1),
            }
            results.append(row)
            print(row)
    path = write_result("deltanet_prefill", {"clocks": clocks.summary(), "results": results})
    print(path)


if __name__ == "__main__":
    main()
