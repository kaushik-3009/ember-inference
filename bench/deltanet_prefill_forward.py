"""Whole prefill forward, Qwen3.5-0.8B (W16A32, fp16 KV): DeltaNet prefill kernel vs reference.

    python -m bench.deltanet_prefill_forward

One sequence through `forward_paged`, synchronised wall time. The two paths alternate in the
same process (model.deltanet_kernel toggled), 2 warm-up calls each, then the median of 9
interleaved pairs per prompt length. EVIDENCE E-21(c).
"""

from __future__ import annotations

import statistics
import time
from pathlib import Path
from typing import Any

import torch

from ember.kv.paged import SeqChunk, build_step_inputs
from ember.model.registry import load_model


def main() -> None:
    model: Any = load_model(Path.home() / "models/qwen3.5-0.8b", "cuda", weight_dtype=torch.float16)
    kv = model.new_paged_kv_cache(200, 16, torch.float16)
    pool = model.new_state_pool(4)

    def run(length: int) -> float:
        chunk = SeqChunk([1] * length, 0, list(range(-(-length // 16))), state_slot=0)
        inp = build_step_inputs([chunk], 16, "cuda", 8192, True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        model.forward_paged(inp, kv, pool)
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1e3

    for length in (16, 64, 128, 256, 520, 1000, 2000):
        times: dict[bool, list[float]] = {False: [], True: []}
        for flag in (False, True):
            model.deltanet_kernel = flag
            for _ in range(2):
                run(length)
        for _ in range(9):
            for flag in (False, True):
                model.deltanet_kernel = flag
                times[flag].append(run(length))
        r, k = statistics.median(times[False]), statistics.median(times[True])
        print(
            f"prefill {length:5d}: reference {r:7.1f} ms -> kernel {k:7.1f} ms "
            f"({r / k:.2f}x, -{r - k:.1f} ms)",
            flush=True,
        )


if __name__ == "__main__":
    main()
