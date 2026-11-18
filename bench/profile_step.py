"""Where does an M3 engine step's time go? Wall time vs GPU busy time, per phase.

    python -m bench.profile_step [--iters 20] [--kv-dtype float16] [--weight-dtype float16]

For each step shape (decode rows x context, a prefill alone, decode + prefill mixed) it runs the
same phases as `ContinuousBatchEngine.step`:

  build   build_step_inputs on the host (incl. host->device copies), synchronized
  forward model.forward_paged, synchronized
  sample  sampler + .tolist() (the device->host sync the engine does every step)

plus the M2 static decode step (`forward_batch`) at the same shapes, for comparison,

and reports the mean wall time of each. GPU busy time comes from the profiler's raw kineto
device records: one record per kernel/memcpy/memset, summed, so nested ops are never counted
twice (the bug that retired the M1 profiling script). `gpu_busy_frac = gpu_ms / wall_ms`; a low
fraction means the GPU waits on the host (Python + launch overhead).
"""

from __future__ import annotations

import argparse
import statistics
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from torch.autograd import DeviceType  # type: ignore[attr-defined]
from torch.profiler import ProfilerActivity, profile

from bench.envinfo import ClockSampler, write_result
from ember.engine.cuda_graphs import DecodeGraphs
from ember.kv.paged import SeqChunk, build_step_inputs
from ember.model.qwen3 import Qwen3Model
from ember.model.registry import load_model
from ember.sampling import SamplerState, SamplingParams, sample

BS = 16


def shapes(max_ctx: int) -> list[tuple[str, list[tuple[int, int]]]]:
    """name -> list of (start, n_tokens) chunks."""
    out: list[tuple[str, list[tuple[int, int]]]] = []
    for rows in (1, 4, 8, 13):
        for ctx in (128, 400):
            out.append((f"decode rows={rows} ctx={ctx}", [(ctx - 1, 1)] * rows))
    out.append(("prefill 520", [(0, 520)]))
    out.append(("decode 8x400 + prefill 520", [(399, 1)] * 8 + [(0, 520)]))
    out.append(("decode 8x400 + prefill 128", [(399, 1)] * 8 + [(0, 128)]))
    return [s for s in out if all(a + n <= max_ctx for a, n in s[1])]


def run_shape(
    model: Any,
    kv: Any,
    chunks_spec: list[tuple[int, int]],
    iters: int,
    states_pool: Any = None,
    decode_kernel: bool = False,
    graphs: DecodeGraphs | None = None,
) -> dict[str, Any]:
    dev = model.device
    nb_per = -(-max(a + n for a, n in chunks_spec) // BS)
    hybrid = states_pool is not None  # Qwen3.5: each row owns a DeltaNet state slot
    chunks = [
        SeqChunk([1] * n, a, list(range(i * nb_per, (i + 1) * nb_per)),
                 state_slot=i if hybrid else -1)
        for i, (a, n) in enumerate(chunks_spec)
    ]  # fmt: skip
    states = [SamplerState.create(SamplingParams(temperature=0), dev) for _ in chunks]
    seen = [[1]] * len(chunks)
    graphed = graphs is not None and graphs.eligible(chunks)

    def run_forward(inp: Any) -> torch.Tensor:
        if graphed:
            assert graphs is not None
            return graphs.run(chunks)  # fills the static inputs itself: "build" is inside
        out: torch.Tensor = model.forward_paged(inp, kv, states_pool)
        return out

    def build() -> Any:
        return None if graphed else build_step_inputs(chunks, BS, dev, 8192, decode_kernel)

    def forward() -> torch.Tensor:
        return run_forward(build())

    def step(times: dict[str, list[float]] | None) -> None:
        t0 = time.perf_counter()
        inp = build()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        logits = run_forward(inp)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        sample(logits, states, seen).tolist()
        t3 = time.perf_counter()
        if times is not None:
            times["build"].append((t1 - t0) * 1e3)
            times["forward"].append((t2 - t1) * 1e3)
            times["sample"].append((t3 - t2) * 1e3)

    for _ in range(3):
        step(None)
    times: dict[str, list[float]] = defaultdict(list)
    for _ in range(iters):
        step(times)

    # Unsynchronized, as the engine runs it (only .tolist() syncs).
    def free_step() -> None:
        sample(forward(), states, seen).tolist()

    return (
        {"cuda_graph": graphed}
        | {
            "phases_ms_mean": {k: statistics.fmean(v) for k, v in times.items()},
            "phases_ms_min": {k: min(v) for k, v in times.items()},
        }
        | measure(free_step, iters)
    )


def measure(free_step: Callable[[], None], iters: int) -> dict[str, Any]:
    """Unsynchronized wall time per step, and GPU busy time from the raw device records."""
    for _ in range(3):
        free_step()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        free_step()
    wall_free = (time.perf_counter() - t0) / iters * 1e3
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(iters):
            free_step()
        torch.cuda.synchronize()
    dev_events = [
        e for e in prof.profiler.kineto_results.events() if e.device_type() == DeviceType.CUDA
    ]
    per_kernel: dict[str, float] = defaultdict(float)
    for e in dev_events:
        per_kernel[e.name()[:70]] += e.duration_ns() / 1e6 / iters
    gpu_ms = sum(per_kernel.values())
    top = sorted(per_kernel.items(), key=lambda kv_: -kv_[1])[:8]
    return {
        "wall_ms_unsynced": wall_free,
        "gpu_busy_ms": gpu_ms,
        "gpu_busy_frac": gpu_ms / wall_free,
        "device_ops_per_step": len(dev_events) / iters,
        "top_device_ops_ms": [{"name": n, "ms": round(t, 3)} for n, t in top],
    }


def run_static(model: Qwen3Model, rows: int, ctx: int, iters: int) -> dict[str, Any]:
    """The M2 decode step (forward_batch over a contiguous slab), for comparison."""
    dev = model.device
    kv = model.new_batched_kv_cache(rows, ctx + 1)
    ids = torch.ones(rows, 1, dtype=torch.long, device=dev)
    ones = torch.ones(rows, dtype=torch.long, device=dev)
    start = torch.full((rows,), ctx - 1, dtype=torch.long, device=dev)
    states = [SamplerState.create(SamplingParams(temperature=0), dev) for _ in range(rows)]
    seen = [[1]] * rows

    def free_step() -> None:
        kv.lengths = start.clone()
        sample(model.forward_batch(ids, ones, kv), states, seen).tolist()

    r = measure(free_step, iters)
    del free_step  # drops the slab with it
    torch.cuda.empty_cache()
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=Path.home() / "models/qwen3-0.6b")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--kv-dtype", choices=["float16", "float32"], default="float16")
    ap.add_argument("--weight-dtype", choices=["float16", "float32"], default="float16")
    ap.add_argument("--attention", choices=["kernel", "reference"], default="kernel")
    ap.add_argument("--cuda-graphs", action="store_true", help="replay decode-only shapes")
    ap.add_argument("--deltanet", choices=["kernel", "reference"], default="kernel")
    a = ap.parse_args()
    model = load_model(
        a.model_dir, "cuda", torch.float32, weight_dtype=getattr(torch, a.weight_dtype)
    )
    if hasattr(model, "deltanet_kernel"):
        model.deltanet_kernel = a.deltanet == "kernel"
    kv_dtype = getattr(torch, a.kv_dtype)
    max_ctx = 600
    nb = 14 * (-(-max_ctx // BS))  # 14 rows' worth; +1 scratch block / slot for graph padding
    kv = model.new_paged_kv_cache(nb + 1, BS, kv_dtype)
    states_pool = model.new_state_pool(15)  # None for the dense model
    graphs = None
    if a.cuda_graphs:
        graphs = DecodeGraphs(model, kv, states_pool, BS, max_ctx, 13, nb, 14)
    results = {}
    with ClockSampler() as clocks:
        for name, spec in shapes(max_ctx):
            r = run_shape(model, kv, spec, a.iters, states_pool, a.attention == "kernel", graphs)
            results[name] = r
            ph = r["phases_ms_mean"]
            print(
                f"{name:30s} build {ph['build']:5.1f}  forward {ph['forward']:6.1f}  "
                f"sample {ph['sample']:5.1f}  | unsynced wall {r['wall_ms_unsynced']:6.1f}  "
                f"gpu {r['gpu_busy_ms']:6.1f} ({r['gpu_busy_frac']:.0%})  "
                f"ops {r['device_ops_per_step']:.0f}"
            )
        del kv, states_pool, graphs
        torch.cuda.empty_cache()
        static_rows = (1, 8) if isinstance(model, Qwen3Model) else ()  # M2 path: Qwen3 only
        for rows in static_rows:
            for ctx in (128, 400):
                assert isinstance(model, Qwen3Model)
                name = f"M2 static decode rows={rows} ctx={ctx}"
                r = run_static(model, rows, ctx, a.iters)
                results[name] = r
                print(
                    f"{name:38s} unsynced wall {r['wall_ms_unsynced']:6.1f}  "
                    f"gpu {r['gpu_busy_ms']:6.1f} ({r['gpu_busy_frac']:.0%})  "
                    f"ops {r['device_ops_per_step']:.0f}"
                )
    path = write_result(
        "profile_step",
        {"args": vars(a) | {"model_dir": str(a.model_dir)}, "clocks": clocks.summary(),
         "results": results},
    )  # fmt: skip
    print(f"clocks: {clocks.summary()}")
    print(f"raw: {path}")


if __name__ == "__main__":
    main()
