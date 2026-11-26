"""E-26: time one swap-out + swap-in of a Qwen3.5-0.8B sequence vs recomputing it (one prefill).

Usage: python -m bench.swap_roundtrip   (model from $EMBER_MODELS/qwen3.5-0.8b, default ~/models)
"""

import os
import time

import torch

from ember.engine.scheduler import SwapOp
from ember.kv.paged import SeqChunk, build_step_inputs
from ember.kv.swap import HostSwapPool
from ember.model.qwen3_5 import Qwen35Model

dev = torch.device("cuda")
models = os.environ.get("EMBER_MODELS", os.path.expanduser("~/models"))
m = Qwen35Model.from_pretrained(
    f"{models}/qwen3.5-0.8b", device=dev, dtype=torch.float32, weight_dtype=torch.float16
)
BS = 16
kv = m.new_paged_kv_cache(80, BS, torch.float16)
st = m.new_state_pool(4)
pool = HostSwapPool(kv, st, 80, 4)


def t(fn, n=10):
    fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    ts.sort()
    return ts[len(ts) // 2] * 1e3


print(
    f"state slot {m.state_slot_bytes / 2**20:.1f} MiB, KV block "
    f"{m.paged_kv_block_bytes(BS, torch.float16) / 2**10:.0f} KiB"
)


def measure(ntok: int) -> tuple[float, float, float]:
    nb = -(-ntok // BS)
    op = SwapOp(tuple(range(nb)), tuple(range(nb)), 0, 0)
    chunk = [SeqChunk([1] * ntok, 0, list(range(nb)), state_slot=1)]

    def prefill() -> None:
        m.forward_paged(build_step_inputs(chunk, BS, dev, 8192, True), kv, st)

    return t(lambda: pool.swap_out([op])), t(lambda: pool.swap_in([op])), t(prefill, 5)


for ntok in (128, 512, 1024):
    out, inn, pre = measure(ntok)
    print(
        f"{ntok:5d} tokens: swap out {out:6.2f} ms, in {inn:6.2f} ms, total {out + inn:6.2f};"
        f" recompute (prefill) {pre:7.2f} ms"
    )
