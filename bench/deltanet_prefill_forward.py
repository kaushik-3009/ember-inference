"""Usage: python -m bench.deltanet_prefill_forward. Clean prefill forward time, Qwen3.5-0.8B W16A32: DeltaNet prefill kernel vs PyTorch reference (same process, interleaved)."""
import statistics, time, torch
from pathlib import Path
from ember.model.registry import load_model
from ember.kv.paged import SeqChunk, build_step_inputs
model = load_model(Path.home() / "models/qwen3.5-0.8b", "cuda", weight_dtype=torch.float16)
kv = model.new_paged_kv_cache(200, 16, torch.float16); pool = model.new_state_pool(4)
def run(L):
    inp = build_step_inputs([SeqChunk([1] * L, 0, list(range(-(-L // 16))), state_slot=0)], 16, "cuda", 8192, True)
    torch.cuda.synchronize(); t = time.perf_counter(); model.forward_paged(inp, kv, pool); torch.cuda.synchronize()
    return (time.perf_counter() - t) * 1e3
for L in (16, 64, 128, 256, 520, 1000, 2000):
    times = {False: [], True: []}
    for flag in (False, True):
        model.deltanet_kernel = flag
        for _ in range(2): run(L)
    for _ in range(9):
        for flag in (False, True):
            model.deltanet_kernel = flag
            times[flag].append(run(L))
    r, k = statistics.median(times[False]), statistics.median(times[True])
    print(f"prefill {L:5d}: reference {r:7.1f} ms -> kernel {k:7.1f} ms  ({r/k:.2f}x, -{r-k:.1f} ms)", flush=True)
