"""KV-cache capacity accounting: naive slab (M2) vs paged (M3), on real request lengths.

Pure arithmetic over the prompt/output token counts that a load-generator run recorded (from
each server's `usage`), so the comparison uses exactly the benchmark's requests. It answers:

- internal fragmentation of the paged cache (unused slots at the end of each sequence's last
  block);
- KV slots reserved per request: the M2 slab (prompt + max_tokens, padded to the batch's longest
  row) vs the paged cache (grows block by block);
- how many sequences a fixed KV budget holds under each scheme.

Usage: python -m bench.capacity bench/results/loadgen_<label>_chat_rinf_*.json [--block-size 16]
         [--budget-mib 250] [--static-batch 8]
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
from pathlib import Path
from typing import Any

KV_BYTES_PER_TOKEN = {"fp32": 229_376, "fp16": 114_688}  # Qwen3-0.6B: 28 layers x 2 x 8 x 128


def analyse(
    lengths: list[tuple[int, int]], block_size: int, budget: int, batch: int
) -> dict[str, Any]:
    finals = [p + o for p, o in lengths]
    paged_end = [math.ceil(f / block_size) * block_size for f in finals]
    frag = 1 - sum(finals) / sum(paged_end)
    # Time-averaged paged occupancy over each request's decode steps (block-granular growth).
    paged_avg = [
        statistics.fmean(math.ceil((p + k) / block_size) * block_size for k in range(1, o + 1))
        for p, o in lengths
    ]
    # M2 static batching: FCFS batches of `batch` rows; every row reserves the batch maximum
    # of prompt + max_tokens for the batch's whole lifetime.
    slab = []
    for i in range(0, len(finals), batch):
        group = finals[i : i + batch]
        slab += [max(group)] * len(group)
    out: dict[str, Any] = {
        "requests": len(lengths),
        "block_size": block_size,
        "mean_final_tokens": statistics.fmean(finals),
        "paged_internal_fragmentation": frag,
        "slots_per_request": {
            "m2_slab_padded": statistics.fmean(slab),
            "m2_slab_unpadded": statistics.fmean(finals),
            "paged_at_completion": statistics.fmean(paged_end),
            "paged_time_averaged": statistics.fmean(paged_avg),
        },
        "budget_bytes": budget,
        "max_sequences_in_budget": {},
    }
    for scheme, slots in out["slots_per_request"].items():
        for dt, bpt in KV_BYTES_PER_TOKEN.items():
            out["max_sequences_in_budget"][f"{scheme}/{dt}"] = int(budget // (slots * bpt))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("result", type=Path)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--budget-mib", type=float, default=250.0)
    ap.add_argument("--static-batch", type=int, default=8)
    a = ap.parse_args()
    data = json.loads(a.result.read_text())
    lengths = [
        (int(r["prompt_tokens"]), int(r["output_tokens"])) for r in data["per_request"] if r["ok"]
    ]
    res = analyse(lengths, a.block_size, int(a.budget_mib * 2**20), a.static_batch)
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    res["source"] = str(a.result)
    res["git_sha"] = sha.stdout.strip()
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
