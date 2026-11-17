"""How many sequences fit in one memory budget: dense Qwen3 (KV only) vs hybrid Qwen3.5 (small KV
for 6 attention layers + a fixed 19.3 MiB DeltaNet state slot per sequence). ADR-0010.

Pure arithmetic over real request lengths (prompt + output tokens, from each model's own
loadgen run, so each model's tokenizer is used) and per-token/per-slot sizes computed from the
checkpoints' configs. Paged KV is counted block-rounded at completion (the peak per sequence).

Usage: python -m bench.hybrid_capacity --budget-mib 1024 \
         --dense ~/models/qwen3-0.6b bench/results/loadgen_<qwen3 run>.json \
         --hybrid ~/models/qwen3.5-0.8b bench/results/loadgen_<qwen3.5 run>.json
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

import torch

from ember.config import ModelConfig
from ember.kv.paged import PagedKVCache
from ember.kv.state import StateSlotPool
from ember.model.qwen3_5 import Qwen35Config


def _lengths(path: Path) -> list[int]:
    data = json.loads(path.read_text())
    return [
        int(r["prompt_tokens"]) + int(r["output_tokens"]) for r in data["per_request"] if r["ok"]
    ]


def per_seq_bytes(
    finals: list[int], kv_per_block: int, slot: int, block_size: int
) -> dict[str, float]:
    kv = statistics.fmean(math.ceil(f / block_size) * kv_per_block for f in finals)
    return {"kv_bytes": kv, "state_bytes": float(slot), "total_bytes": kv + slot}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-mib", type=float, default=1024.0)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--kv-dtype", choices=["float16", "float32"], default="float16")
    ap.add_argument("--dense", nargs=2, type=Path, metavar=("MODEL_DIR", "LOADGEN_JSON"),
                    action="append", default=[])  # fmt: skip
    ap.add_argument("--hybrid", nargs=2, type=Path, metavar=("MODEL_DIR", "LOADGEN_JSON"),
                    action="append", default=[])  # fmt: skip
    a = ap.parse_args()
    kv_dt = getattr(torch, a.kv_dtype)
    bs = a.block_size
    budget = int(a.budget_mib * 2**20)
    rows: list[dict[str, Any]] = []
    for kind, items in (("dense", a.dense), ("hybrid", a.hybrid)):
        for model_dir, result in items:
            model_dir = model_dir.expanduser()
            if kind == "dense":
                c = ModelConfig.from_dir(model_dir)
                blk = PagedKVCache.bytes_per_block(
                    c.num_layers, bs, c.num_kv_heads, c.head_dim, kv_dt
                )
                slot = 0
            else:
                h = Qwen35Config.from_dir(model_dir)
                blk = PagedKVCache.bytes_per_block(
                    len(h.attn_layers), bs, h.num_kv_heads, h.head_dim, kv_dt
                )
                slot = StateSlotPool.bytes_per_slot(
                    len(h.linear_layers), h.lin_num_v_heads, h.lin_k_dim, h.lin_v_dim,
                    h.conv_dim, h.conv_kernel, torch.float32,
                )  # fmt: skip
            finals = _lengths(result)
            per = per_seq_bytes(finals, blk, slot, bs)
            rows.append({
                "model": model_dir.name, "source": str(result), "requests": len(finals),
                "mean_tokens_per_seq": statistics.fmean(finals),
                "kv_bytes_per_token": blk // bs, "state_bytes_per_seq": slot, **per,
                "state_share": per["state_bytes"] / per["total_bytes"],
                "max_sequences_in_budget": int(budget // per["total_bytes"]),
            })  # fmt: skip
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    out = {"budget_bytes": budget, "block_size": bs, "kv_dtype": a.kv_dtype,
           "git_sha": sha.stdout.strip(), "rows": rows}  # fmt: skip
    path = (
        Path("bench/results")
        / f"hybrid_capacity_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json"
    )
    path.write_text(json.dumps(out, indent=2))
    for r in rows:
        print(f"{r['model']:>14} {Path(r['source']).name[:40]:>40}: {r['mean_tokens_per_seq']:6.0f} tok/seq,"
              f" {r['total_bytes'] / 2**20:6.1f} MiB/seq (state {r['state_share']:.0%}),"
              f" {r['max_sequences_in_budget']} seqs in {a.budget_mib:.0f} MiB")  # fmt: skip
    print(f"raw: {path}")


if __name__ == "__main__":
    main()
