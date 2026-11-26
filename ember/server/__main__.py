"""Run the server: python -m ember.server --model-dir ~/models/qwen3-0.6b [--port 8000]

The model class (dense Qwen3 or hybrid Qwen3.5) is picked from the checkpoint's config.json.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch
import uvicorn

from ember.engine.base import EngineBase
from ember.engine.continuous import ContinuousBatchEngine
from ember.engine.policy import POLICIES
from ember.engine.static import StaticBatchEngine
from ember.model.qwen3 import Qwen3Model
from ember.model.qwen3_5 import Qwen35Model
from ember.model.registry import load_model
from ember.quant import quantize_model
from ember.server.app import create_app
from ember.tokenizer import Tokenizer

KV_DTYPES = {"float32": torch.float32, "float16": torch.float16}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--served-model-name", default=None)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--engine", choices=["continuous", "static"], default="continuous")
    ap.add_argument("--max-model-len", type=int, default=1024)
    ap.add_argument("--max-concurrency", type=int, default=64)
    ap.add_argument("--max-batch-size", type=int, default=8, help="static engine only")
    ap.add_argument("--max-num-seqs", type=int, default=32, help="continuous: running-seq cap")
    ap.add_argument("--max-num-batched-tokens", type=int, default=None)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--kv-dtype", choices=sorted(KV_DTYPES), default="float16")
    ap.add_argument(
        "--weight-dtype", choices=[*sorted(KV_DTYPES), "int8", "int4"], default="float16",
        help="storage of the big matrices; compute is always fp32 (W16A32 for float16; int8 "
        "and int4 are weight-only quantization, M6/ADR-0015)",
    )  # fmt: skip
    ap.add_argument("--num-blocks", type=int, default=None, help="default: fill free VRAM")
    ap.add_argument(
        "--scheduling-policy", choices=list(POLICIES), default="fair",
        help="admission order: fair (default; per tenant = the request's `user` field, same "
        "as fcfs with one tenant), fcfs, or spf (shortest prompt first + aging)",
    )  # fmt: skip
    ap.add_argument(
        "--prefix-caching", "--enable-prefix-caching", dest="prefix_caching", default=True,
        action=argparse.BooleanOptionalAction,
        help="reuse the KV (and DeltaNet state snapshots) of shared prompt prefixes (M5; on "
        "by default since E-23)",
    )  # fmt: skip
    ap.add_argument(
        "--num-prefix-snapshots", type=int, default=None,
        help="hybrid models with prefix caching: DeltaNet state snapshot slots "
        "(19 MiB each on Qwen3.5-0.8B; default 2)",
    )  # fmt: skip
    ap.add_argument(
        "--preemption-mode", choices=["swap", "recompute"], default="swap",
        help="when the KV pool is full: copy a sequence's KV (and DeltaNet state) to host "
        "memory and back (default, E-26), or drop it and recompute it later",
    )  # fmt: skip
    ap.add_argument(
        "--swap-space", type=float, default=1.0,
        help="GiB of host memory for swapped-out sequences (--preemption-mode swap)",
    )  # fmt: skip
    ap.add_argument(
        "--speculative", choices=["off", "ngram"], default="off",
        help="speculative decoding for greedy requests: prompt-lookup (n-gram) drafts "
        "verified in one step (M6, ADR-0014)",
    )  # fmt: skip
    ap.add_argument(
        "--num-speculative-tokens", type=int, default=4,
        help="max draft tokens per sequence per step (--speculative)",
    )  # fmt: skip
    ap.add_argument(
        "--num-state-slots", type=int, default=None,
        help="hybrid models: DeltaNet state slots (default: max-num-seqs if it fits)",
    )  # fmt: skip
    ap.add_argument(
        "--attention", choices=["auto", "kernel", "reference"], default="auto",
        help="decode attention: Triton paged kernel (auto on CUDA) or the M3 gather reference",
    )  # fmt: skip
    ap.add_argument(
        "--cuda-graphs", choices=["auto", "on", "off"], default="auto",
        help="replay pure-decode steps from CUDA graphs (auto: on with the attention kernel)",
    )  # fmt: skip
    ap.add_argument(
        "--deltanet", choices=["auto", "kernel", "reference"], default="auto",
        help="Qwen3.5 decode rows: fused Triton DeltaNet update (auto on CUDA) or PyTorch ops",
    )  # fmt: skip
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)

    model_dir = args.model_dir.expanduser()
    quant_bits = {"int8": 8, "int4": 4}.get(args.weight_dtype)
    stored = torch.float16 if quant_bits else KV_DTYPES[args.weight_dtype]
    model = load_model(model_dir, args.device, torch.float32, weight_dtype=stored)
    if quant_bits:
        sizes = quantize_model(model, bits=quant_bits)
        logging.getLogger("ember").info(
            "weights: %s, projection/embedding matrices %.0f -> %.0f MiB", args.weight_dtype,
            sizes["bytes_before"] / 2**20, sizes["bytes_after"] / 2**20,
        )  # fmt: skip
    if isinstance(model, Qwen35Model) and args.deltanet != "auto":
        if args.deltanet == "kernel" and model.device.type != "cuda":
            raise SystemExit("the fused DeltaNet kernel needs CUDA")
        model.deltanet_kernel = args.deltanet == "kernel"
    tok = Tokenizer(model_dir)
    engine: EngineBase
    if args.engine == "static":
        if not isinstance(model, Qwen3Model):
            raise SystemExit("the static engine (M2) supports dense Qwen3 only")
        engine = StaticBatchEngine(model, tok, args.max_batch_size, args.max_model_len)
    else:
        engine = ContinuousBatchEngine(
            model, tok, max_model_len=args.max_model_len, max_num_seqs=args.max_num_seqs,
            max_num_batched_tokens=args.max_num_batched_tokens, block_size=args.block_size,
            kv_dtype=KV_DTYPES[args.kv_dtype], num_blocks=args.num_blocks,
            num_state_slots=args.num_state_slots, attention=args.attention,
            prefix_caching=args.prefix_caching,
            num_prefix_snapshots=args.num_prefix_snapshots, policy=args.scheduling_policy,
            preemption_mode=args.preemption_mode, swap_space_bytes=int(args.swap_space * 2**30),
            speculative=None if args.speculative == "off" else args.speculative,
            num_speculative_tokens=args.num_speculative_tokens,
            cuda_graphs={"auto": None, "on": True, "off": False}[args.cuda_graphs],
        )  # fmt: skip
    engine.start()
    app = create_app(engine, args.served_model_name or model_dir.name, args.max_concurrency)
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()
