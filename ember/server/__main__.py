"""Run the server: python -m ember.server --model-dir ~/models/qwen3-0.6b [--port 8000]"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch
import uvicorn

from ember.engine.base import EngineBase
from ember.engine.continuous import ContinuousBatchEngine
from ember.engine.static import StaticBatchEngine
from ember.model.qwen3 import Qwen3Model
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
        "--weight-dtype", choices=sorted(KV_DTYPES), default="float16",
        help="storage of the big matrices; compute is always fp32 (W16A32 for float16)",
    )  # fmt: skip
    ap.add_argument("--num-blocks", type=int, default=None, help="default: fill free VRAM")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)

    model_dir = args.model_dir.expanduser()
    model = Qwen3Model.from_pretrained(
        model_dir, args.device, torch.float32, weight_dtype=KV_DTYPES[args.weight_dtype]
    )
    tok = Tokenizer(model_dir)
    engine: EngineBase
    if args.engine == "static":
        engine = StaticBatchEngine(model, tok, args.max_batch_size, args.max_model_len)
    else:
        engine = ContinuousBatchEngine(
            model, tok, max_model_len=args.max_model_len, max_num_seqs=args.max_num_seqs,
            max_num_batched_tokens=args.max_num_batched_tokens, block_size=args.block_size,
            kv_dtype=KV_DTYPES[args.kv_dtype], num_blocks=args.num_blocks,
        )  # fmt: skip
    engine.start()
    app = create_app(engine, args.served_model_name or model_dir.name, args.max_concurrency)
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()
