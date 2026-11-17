"""Run the server: python -m ember.server --model-dir ~/models/qwen3-0.6b [--port 8000]"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch
import uvicorn

from ember.engine.engine import LLMEngine
from ember.model.qwen3 import Qwen3Model
from ember.server.app import create_app
from ember.tokenizer import Tokenizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--served-model-name", default=None)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max-batch-size", type=int, default=8)
    ap.add_argument("--max-model-len", type=int, default=1024)
    ap.add_argument("--max-concurrency", type=int, default=64)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)

    model_dir = args.model_dir.expanduser()
    model = Qwen3Model.from_pretrained(model_dir, args.device, torch.float32)
    engine = LLMEngine(model, Tokenizer(model_dir), args.max_batch_size, args.max_model_len)
    engine.start()
    app = create_app(engine, args.served_model_name or model_dir.name, args.max_concurrency)
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()
