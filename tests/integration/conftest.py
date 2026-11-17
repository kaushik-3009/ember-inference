"""A real server on a tiny random model (CPU), so these tests also run in hosted CI.

The model is a 3-layer random Qwen3 (vocab 256) saved by HF; the tokenizer is byte-level BPE
with no merges, so token i <-> one byte. Token 255 is EOS.
"""

from __future__ import annotations

import contextlib
import json
import socket
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch

transformers = pytest.importorskip("transformers")
import uvicorn  # noqa: E402
from tokenizers import Tokenizer, decoders, models, pre_tokenizers  # noqa: E402

from ember.engine.base import EngineBase  # noqa: E402
from ember.engine.continuous import ContinuousBatchEngine  # noqa: E402
from ember.engine.static import StaticBatchEngine  # noqa: E402
from ember.model.qwen3 import Qwen3Model  # noqa: E402
from ember.server.app import create_app  # noqa: E402
from ember.tokenizer import Tokenizer as EmberTokenizer  # noqa: E402

VOCAB = 256
CHAT_TEMPLATE = (
    "{% for m in messages %}<|{{ m.role }}|>{{ m.content }}\n{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>{% endif %}"
)


@pytest.fixture(scope="session")
def tiny_model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("tiny_serving")
    cfg = transformers.Qwen3Config(
        vocab_size=VOCAB, hidden_size=64, intermediate_size=96, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, head_dim=32, max_position_embeddings=512,
        tie_word_embeddings=True, eos_token_id=VOCAB - 1,
    )  # fmt: skip
    torch.manual_seed(0)
    transformers.Qwen3ForCausalLM(cfg).save_pretrained(out)

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    tok = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(alphabet)}, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    tok.decoder = decoders.ByteLevel()
    tok.save(str(out / "tokenizer.json"))
    (out / "tokenizer_config.json").write_text(json.dumps({"chat_template": CHAT_TEMPLATE}))
    return out


class _ThreadServer(uvicorn.Server):
    @contextlib.contextmanager
    def capture_signals(self) -> Iterator[None]:  # signals only work in the main thread
        yield


@dataclass
class ServerHandle:
    url: str
    engine: EngineBase


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@contextlib.contextmanager
def run_server(
    model_dir: Path, engine_kind: str = "continuous", **kwargs: int
) -> Iterator[ServerHandle]:
    model = Qwen3Model.from_pretrained(model_dir, "cpu", torch.float32)
    tok = EmberTokenizer(model_dir)
    max_len = kwargs.get("max_model_len", 256)
    engine: EngineBase
    if engine_kind == "static":
        engine = StaticBatchEngine(
            model, tok, max_batch_size=kwargs.get("max_batch_size", 4), max_model_len=max_len,
            memory_budget_bytes=1 << 28,
        )  # fmt: skip
    else:
        engine = ContinuousBatchEngine(
            model, tok, max_model_len=max_len, max_num_seqs=kwargs.get("max_batch_size", 4),
            num_blocks=kwargs.get("num_blocks", 160), block_size=4,
        )  # fmt: skip
        engine.debug_checks = True
    engine.start()
    app = create_app(engine, "tiny", max_concurrency=kwargs.get("max_concurrency", 16))
    port = _free_port()
    server = _ThreadServer(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    deadline = time.monotonic() + 20
    while not server.started:
        if time.monotonic() > deadline:
            raise RuntimeError("server did not start")
        time.sleep(0.02)
    try:
        yield ServerHandle(f"http://127.0.0.1:{port}", engine)
    finally:
        server.should_exit = True
        th.join(timeout=10)
        engine.shutdown()


@pytest.fixture(scope="module", params=["continuous", "static"])
def engine_kind(request: pytest.FixtureRequest) -> str:
    return str(request.param)


@pytest.fixture(scope="module")
def server(tiny_model_dir: Path, engine_kind: str) -> Iterator[ServerHandle]:
    with run_server(tiny_model_dir) as h:
        yield h
