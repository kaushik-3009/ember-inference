from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import pytest

from ember.config import ModelConfig
from ember.tokenizer import IncrementalDetokenizer, Tokenizer

QWEN3_06B = {
    "model_type": "qwen3",
    "vocab_size": 151936,
    "hidden_size": 1024,
    "intermediate_size": 3072,
    "num_hidden_layers": 28,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000,
    "rope_scaling": None,
    "tie_word_embeddings": True,
    "max_position_embeddings": 40960,
    "eos_token_id": 151645,
}


def test_qwen3_config_parsing_and_kv_size() -> None:
    c = ModelConfig.from_dict(QWEN3_06B, eos_token_ids=(151645, 151643))
    assert c.num_queries_per_kv == 2
    assert c.kv_bytes_per_token == 112 * 1024  # 28 layers x 2 x 8 heads x 128 x 2 bytes
    assert c.eos_token_ids == (151645, 151643)


def test_rope_parameters_nested_form() -> None:
    cfg = dict(QWEN3_06B)
    del cfg["rope_theta"]
    cfg["rope_parameters"] = {"rope_type": "default", "rope_theta": 5e5}
    assert ModelConfig.from_dict(cfg).rope_theta == 5e5


@pytest.mark.parametrize(
    "patch",
    [
        {"model_type": "llama4"},
        {"rope_scaling": {"rope_type": "yarn", "factor": 4.0}},
        {"use_sliding_window": True},
    ],
)
def test_unsupported_features_fail_loudly(patch: dict[str, Any]) -> None:
    with pytest.raises(NotImplementedError):
        ModelConfig.from_dict({**QWEN3_06B, **patch})


class _ByteTokenizer:
    """Each token is one byte; decoding replaces incomplete UTF-8 with U+FFFD like real tokenizers."""

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        return bytes(ids).decode("utf-8", errors="replace")


def test_incremental_detokenizer_holds_partial_utf8() -> None:
    text = "hi €𝄞!"  # 1-, 3- and 4-byte characters
    detok = IncrementalDetokenizer(cast(Tokenizer, _ByteTokenizer()))
    pieces = [detok.push(b) for b in text.encode()]
    assert "".join(pieces) == text
    assert all("�" not in p for p in pieces)
    # The 3 bytes of "€" produce output only on the last one.
    euro = text.encode().index("€".encode())
    assert pieces[euro : euro + 3] == ["", "", "€"]
