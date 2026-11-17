"""Model configuration parsed from a Hugging Face `config.json` (+ `generation_config.json`)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SUPPORTED_MODEL_TYPES = ("qwen3",)


@dataclass(frozen=True)
class ModelConfig:
    model_type: str
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    tie_word_embeddings: bool
    attention_bias: bool
    max_position_embeddings: int
    eos_token_ids: tuple[int, ...]

    @property
    def num_queries_per_kv(self) -> int:
        return self.num_heads // self.num_kv_heads

    @property
    def kv_bytes_per_token(self) -> int:
        """K and V for all layers, per token, at 2 bytes per element (fp16 storage)."""
        return self.num_layers * 2 * self.num_kv_heads * self.head_dim * 2

    @classmethod
    def from_dict(cls, cfg: dict[str, Any], eos_token_ids: tuple[int, ...] = ()) -> ModelConfig:
        model_type = cfg["model_type"]
        if model_type not in SUPPORTED_MODEL_TYPES:
            raise NotImplementedError(f"model_type {model_type!r} not supported yet")

        # Newer configs nest RoPE settings under `rope_parameters`; older ones are top-level.
        rope = cfg.get("rope_parameters") or {}
        rope_theta = float(rope.get("rope_theta", cfg.get("rope_theta", 10000.0)))
        rope_type = rope.get("rope_type", "default")
        scaling = cfg.get("rope_scaling")
        if rope_type != "default" or (scaling and scaling.get("rope_type", "default") != "default"):
            raise NotImplementedError(f"RoPE scaling {rope_type!r}/{scaling!r} not supported yet")
        if cfg.get("use_sliding_window"):
            raise NotImplementedError("sliding-window attention not supported")

        num_heads = int(cfg["num_attention_heads"])
        head_dim = int(cfg.get("head_dim") or cfg["hidden_size"] // num_heads)
        num_kv_heads = int(cfg.get("num_key_value_heads", num_heads))
        if num_heads % num_kv_heads:
            raise ValueError(f"num_heads {num_heads} not divisible by num_kv_heads {num_kv_heads}")

        if not eos_token_ids:
            eos = cfg.get("eos_token_id")
            eos_token_ids = (
                tuple(eos) if isinstance(eos, list) else ((eos,) if eos is not None else ())
            )

        return cls(
            model_type=model_type,
            vocab_size=int(cfg["vocab_size"]),
            hidden_size=int(cfg["hidden_size"]),
            intermediate_size=int(cfg["intermediate_size"]),
            num_layers=int(cfg["num_hidden_layers"]),
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            rms_norm_eps=float(cfg["rms_norm_eps"]),
            rope_theta=rope_theta,
            tie_word_embeddings=bool(cfg.get("tie_word_embeddings", False)),
            attention_bias=bool(cfg.get("attention_bias", False)),
            max_position_embeddings=int(cfg["max_position_embeddings"]),
            eos_token_ids=tuple(int(t) for t in eos_token_ids),
        )

    @classmethod
    def from_dir(cls, model_dir: str | Path) -> ModelConfig:
        model_dir = Path(model_dir)
        cfg = json.loads((model_dir / "config.json").read_text())
        eos: tuple[int, ...] = ()
        gen_path = model_dir / "generation_config.json"
        if gen_path.exists():
            gen = json.loads(gen_path.read_text()).get("eos_token_id")
            if gen is not None:
                eos = tuple(gen) if isinstance(gen, list) else (gen,)
        return cls.from_dict(cfg, eos)
