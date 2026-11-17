"""Pick the model class from a checkpoint's config.json (Qwen3 dense or Qwen3.5 hybrid)."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from ember.model.qwen3 import Qwen3Model
from ember.model.qwen3_5 import Qwen35Model


def model_type(model_dir: str | Path) -> str:
    cfg = json.loads((Path(model_dir) / "config.json").read_text())
    return str(cfg.get("text_config", cfg).get("model_type", cfg.get("model_type")))


def load_model(
    model_dir: str | Path,
    device: torch.device | str,
    dtype: torch.dtype = torch.float32,
    weight_dtype: torch.dtype | None = None,
) -> Qwen3Model | Qwen35Model:
    if model_type(model_dir).startswith("qwen3_5"):
        return Qwen35Model.from_pretrained(model_dir, device, dtype, weight_dtype)
    return Qwen3Model.from_pretrained(model_dir, device, dtype, weight_dtype)
