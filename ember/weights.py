"""Load safetensors checkpoints into plain tensors (no nn.Module in the hot path).

Tensors are read one at a time straight onto the target device and cast there, so host RAM
never holds the whole checkpoint (safetensors memory-maps the file).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open

from ember.config import ModelConfig
from ember.kernels.layout import stored_matrix


@dataclass
class LayerWeights:
    input_norm: torch.Tensor  # [hidden]
    q_proj: torch.Tensor  # [heads * head_dim, hidden]   (nn.Linear layout: [out, in])
    k_proj: torch.Tensor  # [kv_heads * head_dim, hidden]
    v_proj: torch.Tensor  # [kv_heads * head_dim, hidden]
    o_proj: torch.Tensor  # [hidden, heads * head_dim]
    q_norm: torch.Tensor  # [head_dim]
    k_norm: torch.Tensor  # [head_dim]
    post_attn_norm: torch.Tensor  # [hidden]
    gate_proj: torch.Tensor  # [intermediate, hidden]
    up_proj: torch.Tensor  # [intermediate, hidden]
    down_proj: torch.Tensor  # [hidden, intermediate]
    q_bias: torch.Tensor | None = None
    k_bias: torch.Tensor | None = None
    v_bias: torch.Tensor | None = None


@dataclass
class ModelWeights:
    embed: torch.Tensor  # [vocab, hidden]
    layers: list[LayerWeights]
    final_norm: torch.Tensor  # [hidden]
    lm_head: torch.Tensor  # [vocab, hidden]; the same tensor object as `embed` when tied

    def num_bytes(self) -> int:
        seen: set[int] = set()
        total = 0
        tensors: list[torch.Tensor] = [self.embed, self.final_norm, self.lm_head]
        for layer in self.layers:
            tensors.extend(t for t in vars(layer).values() if isinstance(t, torch.Tensor))
        for t in tensors:
            if t.data_ptr() not in seen:
                seen.add(t.data_ptr())
                total += t.numel() * t.element_size()
        return total


def _checkpoint_files(model_dir: Path) -> list[Path]:
    files = sorted(model_dir.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no .safetensors files in {model_dir}")
    return files


def load_weights(
    model_dir: str | Path,
    config: ModelConfig,
    device: torch.device | str,
    dtype: torch.dtype,
    weight_dtype: torch.dtype | None = None,
) -> ModelWeights:
    """Load a checkpoint. Norm weights (and biases) are stored in `dtype` (the compute dtype);
    the big matrices (projections, MLP, embedding / lm_head) in `weight_dtype` (default: same).
    fp16 storage with fp32 compute is W16A32 (ADR-0007): half the memory, ~lossless for bf16
    checkpoints (EVIDENCE E-12)."""
    model_dir = Path(model_dir)
    weight_dtype = weight_dtype or dtype

    def is_matrix(name: str) -> bool:
        return name.endswith(".weight") and (
            "_proj." in name or "embed_tokens" in name or name == "lm_head.weight"
        )

    tensors: dict[str, torch.Tensor] = {}
    for path in _checkpoint_files(model_dir):
        with safe_open(str(path), framework="pt", device=str(device)) as f:
            for name in f.keys():  # noqa: SIM118 (safe_open is not a dict)
                if name == "lm_head.weight" and config.tie_word_embeddings:
                    # Tied checkpoints may still store a copy; HF ignores it in favour of the
                    # embedding. For Qwen3-0.6B we verified the copy is bit-identical.
                    continue
                if name.startswith(("visual.", "mtp.")):
                    continue
                t = f.get_tensor(name)
                tensors[name] = (
                    stored_matrix(t, weight_dtype, dtype) if is_matrix(name) else t.to(dtype)
                )

    def take(name: str) -> torch.Tensor:
        try:
            return tensors.pop(name)
        except KeyError:
            raise KeyError(f"missing tensor {name!r} in {model_dir}") from None

    def maybe(name: str) -> torch.Tensor | None:
        return tensors.pop(name, None)

    layers = []
    for i in range(config.num_layers):
        p = f"model.layers.{i}."
        layers.append(
            LayerWeights(
                input_norm=take(p + "input_layernorm.weight"),
                q_proj=take(p + "self_attn.q_proj.weight"),
                k_proj=take(p + "self_attn.k_proj.weight"),
                v_proj=take(p + "self_attn.v_proj.weight"),
                o_proj=take(p + "self_attn.o_proj.weight"),
                q_norm=take(p + "self_attn.q_norm.weight"),
                k_norm=take(p + "self_attn.k_norm.weight"),
                post_attn_norm=take(p + "post_attention_layernorm.weight"),
                gate_proj=take(p + "mlp.gate_proj.weight"),
                up_proj=take(p + "mlp.up_proj.weight"),
                down_proj=take(p + "mlp.down_proj.weight"),
                q_bias=maybe(p + "self_attn.q_proj.bias"),
                k_bias=maybe(p + "self_attn.k_proj.bias"),
                v_bias=maybe(p + "self_attn.v_proj.bias"),
            )
        )
    embed = take("model.embed_tokens.weight")
    final_norm = take("model.norm.weight")
    lm_head = embed if config.tie_word_embeddings else take("lm_head.weight")

    if tensors:
        raise ValueError(f"unused tensors in checkpoint: {sorted(tensors)[:10]}")
    return ModelWeights(embed=embed, layers=layers, final_norm=final_norm, lm_head=lm_head)
