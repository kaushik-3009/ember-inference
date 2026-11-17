"""Qwen3 dense decoder: forward pass over one sequence with a contiguous KV cache (M1)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import torch
import torch.nn.functional as F

from ember.config import ModelConfig
from ember.kv.contiguous import ContiguousKVCache
from ember.model.layers import (
    RotaryEmbedding,
    apply_rope,
    causal_attention,
    rms_norm,
    swiglu_mlp,
)
from ember.weights import LayerWeights, ModelWeights, load_weights


class Qwen3Model:
    def __init__(self, config: ModelConfig, weights: ModelWeights, device: torch.device) -> None:
        self.config = config
        self.w = weights
        self.device = device
        self.dtype = weights.embed.dtype
        self.rope = RotaryEmbedding(config.head_dim, config.rope_theta, device)
        self.scaling = config.head_dim**-0.5

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.float32,
    ) -> Qwen3Model:
        device = torch.device(device)
        config = ModelConfig.from_dir(model_dir)
        return cls(config, load_weights(model_dir, config, device, dtype), device)

    def new_kv_cache(self, max_len: int) -> ContiguousKVCache:
        c = self.config
        return ContiguousKVCache(
            c.num_layers, max_len, c.num_kv_heads, c.head_dim, self.dtype, self.device
        )

    def _attention(
        self,
        layer_idx: int,
        lw: LayerWeights,
        x: torch.Tensor,
        positions: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv: ContiguousKVCache,
        start: int,
    ) -> torch.Tensor:
        c = self.config
        t = x.shape[0]
        q = F.linear(x, lw.q_proj, lw.q_bias).view(t, c.num_heads, c.head_dim)
        k = F.linear(x, lw.k_proj, lw.k_bias).view(t, c.num_kv_heads, c.head_dim)
        v = F.linear(x, lw.v_proj, lw.v_bias).view(t, c.num_kv_heads, c.head_dim)
        # Qwen3: per-head RMSNorm on q and k (over head_dim) *before* RoPE.
        q = rms_norm(q, lw.q_norm, c.rms_norm_eps)
        k = rms_norm(k, lw.k_norm, c.rms_norm_eps)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        kv.write(layer_idx, start, k, v)
        end = start + t
        k_all, v_all = kv.read(layer_idx, end)
        k_positions = torch.arange(end, device=x.device)
        out = causal_attention(q, k_all, v_all, positions, k_positions, self.scaling)
        return F.linear(out.reshape(t, c.num_heads * c.head_dim), lw.o_proj)

    @torch.inference_mode()
    def forward(
        self,
        input_ids: torch.Tensor,
        kv: ContiguousKVCache,
        logits_for: Literal["last", "all"] = "last",
    ) -> torch.Tensor:
        """Run `input_ids` ([T] int64), appending to the sequence already in `kv`.

        Positions are absolute: token i of this call has position kv.length + i (invariant I5).
        Returns fp32 logits: [1, vocab] for "last" (what decoding needs) or [T, vocab] for "all".
        """
        c = self.config
        start = kv.length
        t = input_ids.shape[0]
        positions = torch.arange(start, start + t, device=self.device)
        cos, sin = self.rope.cos_sin(positions, self.dtype)

        h = F.embedding(input_ids, self.w.embed)
        for i, lw in enumerate(self.w.layers):
            residual = h
            x = rms_norm(h, lw.input_norm, c.rms_norm_eps)
            h = residual + self._attention(i, lw, x, positions, cos, sin, kv, start)
            residual = h
            x = rms_norm(h, lw.post_attn_norm, c.rms_norm_eps)
            h = residual + swiglu_mlp(x, lw.gate_proj, lw.up_proj, lw.down_proj)
        kv.length = start + t

        if logits_for == "last":
            h = h[-1:]
        h = rms_norm(h, self.w.final_norm, c.rms_norm_eps)
        return F.linear(h, self.w.lm_head).float()
