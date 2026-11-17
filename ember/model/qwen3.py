"""Qwen3 dense decoder: forward pass over one sequence with a contiguous KV cache (M1)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import torch
import torch.nn.functional as F

from ember.config import ModelConfig
from ember.kv.batched import BatchedKVCache
from ember.kv.contiguous import ContiguousKVCache
from ember.kv.paged import PagedKVCache, StepInputs, paged_attention
from ember.kv.state import StateSlotPool
from ember.model.layers import (
    RotaryEmbedding,
    apply_rope,
    batched_causal_attention,
    causal_attention,
    linear,
    rms_norm,
    swiglu_mlp,
)
from ember.weights import LayerWeights, ModelWeights, load_weights


class Qwen3Model:
    def __init__(
        self,
        config: ModelConfig,
        weights: ModelWeights,
        device: torch.device,
        dtype: torch.dtype | None = None,
    ) -> None:
        self.config = config
        self.w = weights
        self.device = device
        self.dtype = dtype or weights.final_norm.dtype  # compute dtype (norms are stored in it)
        self.weight_dtype = weights.embed.dtype
        self.rope = RotaryEmbedding(config.head_dim, config.rope_theta, device)
        self.scaling = config.head_dim**-0.5

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.float32,
        weight_dtype: torch.dtype | None = None,
    ) -> Qwen3Model:
        """`dtype` is the compute dtype; `weight_dtype=torch.float16` stores the big matrices in
        fp16 (W16A32)."""
        device = torch.device(device)
        config = ModelConfig.from_dir(model_dir)
        w = load_weights(model_dir, config, device, dtype, weight_dtype)
        return cls(config, w, device, dtype)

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
        q = linear(x, lw.q_proj, lw.q_bias).view(t, c.num_heads, c.head_dim)
        k = linear(x, lw.k_proj, lw.k_bias).view(t, c.num_kv_heads, c.head_dim)
        v = linear(x, lw.v_proj, lw.v_bias).view(t, c.num_kv_heads, c.head_dim)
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
        return linear(out.reshape(t, c.num_heads * c.head_dim), lw.o_proj)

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

        h = F.embedding(input_ids, self.w.embed).to(self.dtype)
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
        return linear(h, self.w.lm_head).float()

    # ---- M2: naive static batching over a padded [B, T] batch -------------------------------

    def new_batched_kv_cache(self, batch_size: int, max_len: int) -> BatchedKVCache:
        c = self.config
        return BatchedKVCache(
            c.num_layers, batch_size, max_len, c.num_kv_heads, c.head_dim, self.dtype, self.device
        )

    @torch.inference_mode()
    def forward_batch(
        self, input_ids: torch.Tensor, new_lens: torch.Tensor, kv: BatchedKVCache
    ) -> torch.Tensor:
        """Append `new_lens[b]` tokens to row b (input_ids: [B, T], right-padded).

        Each row's tokens get absolute positions kv.lengths[b] + t (I5). Padding tokens are
        computed but never written to the cache and never visible as keys.
        Returns fp32 logits at each row's last valid token: [B, vocab].
        """
        c = self.config
        b, t = input_ids.shape
        start = kv.lengths
        end = start + new_lens
        t_idx = torch.arange(t, device=self.device)
        positions = start[:, None] + t_idx[None, :]  # [B, T]
        valid = t_idx[None, :] < new_lens[:, None]
        rows_v, ts_v = valid.nonzero(as_tuple=True)
        pos_v = positions[rows_v, ts_v]
        flat_v = rows_v * t + ts_v
        s = int(end.max().item())
        k_pos = torch.arange(s, device=self.device)
        # Query (b, t) sees key s iff s <= its position and s is a real token of row b.
        masked = (k_pos[None, None, :] > positions[:, :, None]) | (
            k_pos[None, None, :] >= end[:, None, None]
        )
        cos, sin = self.rope.cos_sin(positions.reshape(-1), self.dtype)

        h = F.embedding(input_ids.reshape(-1), self.w.embed).to(self.dtype)  # [B*T, hidden]
        for i, lw in enumerate(self.w.layers):
            residual = h
            x = rms_norm(h, lw.input_norm, c.rms_norm_eps)
            n = x.shape[0]
            q = linear(x, lw.q_proj, lw.q_bias).view(n, c.num_heads, c.head_dim)
            k = linear(x, lw.k_proj, lw.k_bias).view(n, c.num_kv_heads, c.head_dim)
            v = linear(x, lw.v_proj, lw.v_bias).view(n, c.num_kv_heads, c.head_dim)
            q = apply_rope(rms_norm(q, lw.q_norm, c.rms_norm_eps), cos, sin)
            k = apply_rope(rms_norm(k, lw.k_norm, c.rms_norm_eps), cos, sin)
            kv.write(i, rows_v, pos_v, k[flat_v], v[flat_v])
            out = batched_causal_attention(
                q.view(b, t, c.num_heads, c.head_dim),
                kv.k[i, :, :s],
                kv.v[i, :, :s],
                masked,
                self.scaling,
            )
            h = residual + linear(out.reshape(n, c.num_heads * c.head_dim), lw.o_proj)
            residual = h
            x = rms_norm(h, lw.post_attn_norm, c.rms_norm_eps)
            h = residual + swiglu_mlp(x, lw.gate_proj, lw.up_proj, lw.down_proj)
        kv.lengths = end

        last = h.view(b, t, -1)[torch.arange(b, device=self.device), new_lens - 1]
        last = rms_norm(last, self.w.final_norm, c.rms_norm_eps)
        return linear(last, self.w.lm_head).float()

    # ---- M3: paged KV cache, ragged token batch (ADR-0009) -----------------------------------

    def new_paged_kv_cache(
        self, num_blocks: int, block_size: int = 16, dtype: torch.dtype | None = None
    ) -> PagedKVCache:
        c = self.config
        return PagedKVCache(
            c.num_layers, num_blocks, block_size, c.num_kv_heads, c.head_dim,
            dtype or self.dtype, self.device,
        )  # fmt: skip

    def paged_kv_block_bytes(self, block_size: int, dtype: torch.dtype) -> int:
        c = self.config
        return PagedKVCache.bytes_per_block(
            c.num_layers, block_size, c.num_kv_heads, c.head_dim, dtype
        )

    state_slot_bytes = 0  # dense model: no per-sequence state besides KV

    def new_state_pool(self, num_slots: int) -> StateSlotPool | None:
        return None

    @torch.inference_mode()
    def forward_paged(
        self, inp: StepInputs, kv: PagedKVCache, states: StateSlotPool | None = None
    ) -> torch.Tensor:
        """One step over a ragged batch: prefill chunks and decode tokens mixed freely.

        Linear layers run on the flat [N, hidden] token batch (no padding). Attention runs per
        group (all decode rows together, each prefill alone): queries are scattered into a
        padded grid and each row's context is gathered from the paged pool through its block
        table (the M3 reference path; M4 replaces the gather with a kernel).
        Returns fp32 logits for `inp.logits_index`: [M, vocab].
        """
        c = self.config
        n = inp.num_tokens
        cos, sin = self.rope.cos_sin(inp.positions, self.dtype)

        h = F.embedding(inp.input_ids, self.w.embed).to(self.dtype)
        for i, lw in enumerate(self.w.layers):
            residual = h
            x = rms_norm(h, lw.input_norm, c.rms_norm_eps)
            q = linear(x, lw.q_proj, lw.q_bias).view(n, c.num_heads, c.head_dim)
            k = linear(x, lw.k_proj, lw.k_bias).view(n, c.num_kv_heads, c.head_dim)
            v = linear(x, lw.v_proj, lw.v_bias).view(n, c.num_kv_heads, c.head_dim)
            q = apply_rope(rms_norm(q, lw.q_norm, c.rms_norm_eps), cos, sin)
            k = apply_rope(rms_norm(k, lw.k_norm, c.rms_norm_eps), cos, sin)
            kv.k[i].index_copy_(0, inp.slot_mapping, k.to(kv.dtype))
            kv.v[i].index_copy_(0, inp.slot_mapping, v.to(kv.dtype))

            out = paged_attention(q, kv, i, inp, self.scaling)
            out = out.reshape(n, c.num_heads * c.head_dim)
            h = residual + linear(out, lw.o_proj)
            residual = h
            x = rms_norm(h, lw.post_attn_norm, c.rms_norm_eps)
            h = residual + swiglu_mlp(x, lw.gate_proj, lw.up_proj, lw.down_proj)

        last = rms_norm(h[inp.logits_index], self.w.final_norm, c.rms_norm_eps)
        return linear(last, self.w.lm_head).float()
