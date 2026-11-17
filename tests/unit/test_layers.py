"""Layer functions vs HF's Qwen3 implementations (CPU)."""

from __future__ import annotations

import pytest
import torch

qwen3 = pytest.importorskip("transformers.models.qwen3.modeling_qwen3")

from ember.model.layers import (  # noqa: E402
    RotaryEmbedding,
    apply_rope,
    causal_attention,
    rms_norm,
)


def test_rms_norm_matches_hf() -> None:
    torch.manual_seed(0)
    x = torch.randn(5, 7, 64)
    ref = qwen3.Qwen3RMSNorm(64, eps=1e-6)
    with torch.no_grad():
        ref.weight.copy_(torch.randn(64))
    torch.testing.assert_close(rms_norm(x, ref.weight.detach(), 1e-6), ref(x), rtol=0, atol=0)


def test_rope_matches_hf() -> None:
    torch.manual_seed(0)
    head_dim, theta = 128, 1_000_000.0
    positions = torch.tensor([0, 1, 2, 17, 4095, 40000])
    q = torch.randn(len(positions), 4, head_dim)
    k = torch.randn(len(positions), 2, head_dim)

    rope = RotaryEmbedding(head_dim, theta, "cpu")
    cos, sin = rope.cos_sin(positions, torch.float32)

    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float) / head_dim))
    freqs = positions[None, :, None].float() * inv_freq
    emb = torch.cat((freqs, freqs), dim=-1)
    # HF layout: [batch, heads, T, D]
    hq, hk = qwen3.apply_rotary_pos_emb(
        q.transpose(0, 1)[None], k.transpose(0, 1)[None], emb.cos(), emb.sin()
    )
    torch.testing.assert_close(apply_rope(q, cos, sin), hq[0].transpose(0, 1), rtol=0, atol=0)
    torch.testing.assert_close(apply_rope(k, cos, sin), hk[0].transpose(0, 1), rtol=0, atol=0)


def test_rope_is_relative() -> None:
    """q·k after RoPE depends only on the position difference."""
    torch.manual_seed(0)
    rope = RotaryEmbedding(64, 10000.0, "cpu")
    q = torch.randn(1, 1, 64, dtype=torch.float64)
    k = torch.randn(1, 1, 64, dtype=torch.float64)

    def score(pq: int, pk: int) -> float:
        cq, sq = rope.cos_sin(torch.tensor([pq]), torch.float64)
        ck, sk = rope.cos_sin(torch.tensor([pk]), torch.float64)
        return float((apply_rope(q, cq, sq) * apply_rope(k, ck, sk)).sum())

    assert score(10, 3) == pytest.approx(score(107, 100), rel=1e-6)


def test_gqa_attention_matches_naive_loop() -> None:
    torch.manual_seed(0)
    t, s, h, kv, d = 3, 8, 6, 2, 16
    q = torch.randn(t, h, d, dtype=torch.float64)
    k = torch.randn(s, kv, d, dtype=torch.float64)
    v = torch.randn(s, kv, d, dtype=torch.float64)
    q_pos = torch.tensor([5, 6, 7])  # the last 3 of 8 positions (decode-after-prefill shape)
    k_pos = torch.arange(s)
    out = causal_attention(q, k, v, q_pos, k_pos, d**-0.5)

    ref = torch.empty_like(out)
    for i in range(t):
        for head in range(h):
            g = head // (h // kv)
            visible = k_pos <= q_pos[i]
            w = torch.softmax((k[visible, g] @ q[i, head]) * d**-0.5, dim=0)
            ref[i, head] = w @ v[visible, g]
    torch.testing.assert_close(out, ref)
