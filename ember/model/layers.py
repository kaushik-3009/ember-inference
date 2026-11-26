"""Reference implementations of the decoder's building blocks.

These are plain PyTorch, written to match Hugging Face's operation order so the fp32 golden
tests can demand exact greedy agreement (ADR-0003/0007). Custom Triton kernels in M4 are tested
against these functions.

Shapes use a flat token dimension T (all tokens of the step, no padding); that is the layout the
paged/batched engine keeps from M3 on.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ember.quant import QWeight, qembedding, qlinear


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm over the last dim. Statistics in fp32, then scale in the input dtype (as HF)."""
    in_dtype = x.dtype
    x32 = x.to(torch.float32)
    variance = x32.pow(2).mean(-1, keepdim=True)
    x32 = x32 * torch.rsqrt(variance + eps)
    return weight * x32.to(in_dtype)


class RotaryEmbedding:
    """Default ("rotate-half") RoPE. cos/sin are computed on demand from absolute positions."""

    def __init__(self, head_dim: int, theta: float, device: torch.device | str) -> None:
        # Computed on CPU in fp32 exactly like HF, then moved, so the frequencies are bit-identical.
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float) / head_dim))
        self.inv_freq = inv_freq.to(device)
        self.head_dim = head_dim

    def cos_sin(
        self, positions: torch.Tensor, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """positions: [T] int64 -> cos, sin: [T, head_dim]."""
        freqs = positions[:, None].float() * self.inv_freq
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [T, H, D]; cos/sin: [T, D]."""
    return x * cos[:, None, :] + rotate_half(x) * sin[:, None, :]


def causal_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_positions: torch.Tensor,
    k_positions: torch.Tensor,
    scaling: float,
) -> torch.Tensor:
    """Grouped-query causal attention for one sequence.

    q: [T, H, D]; k, v: [S, KV, D] (all cached keys incl. the new ones);
    q_positions: [T]; k_positions: [S]. A query attends to keys with position <= its own.
    Returns [T, H, D].
    """
    num_heads, num_kv = q.shape[1], k.shape[1]
    group = num_heads // num_kv
    # Head h uses kv head h // group (HF's repeat_kv layout).
    k = k.repeat_interleave(group, dim=1)
    v = v.repeat_interleave(group, dim=1)
    qh, kh, vh = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)  # [H, *, D]
    scores = torch.matmul(qh, kh.transpose(1, 2)) * scaling  # [H, T, S]
    mask = k_positions[None, :] > q_positions[:, None]  # [T, S] True = masked
    scores = scores.masked_fill(mask, float("-inf"))
    probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
    return torch.matmul(probs, vh).transpose(0, 1)  # [T, H, D]


def batched_causal_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    masked: torch.Tensor,
    scaling: float,
) -> torch.Tensor:
    """Padded-batch GQA attention (M2 static batching).

    q: [B, T, H, D]; k, v: [B, S, KV, D]; masked: [B, T, S] (True = not visible).
    Returns [B, T, H, D]. Same operation order as `causal_attention`.
    """
    group = q.shape[2] // k.shape[2]
    k = k.repeat_interleave(group, dim=2)
    v = v.repeat_interleave(group, dim=2)
    qh, kh, vh = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)  # [B, H, *, D]
    scores = torch.matmul(qh, kh.transpose(2, 3)) * scaling  # [B, H, T, S]
    scores = scores.masked_fill(masked[:, None], float("-inf"))
    probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
    return torch.matmul(probs, vh).transpose(1, 2)  # [B, T, H, D]


def linear(
    x: torch.Tensor, w: torch.Tensor | QWeight, bias: torch.Tensor | None = None
) -> torch.Tensor:
    """y = x @ w.T (+ bias) in x's dtype. fp16-stored weights with fp32 activations use the
    W16A32 Triton kernel on CUDA (ADR-0007); INT8/INT4 weights (M6, ADR-0015) their own
    kernels; on CPU the weight is upcast (tests)."""
    if isinstance(w, QWeight):
        return qlinear(x, w, bias)
    if w.dtype == x.dtype:
        return F.linear(x, w, bias)
    if x.is_cuda and w.dtype == torch.float16 and x.dtype == torch.float32:
        from ember.kernels.w16a32 import w16a32_linear

        return w16a32_linear(x, w, bias)
    return F.linear(x, w.to(x.dtype), bias)


def embedding(ids: torch.Tensor, w: torch.Tensor | QWeight) -> torch.Tensor:
    """Rows of the embedding table (dequantized when it is INT8)."""
    if isinstance(w, QWeight):
        return qembedding(ids, w)
    return F.embedding(ids, w)


def swiglu_mlp(
    x: torch.Tensor, gate: torch.Tensor, up: torch.Tensor, down: torch.Tensor
) -> torch.Tensor:
    return linear(F.silu(linear(x, gate)) * linear(x, up), down)


def gqa_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    masked: torch.Tensor,
    scaling: float,
) -> torch.Tensor:
    """Padded-batch GQA attention without materialising K/V per query head (M3 paged path).

    The `group` query heads that share a KV head are stacked along the query axis, so each KV
    head is read once: scores are [B, KV, group*T, S] instead of repeating K/V to H heads.
    q: [B, T, H, D]; k, v: [B, S, KV, D]; masked: [B, T, S] (True = not visible) -> [B, T, H, D].
    """
    b, t, h, d = q.shape
    s, kvh = k.shape[1], k.shape[2]
    g = h // kvh
    qh = q.view(b, t, kvh, g, d).permute(0, 2, 3, 1, 4).reshape(b, kvh, g * t, d)
    scores = torch.matmul(qh, k.permute(0, 2, 3, 1)) * scaling  # [B, KV, g*T, S]
    scores = scores.view(b, kvh, g, t, s).masked_fill(masked[:, None, None], float("-inf"))
    probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
    out = torch.matmul(probs.view(b, kvh, g * t, s), v.permute(0, 2, 1, 3))  # [B, KV, g*T, D]
    return out.view(b, kvh, g, t, d).permute(0, 3, 1, 2, 4).reshape(b, t, h, d)
