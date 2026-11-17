"""Gated DeltaNet ("linear attention") reference ops for Qwen3.5's hybrid layers (M3.5b).

What a DeltaNet layer computes, per head, for each token t (S is a [Dk, Dv] matrix of state):

    S   <- exp(g_t) * S                                  # decay: forget a little of everything
    pred = k_t @ S                                       # what the memory currently says for k_t
    S   <- S + k_t^T (beta_t * (v_t - pred))             # delta rule: write only the *error*
    o_t  = q_t @ S                                       # read with the query

So instead of a KV cache that grows with the sequence, each layer carries a fixed-size state:
16 heads x 128 x 128 fp32 = 1 MiB per layer per sequence, whatever the context length. Plus a
tiny causal-conv1d state (the last K-1 inputs of a width-K depthwise convolution over q/k/v).

Two exact-math formulations of the same recurrence:
  * `gated_delta_rule_recurrent`: the loop above, one token at a time (decode).
  * `gated_delta_rule_chunked`: chunks of 64 tokens turned into a few matmuls via the "UT
    transform" (prefill). Same result up to fp32 rounding.
Hugging Face uses chunked for prefill and recurrent for decode; we do the same, with the same
operation order, so fp32 greedy output can match the reference exactly (ADR-0003).

Shapes: [B, T, H, D] in, like the reference; B is 1 for the single-sequence path.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def rms_norm_gated(
    x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    """RMSNorm(x) * weight, then multiplied by silu(gate). Plain weight (not zero-centred)."""
    in_dtype = x.dtype
    x32 = x.to(torch.float32)
    variance = x32.pow(2).mean(-1, keepdim=True)
    x32 = x32 * torch.rsqrt(variance + eps)
    out = weight * x32.to(in_dtype)
    out = out * F.silu(gate.to(torch.float32))
    return out.to(in_dtype)


def causal_conv1d(
    x: torch.Tensor, weight: torch.Tensor, conv_state: torch.Tensor, fresh: bool
) -> torch.Tensor:
    """Depthwise causal conv (width K) + SiLU over one sequence, updating `conv_state` in place.

    x: [C, T] (channels first, as F.conv1d wants); weight: [C, 1, K];
    conv_state: [C, K-1], the last K-1 *inputs* seen so far (zeros for a new sequence).
    fresh=True (first chunk of a sequence) uses zero left-padding, exactly as the reference
    prefill does; otherwise the stored inputs are the left context.
    """
    c, t = x.shape
    k = weight.shape[-1]
    if fresh:
        out = F.conv1d(x[None], weight, None, padding=k - 1, groups=c)[0, :, :t]
        full = F.pad(x, (k - 1, 0)) if t < k - 1 else x
    else:
        full = torch.cat([conv_state, x], dim=-1)
        out = F.conv1d(full[None], weight, None, padding=0, groups=c)[0, :, -t:]
    conv_state.copy_(full[:, -(k - 1) :])
    return F.silu(out)


def gated_delta_rule_recurrent(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Token-by-token recurrence. q, k: [B, T, H, Dk]; v: [B, T, H, Dv]; g, beta: [B, T, H];
    state: [B, H, Dk, Dv] fp32. Returns (out [B, T, H, Dv] in v's dtype, new state)."""
    in_dtype = query.dtype
    t_len = key.shape[1]
    q, k, v, b, decay = (
        x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        for x in (query, key, value, beta, g)
    )  # [B, H, T, ...]
    q = l2norm(q)
    k = l2norm(k)
    q = q / (q.shape[-1] ** 0.5)
    s = state.to(v)
    out = torch.zeros_like(v)
    for i in range(t_len):
        q_t, k_t, v_t = q[:, :, i], k[:, :, i], v[:, :, i]
        s = s * decay[:, :, i].exp()[..., None, None]
        pred = (s * k_t.unsqueeze(-1)).sum(dim=-2)  # k_t @ S
        delta = (v_t - pred) * b[:, :, i].unsqueeze(-1)
        s = s + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        out[:, :, i] = (s * q_t.unsqueeze(-1)).sum(dim=-2)
    return out.transpose(1, 2).contiguous().to(in_dtype), s


def gated_delta_rule_chunked(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunked form of the same recurrence (prefill). Same shapes as the recurrent version.

    Within a chunk of C tokens the sequential delta-rule writes are a lower-triangular linear
    system (the UT transform), solved with one triangular solve; the chunk's outputs are then
    "read the state from before the chunk" + "causal attention inside the chunk". Only the loop
    over chunks is sequential: T/64 steps instead of T.
    """
    in_dtype = query.dtype
    bsz, t_len, h, dk = key.shape
    dv = value.shape[-1]
    q, k, v, b, decay = (
        x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        for x in (query, key, value, beta, g)
    )
    q = l2norm(q)
    k = l2norm(k)
    q = q * (dk**-0.5)

    pad = (chunk_size - t_len % chunk_size) % chunk_size
    q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
    b, decay = (F.pad(x, (0, pad)) for x in (b, decay))
    n_chunks = (t_len + pad) // chunk_size

    v_beta = v * b.unsqueeze(-1)
    k_beta = k * b.unsqueeze(-1)
    q, k, k_beta, v_beta = (
        x.reshape(bsz, h, n_chunks, chunk_size, x.shape[-1]) for x in (q, k, k_beta, v_beta)
    )
    decay = decay.reshape(bsz, h, n_chunks, chunk_size)
    upper = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device).triu(1)

    cum = decay.cumsum(dim=3)  # log of the decay from the chunk start to each position
    pair = (cum.unsqueeze(4) - cum.unsqueeze(3)).masked_fill(upper, float("-inf")).exp()
    ut = (k_beta @ k.transpose(-1, -2)) * pair
    intra = (q @ k.transpose(-1, -2)) * pair
    decayed_k_beta = k_beta * cum.exp().unsqueeze(-1)
    new_v = torch.linalg.solve_triangular(ut, v_beta, upper=False, unitriangular=True)
    k_cum = torch.linalg.solve_triangular(ut, decayed_k_beta, upper=False, unitriangular=True)

    s = state.to(new_v)
    out = torch.zeros_like(new_v)
    q = q * cum.exp().unsqueeze(-1)
    k = k * (cum[..., -1:] - cum).exp().unsqueeze(-1)
    chunk_decay = cum[..., -1].exp()[..., None, None]
    for i in range(n_chunks):
        v_new = new_v[:, :, i] - k_cum[:, :, i] @ s
        out[:, :, i] = q[:, :, i] @ s + intra[:, :, i] @ v_new
        s = s * chunk_decay[:, :, i] + k[:, :, i].transpose(-1, -2) @ v_new

    out = out.reshape(bsz, h, -1, dv)[:, :, :t_len]
    return out.transpose(1, 2).to(in_dtype, memory_format=torch.contiguous_format), s
