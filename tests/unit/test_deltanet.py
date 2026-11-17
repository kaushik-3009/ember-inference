"""Gated DeltaNet reference ops (CPU, fp64 where it helps): the chunked and recurrent forms agree,
state carries across calls, and the conv state is exact."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from ember.model.deltanet import (
    causal_conv1d,
    gated_delta_rule_chunked,
    gated_delta_rule_recurrent,
    l2norm,
)


def _inputs(t: int, h: int = 3, dk: int = 8, dv: int = 5, seed: int = 0):  # type: ignore[no-untyped-def]
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(1, t, h, dk, generator=g, dtype=torch.float64)
    k = torch.randn(1, t, h, dk, generator=g, dtype=torch.float64)
    v = torch.randn(1, t, h, dv, generator=g, dtype=torch.float64)
    decay = -F.softplus(torch.randn(1, t, h, generator=g, dtype=torch.float64))  # <= 0
    beta = torch.rand(1, t, h, generator=g, dtype=torch.float64)
    return q, k, v, decay, beta


def _naive(q, k, v, decay, beta, s):  # type: ignore[no-untyped-def]
    """The textbook recurrence, written independently of the module under test."""
    q, k = l2norm(q), l2norm(k)
    q = q / q.shape[-1] ** 0.5
    outs = []
    for t in range(q.shape[1]):
        s = s * decay[0, t].exp()[:, None, None]
        err = v[0, t] - torch.einsum("hk,hkv->hv", k[0, t], s)
        s = s + torch.einsum("hk,hv->hkv", k[0, t], beta[0, t][:, None] * err)
        outs.append(torch.einsum("hk,hkv->hv", q[0, t], s))
    return torch.stack(outs)[None], s


@pytest.mark.parametrize("t", [1, 5, 64, 100, 130])
def test_recurrent_and_chunked_match_textbook(t: int) -> None:
    q, k, v, decay, beta = _inputs(t)
    s0 = torch.randn(1, 3, 8, 5, dtype=torch.float64) * 0.1
    want_o, want_s = _naive(q, k, v, decay, beta, s0[0])
    for fn in (gated_delta_rule_recurrent, gated_delta_rule_chunked):
        # The module computes in fp32 (like the reference); compare at fp32 accuracy.
        o, s = fn(q.float(), k.float(), v.float(), decay.float(), beta.float(), s0.float())
        torch.testing.assert_close(o.double(), want_o, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(s[0].double(), want_s, rtol=1e-4, atol=1e-4)


def test_chunked_prefill_then_recurrent_decode_equals_one_pass() -> None:
    """Prefill 70 tokens chunked, then 10 decode steps: same as running all 80 at once."""
    q, k, v, decay, beta = (x.float() for x in _inputs(80, seed=1))
    s0 = torch.zeros(1, 3, 8, 5)
    full_o, full_s = gated_delta_rule_recurrent(q, k, v, decay, beta, s0)
    o, s = gated_delta_rule_chunked(q[:, :70], k[:, :70], v[:, :70], decay[:, :70],
                                    beta[:, :70], s0)  # fmt: skip
    outs = [o]
    for t in range(70, 80):
        sl = slice(t, t + 1)
        o, s = gated_delta_rule_recurrent(q[:, sl], k[:, sl], v[:, sl], decay[:, sl],
                                          beta[:, sl], s)  # fmt: skip
        outs.append(o)
    torch.testing.assert_close(torch.cat(outs, dim=1), full_o, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(s, full_s, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("t0", [1, 2, 3, 7])
def test_causal_conv1d_incremental_is_exact(t0: int) -> None:
    c, kw, t = 6, 4, 12
    x = torch.randn(c, t)
    w = torch.randn(c, 1, kw)
    ref = F.silu(F.conv1d(x[None], w, padding=kw - 1, groups=c)[0, :, :t])
    state = torch.zeros(c, kw - 1)
    parts = [causal_conv1d(x[:, :t0], w, state, fresh=True)]
    for i in range(t0, t):
        parts.append(causal_conv1d(x[:, i : i + 1], w, state, fresh=False))
    torch.testing.assert_close(torch.cat(parts, dim=1), ref, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(state, x[:, -(kw - 1) :])
