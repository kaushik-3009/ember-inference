"""Chunked DeltaNet prefill kernel vs the PyTorch chunked reference (and the token-by-token
recurrence), including a non-zero starting state and prompt lengths that are not a multiple of
the chunk size."""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.gpu

if not torch.cuda.is_available():
    pytest.skip("needs CUDA", allow_module_level=True)

from ember.kernels import deltanet_prefill as dp  # noqa: E402
from ember.model.deltanet import (  # noqa: E402
    gated_delta_rule_chunked,
    gated_delta_rule_recurrent,
)


def _case(
    t: int, hk: int, hv: int, dk: int, dv: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cuda").manual_seed(seed)
    mixed = torch.randn(t, 2 * hk * dk + hv * dv, device="cuda", generator=g)
    log_decay = -torch.rand(t, hv, device="cuda", generator=g) * 0.5
    beta = torch.rand(t, hv, device="cuda", generator=g)
    state = torch.randn(hv, dk, dv, device="cuda", generator=g) * 0.1
    return mixed, log_decay, beta, state


def _reference(
    mixed: torch.Tensor, g: torch.Tensor, beta: torch.Tensor, state: torch.Tensor,
    hk: int, dk: int, dv: int, recurrent: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:  # fmt: skip
    t, hv = g.shape
    q, k, v = torch.split(mixed, [hk * dk, hk * dk, hv * dv], dim=-1)
    q = q.reshape(1, t, hk, dk).repeat_interleave(hv // hk, dim=2)
    k = k.reshape(1, t, hk, dk).repeat_interleave(hv // hk, dim=2)
    v = v.reshape(1, t, hv, dv)
    fn = gated_delta_rule_recurrent if recurrent else gated_delta_rule_chunked
    out, new_state = fn(q, k, v, g[None], beta[None], state[None].clone())
    return out[0], new_state[0]


@pytest.mark.parametrize(
    ("hk", "hv", "dk", "dv"),
    [(16, 16, 128, 128), (4, 8, 64, 32), (2, 4, 16, 16)],  # Qwen3.5-0.8B, grouped, small
)
@pytest.mark.parametrize("t", [1, 7, 64, 65, 200, 520])
def test_matches_chunked_reference(hk: int, hv: int, dk: int, dv: int, t: int) -> None:
    mixed, g, beta, state = _case(t, hk, hv, dk, dv, seed=t + dk)
    want_out, want_state = _reference(mixed, g, beta, state, hk, dk, dv)
    got_state = state.clone()
    got_out = dp.gdn_prefill(mixed, g, beta, got_state, hk, dk, dv)
    torch.testing.assert_close(got_out, want_out, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(got_state, want_state, rtol=1e-4, atol=1e-4)


def test_matches_token_by_token_recurrence() -> None:
    """The definition itself (one delta-rule write per token), not just the other chunked form."""
    hk, hv, dk, dv, t = 16, 16, 128, 128, 150
    mixed, g, beta, state = _case(t, hk, hv, dk, dv, seed=3)
    want_out, want_state = _reference(mixed, g, beta, state, hk, dk, dv, recurrent=True)
    got_state = state.clone()
    got_out = dp.gdn_prefill(mixed, g, beta, got_state, hk, dk, dv)
    torch.testing.assert_close(got_out, want_out, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(got_state, want_state, rtol=1e-4, atol=1e-4)


def test_strided_projection_rows() -> None:
    """In the model, `mixed` is a column slice of a wider matrix (row stride > row length)."""
    hk, hv, dk, dv, t = 4, 8, 64, 32, 90
    mixed, g, beta, state = _case(t, hk, hv, dk, dv, seed=5)
    wide = torch.zeros(t, mixed.shape[1] + 40, device="cuda")
    wide[:, 13 : 13 + mixed.shape[1]] = mixed
    view = wide[:, 13 : 13 + mixed.shape[1]]
    want_out, want_state = _reference(mixed, g, beta, state, hk, dk, dv)
    got_state = state.clone()
    got_out = dp.gdn_prefill(view, g, beta, got_state, hk, dk, dv)
    torch.testing.assert_close(got_out, want_out, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(got_state, want_state, rtol=1e-4, atol=1e-4)


def test_new_prompt_lengths_compile_nothing() -> None:
    """Prompt length and chunk count are runtime values (EVIDENCE E-16)."""
    hk, hv, dk, dv = 2, 4, 16, 16
    dev = torch.cuda.current_device()

    def sweep(lengths: range) -> int:
        for t in lengths:
            mixed, g, beta, state = _case(t, hk, hv, dk, dv, seed=t)
            dp.gdn_prefill(mixed, g, beta, state, hk, dk, dv)
        return sum(len(f.device_caches[dev][0]) for f in (dp._gdn_prep_kernel, dp._gdn_scan_kernel))

    warm = sweep(range(1, 300, 37))
    assert sweep(range(2, 700, 41)) == warm
