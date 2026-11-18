"""Fused DeltaNet decode kernel vs the PyTorch recurrent reference (one token per row), with the
state updated in place in scattered slots of a pool."""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.gpu

if not torch.cuda.is_available():
    pytest.skip("needs CUDA", allow_module_level=True)

from ember.kernels.deltanet_decode import gdn_decode  # noqa: E402
from ember.model.deltanet import gated_delta_rule_recurrent  # noqa: E402


@pytest.mark.parametrize(
    ("hk", "hv", "dk", "dv"),
    [
        (16, 16, 128, 128),
        (2, 4, 16, 8),
        (4, 8, 64, 32),
    ],  # Qwen3.5-0.8B, the tiny test model, grouped
)
@pytest.mark.parametrize("rows", [1, 5, 32])
def test_matches_recurrent_reference(hk: int, hv: int, dk: int, dv: int, rows: int) -> None:
    g = torch.Generator(device="cuda").manual_seed(rows * 7 + dk)
    num_slots = rows + 3
    state = torch.randn(num_slots, hv, dk, dv, device="cuda", generator=g) * 0.1
    slots = torch.randperm(num_slots, device="cuda", generator=g)[:rows]
    mixed = torch.randn(rows, 2 * hk * dk + hv * dv, device="cuda", generator=g)
    log_decay = -torch.rand(rows, hv, device="cuda", generator=g)
    beta = torch.rand(rows, hv, device="cuda", generator=g)

    q, k, v = torch.split(mixed, [hk * dk, hk * dk, hv * dv], dim=-1)
    q = q.reshape(rows, 1, hk, dk).repeat_interleave(hv // hk, dim=2)
    k = k.reshape(rows, 1, hk, dk).repeat_interleave(hv // hk, dim=2)
    v = v.reshape(rows, 1, hv, dv)
    want_out, want_state = gated_delta_rule_recurrent(
        q, k, v, log_decay[:, None], beta[:, None], state[slots]
    )
    untouched = [s for s in range(num_slots) if s not in set(slots.tolist())]
    before = state[untouched].clone()

    got = gdn_decode(mixed, log_decay, beta, slots, state, hk, dk, dv)
    torch.testing.assert_close(got, want_out[:, 0], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(state[slots], want_state, rtol=1e-5, atol=1e-5)
    assert torch.equal(state[untouched], before)


def test_rejects_wrong_state_shape() -> None:
    state = torch.zeros(2, 4, 16, 8, device="cuda")
    mixed = torch.zeros(1, 2 * 2 * 16 + 4 * 8, device="cuda")
    g = torch.zeros(1, 4, device="cuda")
    with pytest.raises(ValueError, match="state"):
        gdn_decode(mixed, g, g, torch.zeros(1, dtype=torch.long, device="cuda"), state, 2, 32, 8)
