"""Fused DeltaNet verify kernel (M6, ADR-0014) vs running the decode kernel one token at a time:
the verify pass returns every position's output and leaves the slots alone; the commit pass
leaves each slot exactly as if its first `count` tokens had been decoded."""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.gpu

if not torch.cuda.is_available():
    pytest.skip("needs CUDA", allow_module_level=True)

from ember.kernels.deltanet_decode import gdn_decode, gdn_verify  # noqa: E402


@pytest.mark.parametrize(("hk", "hv", "dk", "dv"), [(16, 16, 128, 128), (2, 4, 16, 8)])
@pytest.mark.parametrize("lens", [[1], [5, 2, 3], [4] * 16])
def test_verify_then_commit_matches_token_by_token(
    hk: int, hv: int, dk: int, dv: int, lens: list[int]
) -> None:
    g = torch.Generator(device="cuda").manual_seed(sum(lens) * 13 + dk)
    v = len(lens)
    num_slots = v + 2
    state = torch.randn(num_slots, hv, dk, dv, device="cuda", generator=g) * 0.1
    slots = torch.randperm(num_slots, device="cuda", generator=g)[:v]
    n = sum(lens)
    mixed = torch.randn(n, 2 * hk * dk + hv * dv, device="cuda", generator=g)
    log_decay = -torch.rand(n, hv, device="cuda", generator=g)
    beta = torch.rand(n, hv, device="cuda", generator=g)
    start = torch.tensor([sum(lens[:r]) for r in range(v)], device="cuda")
    count = torch.tensor(lens, device="cuda")

    before = state.clone()
    out = gdn_verify(mixed, log_decay, beta, start, count, slots, state, hk, dk, dv, write=False)
    assert out is not None
    assert torch.equal(state, before), "the verify pass changed a slot"

    # reference: decode token t of every chunk that has one, on a copy of the pool
    ref = before.clone()
    want = torch.empty_like(out)
    for t in range(max(lens)):
        rows = [r for r in range(v) if t < lens[r]]
        idx = torch.tensor([int(start[r]) + t for r in rows], device="cuda")
        want[idx] = gdn_decode(mixed[idx], log_decay[idx].contiguous(), beta[idx].contiguous(),
                               slots[rows], ref, hk, dk, dv)  # fmt: skip
    torch.testing.assert_close(out, want, rtol=1e-5, atol=1e-5)

    # commit: each chunk accepts a prefix of its tokens
    acc = [max(1, ln - r % 3) for r, ln in enumerate(lens)]
    ref = before.clone()
    for t in range(max(acc)):
        rows = [r for r in range(v) if t < acc[r]]
        idx = torch.tensor([int(start[r]) + t for r in rows], device="cuda")
        gdn_decode(mixed[idx], log_decay[idx].contiguous(), beta[idx].contiguous(), slots[rows],
                   ref, hk, dk, dv)  # fmt: skip
    got = before.clone()
    assert gdn_verify(mixed, log_decay, beta, start, torch.tensor(acc, device="cuda"), slots, got,
                      hk, dk, dv, write=True) is None  # fmt: skip
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)
