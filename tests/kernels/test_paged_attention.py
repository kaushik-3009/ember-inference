"""Paged decode attention kernel vs an fp64 reference over the same (scattered) K/V."""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.gpu

if not torch.cuda.is_available():
    pytest.skip("needs CUDA", allow_module_level=True)

from ember.kernels.paged_attention import paged_decode_attention  # noqa: E402

BS = 16


def _case(
    lens: list[int], h: int, kvh: int, d: int, kv_dtype: torch.dtype, seed: int
) -> tuple[torch.Tensor, ...]:
    """Random pool with each row's blocks scattered (shuffled block ids), like a live server."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    nblk = [-(-n // BS) for n in lens]
    total = sum(nblk) + 3
    perm = torch.randperm(total, generator=torch.Generator().manual_seed(seed)).tolist()
    tables = torch.zeros(len(lens), max(nblk) + 2, dtype=torch.int32)  # extra cols: ignored
    i = 0
    for r, nb in enumerate(nblk):
        tables[r, :nb] = torch.tensor(perm[i : i + nb])
        i += nb
    k = torch.randn(total * BS, kvh, d, device="cuda", generator=g).to(kv_dtype)
    v = torch.randn(total * BS, kvh, d, device="cuda", generator=g).to(kv_dtype)
    q = torch.randn(len(lens), h, d, device="cuda", generator=g)
    return q, k, v, tables.cuda(), torch.tensor(lens, dtype=torch.int32, device="cuda")


def _reference(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, tables: torch.Tensor, lens: torch.Tensor,
    scale: float,
) -> torch.Tensor:  # fmt: skip
    out = torch.empty(q.shape, dtype=torch.float64, device=q.device)
    g = q.shape[1] // k.shape[1]
    for r, n in enumerate(lens.tolist()):
        pos = torch.arange(n, device=q.device)
        slots = tables[r].long()[pos // BS] * BS + pos % BS
        kr = k[slots].double().repeat_interleave(g, dim=1)  # [n, H, D]
        vr = v[slots].double().repeat_interleave(g, dim=1)
        s = torch.einsum("hd,nhd->hn", q[r].double(), kr) * scale
        out[r] = torch.einsum("hn,nhd->hd", s.softmax(-1), vr)
    return out


@pytest.mark.parametrize(
    ("h", "kvh", "d"),
    [(16, 8, 128), (8, 2, 256), (4, 4, 64), (12, 1, 128)],  # Qwen3-0.6B, Qwen3.5-0.8B, MHA, MQA
)
@pytest.mark.parametrize("kv_dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("parts", [None, 1, 3, 16])  # auto, single pass, split context
@pytest.mark.parametrize("use_dot", [False, True])
def test_matches_fp64(
    h: int, kvh: int, d: int, kv_dtype: torch.dtype, parts: int | None, use_dot: bool
) -> None:
    lens = [1, 15, 16, 17, 100, 1024, 333]  # block edges, one token, a full 1024 context
    q, k, v, tables, ctx = _case(lens, h, kvh, d, kv_dtype, seed=h * 31 + d)
    scale = d**-0.5
    got = paged_decode_attention(q, k, v, tables, ctx, BS, scale, parts=parts, use_dot=use_dot)
    ref = _reference(q, k, v, tables, ctx, scale)
    assert got.dtype == torch.float32
    torch.testing.assert_close(got.double(), ref, rtol=1e-5, atol=2e-6)


def test_reuses_out_buffer_and_ignores_padding_rows_of_the_table() -> None:
    q, k, v, tables, ctx = _case([40, 3], 16, 8, 128, torch.float16, seed=1)
    out = torch.full_like(q, float("nan"))
    got = paged_decode_attention(q, k, v, tables, ctx, BS, 0.1, out=out)
    assert got.data_ptr() == out.data_ptr()
    assert torch.isfinite(out).all()
    # Garbage in the unused table columns must not matter.
    tables2 = tables.clone()
    tables2[1, 1:] = 10_000_000
    torch.testing.assert_close(paged_decode_attention(q, k, v, tables2, ctx, BS, 0.1), got)


def test_rejects_bad_shapes() -> None:
    q, k, v, tables, ctx = _case([5], 6, 4, 128, torch.float16, seed=2)  # 6 % 4 != 0
    with pytest.raises(ValueError, match="unsupported"):
        paged_decode_attention(q, k, v, tables, ctx, BS, 0.1)


def test_step_inputs_route_decode_rows_to_the_kernel() -> None:
    """A mixed step (decode rows + a prefill) gives the same attention output with the kernel
    as with the M3 gather reference."""
    from ember.kv.paged import PagedKVCache, SeqChunk, build_step_inputs, paged_attention

    kv = PagedKVCache(1, 64, BS, 2, 256, torch.float16, "cuda")
    kv.k.normal_()
    kv.v.normal_()
    chunks = [
        SeqChunk([1], 40, [5, 9, 2]),
        SeqChunk([1, 2, 3, 4, 5], 0, [7]),  # prefill: stays on the gather path
        SeqChunk([1], 0, [11]),  # a one-token prompt is a "decode row" for attention
        SeqChunk([1], 300, list(range(20, 39))),
    ]
    ref_inp = build_step_inputs(chunks, BS, "cuda")
    ker_inp = build_step_inputs(chunks, BS, "cuda", decode_kernel=True)
    assert ker_inp.decode is not None
    assert ker_inp.decode.token_index.numel() == 3
    assert len(ker_inp.groups) == 1
    q = torch.randn(ref_inp.num_tokens, 8, 256, device="cuda")
    ref = paged_attention(q, kv, 0, ref_inp, 0.0625)
    got = paged_attention(q, kv, 0, ker_inp, 0.0625)
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)


def test_compiled_variants_do_not_grow_with_context_or_rows() -> None:
    """Eager (non-graphed) steps see a new table width and row count almost every step. If the
    partition count were a compile-time constant, each new count would JIT-compile a kernel
    mid-serving (~1 s: the E-15 TTFT tail). After one sweep of shapes, new widths and row
    counts must not compile anything new."""
    from ember.kernels import paged_attention as pa

    h, kvh, d = 8, 2, 64
    k = torch.randn(70 * BS, kvh, d, device="cuda")
    v = torch.randn_like(k)
    dev = torch.cuda.current_device()

    def sweep(rows: tuple[int, ...], widths: range) -> int:
        for b in rows:
            for w in widths:
                q = torch.randn(b, h, d, device="cuda")
                bt = torch.randint(0, 70, (b, w), device="cuda", dtype=torch.int32)
                ln = torch.full((b,), w * BS, device="cuda", dtype=torch.int32)
                pa.paged_decode_attention(q, k, v, bt, ln, BS, 0.1)
        return sum(
            len(f.device_caches[dev][0]) for f in (pa._paged_decode_kernel, pa._merge_kernel)
        )

    warm = sweep((1, 2, 3, 5), range(1, 65, 3))
    assert sweep((4, 6, 7, 9), range(2, 65, 3)) == warm


def test_eager_decode_indices_use_the_graph_dtype() -> None:
    """Triton compiles one variant per pointer dtype. Eager steps used int32 tables while CUDA
    graphs used int64, so the first eager step with a split context compiled a kernel that
    warmup had not (~1 s mid-serving, E-17). Both paths must pass DECODE_INDEX_DTYPE."""
    from ember.kv.paged import DECODE_INDEX_DTYPE, SeqChunk, build_step_inputs

    chunks = [SeqChunk([1], 300, list(range(20, 39))), SeqChunk([1], 5, [3])]
    inp = build_step_inputs(chunks, BS, "cuda", decode_kernel=True)
    assert inp.decode is not None
    assert inp.decode.block_tables.dtype == DECODE_INDEX_DTYPE
    assert inp.decode.context_lens.dtype == DECODE_INDEX_DTYPE
