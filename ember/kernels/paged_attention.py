"""Paged decode attention: one query token per sequence, keys/values read straight from the
paged KV pool through each sequence's block table (M4, ADR-0011).

Why: the M3 reference path (`ember.kv.paged.paged_attention`) first *gathers* every row's
context into a padded [B, S, KV, D] tensor, upcasts it, then runs matmul + softmax + matmul:
~15 kernel launches per attention layer, a copy of the whole context, and tensor shapes that
change every step (so the step cannot be captured in a CUDA graph). This kernel reads the block
table and the context lengths *on the device*, so its launch shapes depend only on the batch
size and the table width.

Algorithm ("online softmax", as in FlashAttention): walk the context TILE tokens at a time and
keep the max score so far `m`, the sum of exp(score - m) `l`, and the exp-weighted sum of V
`acc`. When a tile raises the max, the old `l` and `acc` are rescaled by exp(m_old - m_new).
At the end out = acc / l. The [S] score vector is never materialised: one pass over K/V.

Split context ("flash-decoding"): with few rows there are too few (row, KV head) programs to
keep the GPU's 16 SMs busy, and each one walks its whole context serially. So the context is
cut into `parts` partitions processed by separate programs, each producing a partial
(m, l, acc); a second small kernel merges them (rescaling each by exp(m_p - m_max)). The number
of partitions is chosen from the launch shape only (rows, KV heads, table width), never from
the actual lengths, so it is fixed for a CUDA graph.

GQA: the G query heads that share a KV head are processed together, so each K/V tile is loaded
once for all G heads. Scores and the V sum are multiply-and-reduce over a [G, T, D] product.
`tl.dot` would need the G (2-4) heads padded to 16 rows: 4-8x wasted FMA work on a GPU without
tensor cores, and in the sweep (EVIDENCE E-15) it was 1.5-15x slower. It stays as `use_dot`.

Numerics: fp32 throughout (K/V upcast from fp16 on load). Differences from the reference are
summation order and the online-softmax rescaling only (fp32 rounding level).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

TILE_ELEMS = 4096  # tokens x head_dim per inner iteration (keeps K/V tiles in shared memory)
TARGET_PROGRAMS = 64  # aim for ~4 programs per SM on a 16-SM TU117


@triton.jit(do_not_specialize=["sbt_b", "part_len"])  # type: ignore[untyped-decorator]
def _paged_decode_kernel(  # type: ignore[no-untyped-def]
    q_ptr, k_ptr, v_ptr, bt_ptr, len_ptr, o_ptr, m_ptr, l_ptr,
    sq_b, sq_h, sk_tok, sk_h, sbt_b, so_b, so_h,
    scale, part_len,
    G: tl.constexpr, GP: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr,
    TILE_N: tl.constexpr, SPLIT: tl.constexpr, USE_DOT: tl.constexpr,
):  # fmt: skip
    # The partition count is the grid's third dimension, *not* a compile-time constant: as a
    # constexpr every new count compiled a new variant (~1 s, mid-serving: E-15 TTFT tail).
    b = tl.program_id(0)
    kvh = tl.program_id(1)
    part = tl.program_id(2)
    ctx = tl.load(len_ptr + b)
    lo = part * part_len
    hi = tl.minimum(ctx, lo + part_len)
    g = tl.arange(0, GP)
    gmask = g < G
    d = tl.arange(0, D)
    t = tl.arange(0, TILE_N)
    heads = kvh * G + g
    q = tl.load(q_ptr + b * sq_b + heads[:, None] * sq_h + d[None, :], mask=gmask[:, None],
                other=0.0).to(tl.float32)  # fmt: skip

    m = tl.full((GP,), float("-inf"), dtype=tl.float32)
    l_sum = tl.zeros((GP,), dtype=tl.float32)
    acc = tl.zeros((GP, D), dtype=tl.float32)
    for start in range(lo, hi, TILE_N):
        pos = start + t
        valid = pos < hi
        blk = tl.load(bt_ptr + b * sbt_b + pos // BLOCK, mask=valid, other=0).to(tl.int64)
        rows = blk * BLOCK + pos % BLOCK
        kv_off = rows[:, None] * sk_tok + kvh * sk_h + d[None, :]
        k = tl.load(k_ptr + kv_off, mask=valid[:, None], other=0.0).to(tl.float32)  # [TILE, D]
        v = tl.load(v_ptr + kv_off, mask=valid[:, None], other=0.0).to(tl.float32)
        if USE_DOT:  # heads padded to 16 rows for tl.dot
            s = tl.dot(q, tl.trans(k), input_precision="ieee") * scale  # [GP, TILE]
        else:  # multiply-and-reduce: no padding, only the G real heads
            s = tl.sum(q[:, None, :] * k[None, :, :], axis=2) * scale
        s = tl.where(valid[None, :], s, float("-inf"))
        m_new = tl.maximum(m, tl.max(s, axis=1))
        p = tl.exp(s - m_new[:, None])
        alpha = tl.exp(m - m_new)
        l_sum = l_sum * alpha + tl.sum(p, axis=1)
        if USE_DOT:
            acc = acc * alpha[:, None] + tl.dot(p, v, input_precision="ieee")
        else:
            acc = acc * alpha[:, None] + tl.sum(p[:, :, None] * v[None, :, :], axis=1)
        m = m_new
    if not SPLIT:
        out = acc / l_sum[:, None]
        tl.store(o_ptr + b * so_b + heads[:, None] * so_h + d[None, :], out, mask=gmask[:, None])
    else:
        # Partial results: [B, H, P] for m and l, [B, H, P, D] for acc (P = partitions). An
        # empty partition (lo >= ctx) leaves m = -inf, l = 0, acc = 0, and the merge ignores it.
        mh = (b * (G * tl.num_programs(1)) + heads) * tl.num_programs(2) + part
        tl.store(m_ptr + mh, m, mask=gmask)
        tl.store(l_ptr + mh, l_sum, mask=gmask)
        tl.store(o_ptr + mh[:, None] * D + d[None, :], acc, mask=gmask[:, None])


@triton.jit(do_not_specialize=["PARTS"])  # type: ignore[untyped-decorator]
def _merge_kernel(  # type: ignore[no-untyped-def]
    acc_ptr, m_ptr, l_ptr, o_ptr, so_b, so_h, H, PARTS,
    D: tl.constexpr, PP: tl.constexpr,
):  # fmt: skip
    # PARTS is a runtime value; only its power-of-two ceiling PP is compiled in (few variants).
    b = tl.program_id(0)
    h = tl.program_id(1)
    p = tl.arange(0, PP)
    pmask = p < PARTS
    d = tl.arange(0, D)
    base = (b * H + h) * PARTS
    m = tl.load(m_ptr + base + p, mask=pmask, other=float("-inf"))
    l_p = tl.load(l_ptr + base + p, mask=pmask, other=0.0)
    m_max = tl.max(m, axis=0)
    w = tl.where(pmask & (m > float("-inf")), tl.exp(m - m_max), 0.0)
    acc = tl.load(acc_ptr + (base + p)[:, None] * D + d[None, :], mask=pmask[:, None], other=0.0)
    out = tl.sum(acc * w[:, None], axis=0) / tl.sum(l_p * w, axis=0)
    tl.store(o_ptr + b * so_b + h * so_h + d, out)


def tile_tokens(head_dim: int, block_size: int, gp: int, use_dot: bool) -> int:
    """Tokens per inner iteration: K/V tiles must fit shared memory (dot) or the [G, T, D]
    product must fit registers (multiply-and-reduce)."""
    budget = TILE_ELEMS if use_dot else 2 * TILE_ELEMS // gp
    return max(block_size, min(64, budget // head_dim))


def num_parts(rows: int, kv_heads: int, max_ctx: int, tile: int) -> int:
    """Partitions per (row, KV head): enough programs to fill the GPU, each at least one tile.
    Depends only on the launch shape, so a captured graph keeps it."""
    want = -(-TARGET_PROGRAMS // max(1, rows * kv_heads))
    return max(1, min(want, -(-max_ctx // tile)))


def paged_decode_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    block_size: int,
    scale: float,
    out: torch.Tensor | None = None,
    parts: int | None = None,
    tile: int | None = None,
    use_dot: bool = False,
    num_warps: int | None = None,
) -> torch.Tensor:
    """q: [B, H, D] fp32 (one new token per sequence, its K/V already written to the pool);
    k_cache, v_cache: one layer of the pool, [num_blocks * block_size, KV, D] (fp16 or fp32);
    block_tables: [B, W] int32 or int64 (entries past a row's length are ignored);
    context_lens: [B] int32 or int64 in [1, W * block_size] (tokens visible to each row, the new one
    included). Each index dtype compiles its own kernel variants; the engine always passes
    `ember.kv.paged.DECODE_INDEX_DTYPE`. Returns [B, H, D] fp32. `parts` overrides the context split (tests)."""
    b, h, d = q.shape
    kvh = k_cache.shape[1]
    if h % kvh or d & (d - 1) or block_size & (block_size - 1) or block_size < 16:
        raise ValueError(f"unsupported shape: H={h}, KV={kvh}, D={d}, block={block_size}")
    if k_cache.stride(2) != 1 or q.stride(2) != 1:
        raise ValueError("head_dim must be contiguous")
    if out is None:
        out = torch.empty(b, h, d, device=q.device, dtype=torch.float32)
    if b == 0:
        return out
    g = h // kvh
    max_ctx = block_tables.shape[1] * block_size
    gp = max(16, triton.next_power_of_2(g)) if use_dot else triton.next_power_of_2(g)
    tile = tile or tile_tokens(d, block_size, gp, use_dot)
    n_parts = parts or num_parts(b, kvh, max_ctx, tile)
    part_len = -(-max_ctx // n_parts)
    part_len = -(-part_len // tile) * tile  # whole tiles per partition
    n_parts = -(-max_ctx // part_len)
    if n_parts > 1:
        acc = torch.empty(b, h, n_parts, d, device=q.device, dtype=torch.float32)
        m = torch.empty(b, h, n_parts, device=q.device, dtype=torch.float32)
        lsum = torch.empty_like(m)
        dst, so_b, so_h = acc, 0, 0
    else:
        m = lsum = out  # unused
        dst, so_b, so_h = out, out.stride(0), out.stride(1)
    _paged_decode_kernel[(b, kvh, n_parts)](
        q, k_cache, v_cache, block_tables, context_lens, dst, m, lsum,
        q.stride(0), q.stride(1), k_cache.stride(0), k_cache.stride(1),
        block_tables.stride(0), so_b, so_h,
        scale, part_len,
        G=g, GP=gp, D=d, BLOCK=block_size,
        TILE_N=tile, SPLIT=n_parts > 1, USE_DOT=use_dot, num_warps=num_warps or (2 if gp * d <= 512 else 4), num_stages=2,
    )  # fmt: skip
    if n_parts > 1:
        _merge_kernel[(b, h)](
            acc, m, lsum, out, out.stride(0), out.stride(1), h, n_parts,
            D=d, PP=max(16, triton.next_power_of_2(n_parts)), num_warps=4,
        )  # fmt: skip
    return out
