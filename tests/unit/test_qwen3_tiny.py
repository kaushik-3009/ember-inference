"""Our Qwen3 forward pass vs HF transformers on a tiny randomly initialised model (CPU, fp32).

No downloads: HF builds the model from a config, we load its saved safetensors. Covers the
weight loader, every layer, the KV cache, and absolute positions under chunked prefill (I5).
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

transformers = pytest.importorskip("transformers")

from ember.generate import greedy_generate  # noqa: E402
from ember.model.qwen3 import Qwen3Model  # noqa: E402

VOCAB = 256


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    cfg = transformers.Qwen3Config(
        vocab_size=VOCAB,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=256,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        tie_word_embeddings=True,
        eos_token_id=VOCAB - 1,
    )
    torch.manual_seed(0)
    hf = transformers.Qwen3ForCausalLM(cfg).eval()
    # Random init leaves the norm weights at 1.0; perturb them so a wrong norm would show.
    with torch.no_grad():
        for name, p in hf.named_parameters():
            if "norm" in name:
                p.add_(0.1 * torch.randn_like(p))
    out = tmp_path_factory.mktemp("tiny_qwen3")
    hf.save_pretrained(out)
    return out


@pytest.fixture(scope="module")
def hf_model(tiny_dir: Path) -> object:
    return transformers.AutoModelForCausalLM.from_pretrained(
        tiny_dir, dtype=torch.float32, attn_implementation="eager"
    ).eval()


@pytest.fixture(scope="module")
def ours(tiny_dir: Path) -> Qwen3Model:
    return Qwen3Model.from_pretrained(tiny_dir, device="cpu", dtype=torch.float32)


def _hf_logits(hf_model: object, ids: list[int]) -> torch.Tensor:
    with torch.inference_mode():
        return hf_model(torch.tensor([ids])).logits[0].float()  # type: ignore[operator, no-any-return]


def test_all_position_logits_match_hf(hf_model: object, ours: Qwen3Model) -> None:
    ids = torch.randint(0, VOCAB - 1, (40,), generator=torch.Generator().manual_seed(1)).tolist()
    expected = _hf_logits(hf_model, ids)
    got = ours.forward(torch.tensor(ids), ours.new_kv_cache(64), logits_for="all")
    torch.testing.assert_close(got, expected, rtol=0, atol=1e-5)


@pytest.mark.parametrize("chunks", [[40], [1] * 40, [7, 1, 13, 19], [39, 1]])
def test_chunked_prefill_matches_one_shot(ours: Qwen3Model, chunks: list[int]) -> None:
    """Splitting the prompt into chunks must not change any logit (absolute positions, I5)."""
    ids = torch.randint(0, VOCAB - 1, (40,), generator=torch.Generator().manual_seed(2))
    full = ours.forward(ids, ours.new_kv_cache(64), logits_for="all")
    kv = ours.new_kv_cache(64)
    parts, start = [], 0
    for n in chunks:
        parts.append(ours.forward(ids[start : start + n], kv, logits_for="all"))
        start += n
    assert kv.length == 40
    torch.testing.assert_close(torch.cat(parts), full, rtol=0, atol=1e-5)


def test_greedy_matches_hf_generate(hf_model: object, ours: Qwen3Model) -> None:
    for seed in range(5):
        prompt = torch.randint(0, VOCAB - 1, (12,), generator=torch.Generator().manual_seed(seed))
        with torch.inference_mode():
            g = hf_model.generate(  # type: ignore[attr-defined]
                prompt[None],
                max_new_tokens=20,
                do_sample=False,
                eos_token_id=VOCAB - 1,
                pad_token_id=0,
            )
        expected = g[0, 12:].tolist()
        got = greedy_generate(ours, prompt.tolist(), max_new_tokens=20).tokens
        assert got == expected, f"seed {seed}"


def test_tied_lm_head_shares_storage(ours: Qwen3Model) -> None:
    assert ours.w.lm_head.data_ptr() == ours.w.embed.data_ptr()


def test_fp16_weight_storage_keeps_norms_fp32_and_stays_close(tiny_dir: Path) -> None:
    m32 = Qwen3Model.from_pretrained(tiny_dir, device="cpu", dtype=torch.float32)
    m16 = Qwen3Model.from_pretrained(
        tiny_dir, device="cpu", dtype=torch.float32, weight_dtype=torch.float16
    )
    lw = m16.w.layers[0]
    assert lw.q_proj.dtype == lw.down_proj.dtype == m16.w.embed.dtype == torch.float16
    assert lw.input_norm.dtype == lw.q_norm.dtype == m16.w.final_norm.dtype == torch.float32
    assert m16.dtype == torch.float32
    assert m16.w.num_bytes() < 0.6 * m32.w.num_bytes()
    ids = torch.arange(1, 20)
    a = m32.forward(ids, m32.new_kv_cache(32), logits_for="all")
    b = m16.forward(ids, m16.new_kv_cache(32), logits_for="all")
    assert b.dtype == torch.float32
    assert float((a - b).abs().max()) < 5e-2  # only the weights' fp16 rounding differs
