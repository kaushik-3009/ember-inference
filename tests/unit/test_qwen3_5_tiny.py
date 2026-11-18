"""Our Qwen3.5 hybrid forward vs HF transformers on a tiny random model (CPU, fp32).

Covers the config parser, the text-weight loader (+1 folding of zero-centred norms), gated
attention with partial RoPE, Gated DeltaNet (grouped value heads, chunked prefill > 64 tokens,
recurrent decode, conv state), and the per-sequence hybrid state.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "Qwen3_5ForCausalLM"):
    pytest.skip("transformers without Qwen3.5", allow_module_level=True)

from ember.model.qwen3_5 import Qwen35Config, Qwen35Model  # noqa: E402

VOCAB = 256
LAYERS = ["linear_attention", "linear_attention", "full_attention", "linear_attention"]


def make_tiny_dir(out: Path) -> Path:
    """Save a tiny random Qwen3.5 (HF) checkpoint into `out`."""
    cfg = transformers.Qwen3_5TextConfig(
        vocab_size=VOCAB, hidden_size=64, intermediate_size=96, num_hidden_layers=len(LAYERS),
        layer_types=LAYERS, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16,
        linear_value_head_dim=8, linear_conv_kernel_dim=4, max_position_embeddings=512,
        rms_norm_eps=1e-6, tie_word_embeddings=True, eos_token_id=VOCAB - 1,
        rope_parameters={"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.25,
                         "mrope_section": [2, 1, 1], "mrope_interleaved": True},
    )  # fmt: skip
    torch.manual_seed(0)
    hf = transformers.Qwen3_5ForCausalLM(cfg).eval()
    # Zero-centred norms init to 0 (i.e. scale 1); perturb every norm so a wrong +1 would show.
    with torch.no_grad():
        for name, p in hf.named_parameters():
            if "norm" in name:
                p.add_(0.1 * torch.randn_like(p))
    hf.save_pretrained(out)
    return out


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return make_tiny_dir(tmp_path_factory.mktemp("tiny_qwen3_5"))


@pytest.fixture(scope="module")
def hf_model(tiny_dir: Path) -> object:
    return transformers.AutoModelForCausalLM.from_pretrained(
        tiny_dir, dtype=torch.float32, attn_implementation="eager"
    ).eval()


@pytest.fixture(scope="module")
def ours(tiny_dir: Path) -> Qwen35Model:
    return Qwen35Model.from_pretrained(tiny_dir, device="cpu", dtype=torch.float32)


def _ids(n: int, seed: int) -> list[int]:
    return torch.randint(0, VOCAB - 1, (n,), generator=torch.Generator().manual_seed(seed)).tolist()


def test_config_parsed(ours: Qwen35Model) -> None:
    c: Qwen35Config = ours.config
    assert c.attn_layers == [2]
    assert c.linear_layers == [0, 1, 3]
    assert c.rotary_dim == 8
    assert c.conv_dim == 2 * 2 * 16 + 4 * 8


@pytest.mark.parametrize("n", [1, 5, 64, 100])
def test_prefill_logits_match_hf(hf_model: object, ours: Qwen35Model, n: int) -> None:
    ids = _ids(n, n)
    with torch.inference_mode():
        expected = hf_model(torch.tensor([ids])).logits[0].float()  # type: ignore[operator]
    got = ours.forward(torch.tensor(ids), ours.new_state(128), logits_for="all")
    torch.testing.assert_close(got, expected, rtol=0, atol=1e-5)


def test_greedy_decode_matches_hf_generate(hf_model: object, ours: Qwen35Model) -> None:
    """HF generate: chunked prefill, then recurrent decode with conv/recurrent cache.
    (Explicit all-ones mask: generate otherwise infers padding from pad_token_id, and a random
    prompt can contain that id, which silently masks a token.)"""
    ids = _ids(70, 7)
    with torch.inference_mode():
        out = hf_model.generate(  # type: ignore[attr-defined]
            torch.tensor([ids]), attention_mask=torch.ones(1, len(ids), dtype=torch.long),
            max_new_tokens=20, do_sample=False, eos_token_id=None, pad_token_id=VOCAB - 1,
            output_logits=True, return_dict_in_generate=True,
        )  # fmt: skip
    want = out.sequences[0, len(ids) :].tolist()
    state = ours.new_state(128)
    logits = ours.forward(torch.tensor(ids), state)
    got = []
    for step in range(20):
        torch.testing.assert_close(logits[0], out.logits[step][0].float(), rtol=0, atol=1e-5)
        tok = int(logits[0].argmax())
        got.append(tok)
        logits = ours.forward(torch.tensor([tok]), state)
    assert got == want


@pytest.mark.parametrize("chunks", [[1] * 12, [5, 1, 6], [11, 1]])
def test_split_prompt_matches_one_shot(ours: Qwen35Model, chunks: list[int]) -> None:
    """Feeding the prompt in pieces (decode-by-decode or uneven chunks) changes only rounding:
    the conv state carries the left context and the DeltaNet state carries the prefix."""
    ids = torch.tensor(_ids(12, 3))
    full = ours.forward(ids, ours.new_state(32), logits_for="all")
    state, parts, start = ours.new_state(32), [], 0
    for n in chunks:
        parts.append(ours.forward(ids[start : start + n], state, logits_for="all"))
        start += n
    torch.testing.assert_close(torch.cat(parts), full, rtol=1e-4, atol=1e-4)
    assert state.length == 12


def test_state_size_is_constant_in_length(ours: Qwen35Model) -> None:
    c = ours.config
    s_short, s_long = ours.new_state(16), ours.new_state(512)
    rec = s_short.recurrent.numel() * 4 + s_short.conv.numel() * 4
    assert rec == c.state_bytes_per_seq
    assert s_long.num_bytes() - s_short.num_bytes() == (512 - 16) * len(c.attn_layers) * 2 * (
        c.num_kv_heads * c.head_dim * 4
    )
