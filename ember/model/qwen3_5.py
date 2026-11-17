"""Qwen3.5 hybrid decoder (text only): Gated DeltaNet + gated full attention (M3.5b, ADR-0010).

Layer pattern (0.8B): [DeltaNet, DeltaNet, DeltaNet, Attention] x 6. Differences from Qwen3:
  * 3 of every 4 layers are Gated DeltaNet (see ember/model/deltanet.py): a fixed-size
    recurrent state per sequence instead of a growing KV cache.
  * Full-attention layers: q_proj also emits a per-head output gate (out * sigmoid(gate)),
    head_dim 256, and RoPE on only the first 64 of the 256 dims ("partial rotary", theta 1e7).
    The checkpoint's RoPE is "interleaved mRoPE" (for images/video); for text all three position
    axes are equal and it reduces exactly to 1-D RoPE, which is what we implement.
  * RMSNorm weights are zero-centred: y = norm(x) * (1 + w). We fold the +1 in at load time.
  * The checkpoint also holds a vision tower (`model.visual.*`) and a multi-token-prediction head
    (`mtp.*`); both are skipped.

This module is the single-sequence reference (like M1's Qwen3Model.forward): correctness first,
checked against Hugging Face fp32 golden fixtures. Batched serving is M3.5c.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn.functional as F
from safetensors import safe_open

from ember.kv.contiguous import ContiguousKVCache
from ember.model.deltanet import (
    causal_conv1d,
    gated_delta_rule_chunked,
    gated_delta_rule_recurrent,
    rms_norm_gated,
)
from ember.model.layers import (
    RotaryEmbedding,
    causal_attention,
    linear,
    rms_norm,
    rotate_half,
    swiglu_mlp,
)

LINEAR, FULL = "linear_attention", "full_attention"


@dataclass(frozen=True)
class Qwen35Config:
    model_type: str
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_layers: int
    layer_types: tuple[str, ...]
    # full attention
    num_heads: int
    num_kv_heads: int
    head_dim: int
    rotary_dim: int
    rope_theta: float
    # Gated DeltaNet
    lin_num_k_heads: int
    lin_num_v_heads: int
    lin_k_dim: int
    lin_v_dim: int
    conv_kernel: int
    rms_norm_eps: float
    tie_word_embeddings: bool
    max_position_embeddings: int
    eos_token_ids: tuple[int, ...]

    @property
    def attn_layers(self) -> list[int]:
        return [i for i, t in enumerate(self.layer_types) if t == FULL]

    @property
    def linear_layers(self) -> list[int]:
        return [i for i, t in enumerate(self.layer_types) if t == LINEAR]

    @property
    def conv_dim(self) -> int:
        return 2 * self.lin_num_k_heads * self.lin_k_dim + self.lin_num_v_heads * self.lin_v_dim

    @property
    def kv_bytes_per_token(self) -> int:
        """K and V of the full-attention layers only, per token, at 2 bytes (fp16 storage)."""
        return len(self.attn_layers) * 2 * self.num_kv_heads * self.head_dim * 2

    @property
    def state_bytes_per_seq(self) -> int:
        """DeltaNet recurrent (fp32) + conv (fp32) state per sequence: constant in length."""
        rec = self.lin_num_v_heads * self.lin_k_dim * self.lin_v_dim * 4
        conv = self.conv_dim * (self.conv_kernel - 1) * 4
        return len(self.linear_layers) * (rec + conv)

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> Qwen35Config:
        top = cfg
        cfg = cfg.get("text_config", cfg)  # multimodal checkpoints nest the LM config
        if cfg.get("model_type") not in ("qwen3_5_text", "qwen3_5"):
            raise NotImplementedError(f"not a Qwen3.5 config: {cfg.get('model_type')!r}")
        rope = cfg["rope_parameters"]
        if rope.get("rope_type", "default") != "default":
            raise NotImplementedError(f"RoPE type {rope['rope_type']!r} not supported")
        if not cfg.get("attn_output_gate", True):
            raise NotImplementedError("Qwen3.5 without attention output gate")
        if cfg.get("mlp_only_layers"):
            raise NotImplementedError("mlp_only_layers")
        head_dim = int(cfg["head_dim"])
        layer_types = tuple(cfg["layer_types"])
        if set(layer_types) - {LINEAR, FULL}:
            raise NotImplementedError(f"layer types {set(layer_types)}")
        if cfg["linear_num_value_heads"] % cfg["linear_num_key_heads"]:
            raise ValueError("value heads must be a multiple of key heads")
        eos = cfg.get("eos_token_id", top.get("eos_token_id"))
        return cls(
            model_type="qwen3_5",
            vocab_size=int(cfg["vocab_size"]),
            hidden_size=int(cfg["hidden_size"]),
            intermediate_size=int(cfg["intermediate_size"]),
            num_layers=int(cfg["num_hidden_layers"]),
            layer_types=layer_types,
            num_heads=int(cfg["num_attention_heads"]),
            num_kv_heads=int(cfg["num_key_value_heads"]),
            head_dim=head_dim,
            rotary_dim=int(head_dim * float(rope.get("partial_rotary_factor", 1.0))),
            rope_theta=float(rope["rope_theta"]),
            lin_num_k_heads=int(cfg["linear_num_key_heads"]),
            lin_num_v_heads=int(cfg["linear_num_value_heads"]),
            lin_k_dim=int(cfg["linear_key_head_dim"]),
            lin_v_dim=int(cfg["linear_value_head_dim"]),
            conv_kernel=int(cfg["linear_conv_kernel_dim"]),
            rms_norm_eps=float(cfg["rms_norm_eps"]),
            tie_word_embeddings=bool(
                top.get("tie_word_embeddings", cfg.get("tie_word_embeddings"))
            ),
            max_position_embeddings=int(cfg["max_position_embeddings"]),
            eos_token_ids=tuple(eos) if isinstance(eos, list) else ((eos,) if eos else ()),
        )

    @classmethod
    def from_dir(cls, model_dir: str | Path) -> Qwen35Config:
        """Stop tokens: the config's eos (<|endoftext|>) plus the tokenizer's eos_token
        (<|im_end|>, which ends a chat turn). Qwen3.5 ships no generation_config.json."""
        model_dir = Path(model_dir)
        c = cls.from_dict(json.loads((model_dir / "config.json").read_text()))
        tok_cfg_path = model_dir / "tokenizer_config.json"
        if tok_cfg_path.exists():
            tok_cfg = json.loads(tok_cfg_path.read_text())
            eos_text = tok_cfg.get("eos_token")
            for tid, spec in tok_cfg.get("added_tokens_decoder", {}).items():
                if spec.get("content") == eos_text and int(tid) not in c.eos_token_ids:
                    c = dataclasses.replace(c, eos_token_ids=(int(tid), *c.eos_token_ids))
        return c


# ---- weights --------------------------------------------------------------------------------


@dataclass
class AttnWeights:
    q_proj: torch.Tensor  # [heads * head_dim * 2, hidden]: per head, [query | gate]
    k_proj: torch.Tensor
    v_proj: torch.Tensor
    o_proj: torch.Tensor
    q_norm: torch.Tensor  # (1 + w) folded in
    k_norm: torch.Tensor


@dataclass
class DeltaNetWeights:
    in_proj_qkv: torch.Tensor  # [2*Hk*Dk + Hv*Dv, hidden]
    in_proj_z: torch.Tensor  # [Hv*Dv, hidden]: output gate
    in_proj_b: torch.Tensor  # [Hv, hidden]: beta (write strength)
    in_proj_a: torch.Tensor  # [Hv, hidden]: decay input
    conv1d: torch.Tensor  # [conv_dim, 1, K]
    a_log: torch.Tensor  # [Hv]
    dt_bias: torch.Tensor  # [Hv]
    norm: torch.Tensor  # [Dv], plain weight
    out_proj: torch.Tensor  # [hidden, Hv*Dv]


@dataclass
class HybridLayerWeights:
    kind: str
    input_norm: torch.Tensor
    post_attn_norm: torch.Tensor
    gate_proj: torch.Tensor
    up_proj: torch.Tensor
    down_proj: torch.Tensor
    attn: AttnWeights | None = None
    lin: DeltaNetWeights | None = None


@dataclass
class Qwen35Weights:
    embed: torch.Tensor
    layers: list[HybridLayerWeights]
    final_norm: torch.Tensor
    lm_head: torch.Tensor

    def num_bytes(self) -> int:
        seen: set[int] = set()
        total = 0

        def visit(t: object) -> None:
            nonlocal total
            if isinstance(t, torch.Tensor) and t.data_ptr() not in seen:
                seen.add(t.data_ptr())
                total += t.numel() * t.element_size()

        for t in (self.embed, self.final_norm, self.lm_head):
            visit(t)
        for layer in self.layers:
            for part in (layer, layer.attn, layer.lin):
                if part is not None:
                    for t in vars(part).values():
                        visit(t)
        return total


PREFIXES = ("model.language_model.", "model.")
SKIP_PREFIXES = ("model.visual.", "mtp.", "visual.")


def load_qwen35_weights(
    model_dir: str | Path,
    config: Qwen35Config,
    device: torch.device | str,
    dtype: torch.dtype,
    weight_dtype: torch.dtype | None = None,
) -> Qwen35Weights:
    """Text weights only. Matrices (`*_proj.weight`, embedding) in `weight_dtype`, everything
    else (norms, conv, A_log, dt_bias) in `dtype`. Zero-centred norms get +1 here (in fp32)."""
    model_dir = Path(model_dir)
    weight_dtype = weight_dtype or dtype
    files = sorted(model_dir.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no .safetensors files in {model_dir}")

    tensors: dict[str, torch.Tensor] = {}
    for path in files:
        with safe_open(str(path), framework="pt", device=str(device)) as f:
            for name in f.keys():  # noqa: SIM118 (safe_open is not a dict)
                if name.startswith(SKIP_PREFIXES):
                    continue
                if name == "lm_head.weight" and config.tie_word_embeddings:
                    continue
                short = next((name[len(p) :] for p in PREFIXES if name.startswith(p)), name)
                is_matrix = short.endswith(".weight") and (
                    "_proj" in short or short == "embed_tokens.weight" or short == "lm_head.weight"
                )
                tensors[short] = f.get_tensor(name).to(weight_dtype if is_matrix else dtype)

    def take(name: str) -> torch.Tensor:
        try:
            return tensors.pop(name)
        except KeyError:
            raise KeyError(f"missing tensor {name!r} in {model_dir}") from None

    def centred(name: str) -> torch.Tensor:
        w = take(name)
        return (1.0 + w.float()).to(w.dtype)

    layers = []
    for i, kind in enumerate(config.layer_types):
        p = f"layers.{i}."
        layer = HybridLayerWeights(
            kind=kind,
            input_norm=centred(p + "input_layernorm.weight"),
            post_attn_norm=centred(p + "post_attention_layernorm.weight"),
            gate_proj=take(p + "mlp.gate_proj.weight"),
            up_proj=take(p + "mlp.up_proj.weight"),
            down_proj=take(p + "mlp.down_proj.weight"),
        )
        if kind == FULL:
            a = p + "self_attn."
            layer.attn = AttnWeights(
                q_proj=take(a + "q_proj.weight"),
                k_proj=take(a + "k_proj.weight"),
                v_proj=take(a + "v_proj.weight"),
                o_proj=take(a + "o_proj.weight"),
                q_norm=centred(a + "q_norm.weight"),
                k_norm=centred(a + "k_norm.weight"),
            )
        else:
            a = p + "linear_attn."
            layer.lin = DeltaNetWeights(
                in_proj_qkv=take(a + "in_proj_qkv.weight"),
                in_proj_z=take(a + "in_proj_z.weight"),
                in_proj_b=take(a + "in_proj_b.weight"),
                in_proj_a=take(a + "in_proj_a.weight"),
                conv1d=take(a + "conv1d.weight"),
                a_log=take(a + "A_log"),
                dt_bias=take(a + "dt_bias"),
                norm=take(a + "norm.weight"),
                out_proj=take(a + "out_proj.weight"),
            )
        layers.append(layer)
    embed = take("embed_tokens.weight")
    final_norm = centred("norm.weight")
    lm_head = embed if config.tie_word_embeddings else take("lm_head.weight")
    if tensors:
        raise ValueError(f"unused tensors in checkpoint: {sorted(tensors)[:10]}")
    return Qwen35Weights(embed=embed, layers=layers, final_norm=final_norm, lm_head=lm_head)


# ---- per-sequence state -----------------------------------------------------------------------


class HybridState:
    """Everything one sequence carries between steps.

    * KV cache for the full-attention layers only (6 of 24 in 0.8B): grows with length.
    * DeltaNet state for the linear layers (18 of 24): fixed size, overwritten in place.
      recurrent: [n_linear, Hv, Dk, Dv] fp32; conv: [n_linear, conv_dim, K-1].
    Unlike KV, the DeltaNet state cannot be "rolled back" to an earlier position: it is a
    summary of the whole prefix. (This is why prefix caching and recompute work differently
    for hybrid models; see ADR-0010.)
    """

    def __init__(self, c: Qwen35Config, max_len: int, dtype: torch.dtype, device: torch.device):
        self.kv = ContiguousKVCache(
            len(c.attn_layers), max_len, c.num_kv_heads, c.head_dim, dtype, device
        )
        n_lin = len(c.linear_layers)
        self.recurrent = torch.zeros(
            n_lin, c.lin_num_v_heads, c.lin_k_dim, c.lin_v_dim, dtype=torch.float32, device=device
        )
        self.conv = torch.zeros(n_lin, c.conv_dim, c.conv_kernel - 1, dtype=dtype, device=device)
        self.length = 0

    def num_bytes(self) -> int:
        return (
            self.kv.num_bytes()
            + self.recurrent.numel() * self.recurrent.element_size()
            + self.conv.numel() * self.conv.element_size()
        )


# ---- model ------------------------------------------------------------------------------------


def apply_partial_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [T, H, D]; cos/sin: [T, R] with R <= D. Rotates the first R dims, passes the rest."""
    r = cos.shape[-1]
    x_rot, x_pass = x[..., :r], x[..., r:]
    x_rot = x_rot * cos[:, None, :] + rotate_half(x_rot) * sin[:, None, :]
    return torch.cat([x_rot, x_pass], dim=-1)


class Qwen35Model:
    def __init__(
        self,
        config: Qwen35Config,
        weights: Qwen35Weights,
        device: torch.device,
        dtype: torch.dtype | None = None,
    ) -> None:
        self.config = config
        self.w = weights
        self.device = device
        self.dtype = dtype or weights.final_norm.dtype
        self.weight_dtype = weights.embed.dtype
        self.rope = RotaryEmbedding(config.rotary_dim, config.rope_theta, device)
        self.scaling = config.head_dim**-0.5
        # layer index -> index into the KV cache / DeltaNet state arrays
        self.slot = {i: j for j, i in enumerate(config.attn_layers)}
        self.slot.update({i: j for j, i in enumerate(config.linear_layers)})

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.float32,
        weight_dtype: torch.dtype | None = None,
    ) -> Qwen35Model:
        device = torch.device(device)
        config = Qwen35Config.from_dir(model_dir)
        w = load_qwen35_weights(model_dir, config, device, dtype, weight_dtype)
        return cls(config, w, device, dtype)

    def new_state(self, max_len: int) -> HybridState:
        return HybridState(self.config, max_len, self.dtype, self.device)

    def new_kv_cache(self, max_len: int) -> HybridState:
        """Same interface as Qwen3Model (used by greedy_generate): the per-sequence cache."""
        return self.new_state(max_len)

    def _attention(
        self,
        aw: AttnWeights,
        x: torch.Tensor,
        positions: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv: ContiguousKVCache,
        slot: int,
        start: int,
    ) -> torch.Tensor:
        c = self.config
        t = x.shape[0]
        qg = linear(x, aw.q_proj).view(t, c.num_heads, 2 * c.head_dim)
        q, gate = torch.chunk(qg, 2, dim=-1)
        gate = gate.reshape(t, c.num_heads * c.head_dim)
        q = rms_norm(q, aw.q_norm, c.rms_norm_eps)
        k = rms_norm(linear(x, aw.k_proj).view(t, c.num_kv_heads, c.head_dim), aw.k_norm,
                     c.rms_norm_eps)  # fmt: skip
        v = linear(x, aw.v_proj).view(t, c.num_kv_heads, c.head_dim)
        q = apply_partial_rope(q, cos, sin)
        k = apply_partial_rope(k, cos, sin)
        kv.write(slot, start, k, v)
        end = start + t
        k_all, v_all = kv.read(slot, end)
        out = causal_attention(
            q, k_all, v_all, positions, torch.arange(end, device=x.device), self.scaling
        )
        out = out.reshape(t, c.num_heads * c.head_dim) * torch.sigmoid(gate)
        return linear(out, aw.o_proj)

    def _deltanet(
        self, lw: DeltaNetWeights, x: torch.Tensor, state: HybridState, slot: int
    ) -> torch.Tensor:
        c = self.config
        t = x.shape[0]
        hk, hv, dk, dv = c.lin_num_k_heads, c.lin_num_v_heads, c.lin_k_dim, c.lin_v_dim
        mixed = linear(x, lw.in_proj_qkv)  # [T, conv_dim]
        z = linear(x, lw.in_proj_z).view(t, hv, dv)
        b = linear(x, lw.in_proj_b)
        a = linear(x, lw.in_proj_a)

        fresh = state.length == 0
        mixed = causal_conv1d(mixed.T, lw.conv1d, state.conv[slot], fresh).T  # [T, conv_dim]
        q, k, v = torch.split(mixed, [hk * dk, hk * dk, hv * dv], dim=-1)
        q = q.reshape(1, t, hk, dk)
        k = k.reshape(1, t, hk, dk)
        v = v.reshape(1, t, hv, dv)
        if hv != hk:  # grouped value heads: each q/k head serves hv/hk value heads
            q = q.repeat_interleave(hv // hk, dim=2)
            k = k.repeat_interleave(hv // hk, dim=2)
        beta = b.sigmoid()[None]
        g = (-lw.a_log.float().exp() * F.softplus(a.float() + lw.dt_bias))[None]

        rec = state.recurrent[slot : slot + 1]
        if t == 1 and not fresh:
            out, new_rec = gated_delta_rule_recurrent(q, k, v, g, beta, rec)
        else:
            out, new_rec = gated_delta_rule_chunked(q, k, v, g, beta, rec)
        state.recurrent[slot] = new_rec[0]

        out = rms_norm_gated(out.reshape(-1, dv), z.reshape(-1, dv), lw.norm, c.rms_norm_eps)
        return linear(out.reshape(t, hv * dv), lw.out_proj)

    @torch.inference_mode()
    def forward(
        self,
        input_ids: torch.Tensor,
        state: HybridState,
        logits_for: Literal["last", "all"] = "last",
    ) -> torch.Tensor:
        """Run `input_ids` ([T] int64) appending to the sequence in `state`; fp32 logits
        [1, vocab] ("last") or [T, vocab] ("all")."""
        c = self.config
        start = state.length
        t = input_ids.shape[0]
        positions = torch.arange(start, start + t, device=self.device)
        cos, sin = self.rope.cos_sin(positions, self.dtype)

        h = F.embedding(input_ids, self.w.embed).to(self.dtype)
        for i, lw in enumerate(self.w.layers):
            residual = h
            x = rms_norm(h, lw.input_norm, c.rms_norm_eps)
            if lw.attn is not None:
                mix = self._attention(
                    lw.attn, x, positions, cos, sin, state.kv, self.slot[i], start
                )
            else:
                assert lw.lin is not None
                mix = self._deltanet(lw.lin, x, state, self.slot[i])
            h = residual + mix
            residual = h
            x = rms_norm(h, lw.post_attn_norm, c.rms_norm_eps)
            h = residual + swiglu_mlp(x, lw.gate_proj, lw.up_proj, lw.down_proj)
        state.length = start + t
        state.kv.length = state.length

        if logits_for == "last":
            h = h[-1:]
        h = rms_norm(h, self.w.final_norm, c.rms_norm_eps)
        return linear(h, self.w.lm_head).float()
