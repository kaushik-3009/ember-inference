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
checked against Hugging Face fp32 golden fixtures. `forward_paged` is the serving path (M3.5c):
paged KV for the attention layers plus a pool of DeltaNet state slots (ADR-0010).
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

from ember.kernels.layout import stored_matrix
from ember.kv.contiguous import ContiguousKVCache
from ember.kv.paged import PagedKVCache, StateInputs, StepInputs, paged_attention
from ember.kv.state import StateSlotPool
from ember.model.deltanet import (
    causal_conv1d,
    gated_delta_rule_chunked,
    gated_delta_rule_recurrent,
    rms_norm_gated,
)
from ember.model.layers import (
    RotaryEmbedding,
    causal_attention,
    embedding,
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
                t = f.get_tensor(name)
                tensors[short] = stored_matrix(t, weight_dtype, dtype) if is_matrix else t.to(dtype)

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
        # Serving decode rows: fused Triton DeltaNet update (M4) on CUDA, else the reference.
        self.deltanet_kernel = device.type == "cuda"
        # Speculative verify (M6): per DeltaNet layer and verified sequence, the layer inputs of
        # the last step's verify chunk, until `commit_verified` replays the accepted ones.
        self._verify_si: StateInputs | None = None
        self._verify_cache: list[tuple[DeltaNetWeights, int, int, torch.Tensor, torch.Tensor,
                                       torch.Tensor]] = []  # fmt: skip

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

    def _dn_inputs(
        self, lw: DeltaNetWeights, mixed: torch.Tensor, b: torch.Tensor, a: torch.Tensor, bsz: int
    ) -> tuple[torch.Tensor, ...]:
        """Post-conv [bsz*T, conv_dim] mix + beta/decay inputs -> q, k, v [B, T, H, D] and
        g, beta [B, T, H] for the delta rule."""
        c = self.config
        hk, hv, dk, dv = c.lin_num_k_heads, c.lin_num_v_heads, c.lin_k_dim, c.lin_v_dim
        t = mixed.shape[0] // bsz
        q, k, v = torch.split(mixed, [hk * dk, hk * dk, hv * dv], dim=-1)
        q = q.reshape(bsz, t, hk, dk)
        k = k.reshape(bsz, t, hk, dk)
        v = v.reshape(bsz, t, hv, dv)
        if hv != hk:  # grouped value heads: each q/k head serves hv/hk value heads
            q = q.repeat_interleave(hv // hk, dim=2)
            k = k.repeat_interleave(hv // hk, dim=2)
        beta = b.sigmoid().reshape(bsz, t, hv)
        g = (-lw.a_log.float().exp() * F.softplus(a.float() + lw.dt_bias)).reshape(bsz, t, hv)
        return q, k, v, g, beta

    def _dn_sequence(
        self,
        lw: DeltaNetWeights,
        mixed: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        conv_state: torch.Tensor,
        rec: torch.Tensor,
        fresh: bool,
    ) -> torch.Tensor:
        """One sequence's T new tokens through conv + delta rule, updating `conv_state` [C, K-1]
        and `rec` [1, H, Dk, Dv] (views into the owner's state) in place. -> [T, Hv, Dv]."""
        t = mixed.shape[0]
        mixed = causal_conv1d(mixed.T, lw.conv1d, conv_state, fresh).T  # [T, conv_dim]
        c = self.config
        if self._prefill_kernel_ok(rec, t, fresh):
            # Fused chunked prefill (M4, E-21): two Triton launches per layer instead of the
            # PyTorch chunked reference; the state is updated in place.
            from ember.kernels import deltanet_prefill

            g = -lw.a_log.float().exp() * F.softplus(a.float() + lw.dt_bias)
            out = deltanet_prefill.gdn_prefill(
                mixed.contiguous(), g, b.float().sigmoid(), rec[0],
                c.lin_num_k_heads, c.lin_k_dim, c.lin_v_dim,
            )  # fmt: skip
            return out.to(mixed.dtype)
        q, k, v, g, beta = self._dn_inputs(lw, mixed, b, a, 1)
        if t == 1 and not fresh:
            out, new_rec = gated_delta_rule_recurrent(q, k, v, g, beta, rec)
        else:
            out, new_rec = gated_delta_rule_chunked(q, k, v, g, beta, rec)
        rec.copy_(new_rec)
        return out[0]

    def _prefill_kernel_ok(self, rec: torch.Tensor, t: int, fresh: bool) -> bool:
        """Whether `_dn_sequence` may use the fused prefill kernel for this call."""
        if not (self.deltanet_kernel and rec.is_cuda and (t > 1 or fresh)):
            return False
        from ember.kernels.deltanet_prefill import supported

        c = self.config
        ok_rec = rec.dtype == torch.float32 and rec.is_contiguous()
        return ok_rec and supported(c.lin_k_dim, c.lin_v_dim)

    def _dn_out(self, lw: DeltaNetWeights, core: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        c = self.config
        hv, dv = c.lin_num_v_heads, c.lin_v_dim
        out = rms_norm_gated(core.reshape(-1, dv), z.reshape(-1, dv), lw.norm, c.rms_norm_eps)
        return linear(out.reshape(-1, hv * dv), lw.out_proj)

    def _deltanet(
        self, lw: DeltaNetWeights, x: torch.Tensor, state: HybridState, slot: int
    ) -> torch.Tensor:
        mixed = linear(x, lw.in_proj_qkv)  # [T, conv_dim]
        z = linear(x, lw.in_proj_z)
        b = linear(x, lw.in_proj_b)
        a = linear(x, lw.in_proj_a)
        core = self._dn_sequence(
            lw, mixed, b, a, state.conv[slot], state.recurrent[slot : slot + 1], state.length == 0
        )
        return self._dn_out(lw, core, z)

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

        h = embedding(input_ids, self.w.embed).to(self.dtype)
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

    # ---- M3.5c: serving path: paged KV (attention layers) + state slots (DeltaNet layers) ----

    def new_paged_kv_cache(
        self, num_blocks: int, block_size: int = 16, dtype: torch.dtype | None = None
    ) -> PagedKVCache:
        """KV pool for the full-attention layers only (6 of 24 in 0.8B)."""
        c = self.config
        return PagedKVCache(
            len(c.attn_layers), num_blocks, block_size, c.num_kv_heads, c.head_dim,
            dtype or self.dtype, self.device,
        )  # fmt: skip

    def paged_kv_block_bytes(self, block_size: int, dtype: torch.dtype) -> int:
        c = self.config
        return PagedKVCache.bytes_per_block(
            len(c.attn_layers), block_size, c.num_kv_heads, c.head_dim, dtype
        )

    @property
    def state_slot_bytes(self) -> int:
        c = self.config
        return StateSlotPool.bytes_per_slot(
            len(c.linear_layers), c.lin_num_v_heads, c.lin_k_dim, c.lin_v_dim, c.conv_dim,
            c.conv_kernel, self.dtype,
        )  # fmt: skip

    def new_state_pool(self, num_slots: int) -> StateSlotPool:
        c = self.config
        return StateSlotPool(
            len(c.linear_layers), num_slots, c.lin_num_v_heads, c.lin_k_dim, c.lin_v_dim,
            c.conv_dim, c.conv_kernel, self.dtype, self.device,
        )  # fmt: skip

    def _attention_paged(
        self,
        aw: AttnWeights,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        inp: StepInputs,
        kv: PagedKVCache,
        layer: int,
    ) -> torch.Tensor:
        c = self.config
        n = x.shape[0]
        qg = linear(x, aw.q_proj).view(n, c.num_heads, 2 * c.head_dim)
        q, gate = torch.chunk(qg, 2, dim=-1)
        gate = gate.reshape(n, c.num_heads * c.head_dim)
        q = rms_norm(q, aw.q_norm, c.rms_norm_eps)
        k = rms_norm(linear(x, aw.k_proj).view(n, c.num_kv_heads, c.head_dim), aw.k_norm,
                     c.rms_norm_eps)  # fmt: skip
        v = linear(x, aw.v_proj).view(n, c.num_kv_heads, c.head_dim)
        q = apply_partial_rope(q, cos, sin)
        k = apply_partial_rope(k, cos, sin)
        kv.k[layer].index_copy_(0, inp.slot_mapping, k.to(kv.dtype))
        kv.v[layer].index_copy_(0, inp.slot_mapping, v.to(kv.dtype))
        out = paged_attention(q, kv, layer, inp, self.scaling)
        out = out.reshape(n, c.num_heads * c.head_dim) * torch.sigmoid(gate)
        return linear(out, aw.o_proj)

    def _verify_conv(
        self, lw: DeltaNetWeights, raw: torch.Tensor, conv_l: torch.Tensor, si: StateInputs
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Causal conv + SiLU over every verify chunk at once: each chunk's tokens after its
        slot's conv window, padded to the longest chunk. -> (post-conv rows [Nv, C] in verify
        order, the padded window+tokens [V, C, K-1+T] for the conv-state update)."""
        assert si.verify_chunk is not None
        assert si.verify_pos is not None
        v, t, ch = si.verify_slots.numel(), si.verify_max_len, raw.shape[1]  # type: ignore[union-attr]
        pad = raw.new_zeros(v, t, ch)
        pad[si.verify_chunk, si.verify_pos] = raw
        full = torch.cat([conv_l[si.verify_slots], pad.transpose(1, 2)], dim=-1)
        out = F.silu(F.conv1d(full, lw.conv1d, None, padding=0, groups=ch))  # [V, C, T]
        return out.transpose(1, 2)[si.verify_chunk, si.verify_pos].contiguous(), full

    def _deltanet_paged(
        self, lw: DeltaNetWeights, x: torch.Tensor, si: StateInputs, states: StateSlotPool,
        layer: int,
    ) -> torch.Tensor:  # fmt: skip
        c = self.config
        mixed = linear(x, lw.in_proj_qkv)  # [N, conv_dim]
        z = linear(x, lw.in_proj_z)
        b = linear(x, lw.in_proj_b)
        a = linear(x, lw.in_proj_a)
        core = x.new_empty(x.shape[0], c.lin_num_v_heads, c.lin_v_dim)
        conv_l, rec_l = states.conv[layer], states.recurrent[layer]

        # Prompts (and recomputes): one sequence at a time, chunked delta rule, in-place on
        # the slot. Same code as the single-sequence path. A prefix-cache snapshot point splits
        # the pass there and copies this layer's state out (M5, ADR-0012).
        for off, t, slot, start, snaps in si.prefills:
            pos = start
            for p, snap in (*snaps, (start + t, -1)):
                if p > pos:
                    sl = slice(off + pos - start, off + p - start)
                    core[sl] = self._dn_sequence(
                        lw, mixed[sl], b[sl], a[sl], conv_l[slot], rec_l[slot : slot + 1],
                        pos == 0,
                    )  # fmt: skip
                    pos = p
                if snap >= 0:
                    rec_l[snap].copy_(rec_l[slot])
                    conv_l[snap].copy_(conv_l[slot])

        # Speculative verify chunks (M6, ADR-0014): run every draft position without changing
        # the slot, so rejected drafts leave no trace; keep the layer inputs so that
        # `commit_verified` replays only the accepted tokens into the slot afterwards.
        if si.verifies and self.deltanet_kernel and core.is_cuda:
            # Fused: one launch for all verify chunks; each state read once, not written.
            from ember.kernels.deltanet_decode import gdn_verify

            assert si.verify_index is not None
            vi = si.verify_index
            raw = mixed[vi]
            mc, _ = self._verify_conv(lw, raw, conv_l, si)
            g = -lw.a_log.float().exp() * F.softplus(a[vi].float() + lw.dt_bias)
            beta = b[vi].float().sigmoid()
            out = gdn_verify(
                mc, g, beta, si.verify_start, si.verify_len, si.verify_slots, rec_l,  # type: ignore[arg-type]
                c.lin_num_k_heads, c.lin_k_dim, c.lin_v_dim, write=False,
            )  # fmt: skip
            assert out is not None
            core[vi] = out.to(core.dtype)
            self._verify_cache.append((lw, layer, -1, raw, g, beta))
        else:  # reference: the sequential pass on a copy of this layer's state, per sequence
            for off, t, slot in si.verifies:
                sl = slice(off, off + t)
                conv, rec = conv_l[slot].clone(), rec_l[slot : slot + 1].clone()
                core[sl] = self._dn_sequence(lw, mixed[sl], b[sl], a[sl], conv, rec, False)
                self._verify_cache.append((lw, layer, slot, mixed[sl], b[sl], a[sl]))

        # Decode rows: all together. Gather each row's conv inputs and recurrent state from its
        # slot, run one recurrent step for the whole batch, scatter the new state back.
        d = si.decode_index.numel()
        if d:
            idx, slots = si.decode_index, si.decode_slots
            xm = mixed[idx]  # [D, C]
            full = torch.cat([conv_l[slots], xm[:, :, None]], dim=-1)  # [D, C, K]
            conv_l[slots] = full[:, :, 1:]
            mc = F.silu(F.conv1d(full, lw.conv1d, None, padding=0, groups=full.shape[1]))
            if self.deltanet_kernel:  # one launch; each state read and written once, in place
                from ember.kernels.deltanet_decode import gdn_decode

                g = -lw.a_log.float().exp() * F.softplus(a[idx].float() + lw.dt_bias)
                core[idx] = gdn_decode(
                    mc[:, :, -1], g, b[idx].sigmoid(), slots, rec_l,
                    c.lin_num_k_heads, c.lin_k_dim, c.lin_v_dim,
                ).to(core.dtype)  # fmt: skip
            else:
                q, k, v, g, beta = self._dn_inputs(lw, mc[:, :, -1], b[idx], a[idx], d)
                out, new_rec = gated_delta_rule_recurrent(q, k, v, g, beta, rec_l[slots])
                rec_l[slots] = new_rec
                core[idx] = out[:, 0]
        return self._dn_out(lw, core, z)

    @torch.inference_mode()
    def forward_paged(
        self, inp: StepInputs, kv: PagedKVCache, states: StateSlotPool | None = None
    ) -> torch.Tensor:
        """One continuous-batching step over a ragged batch (ADR-0009 + ADR-0010).

        Every chunk carries its sequence's state slot. Linear layers and the MLP run on the flat
        [N, hidden] batch; attention layers read the paged KV pool; DeltaNet layers read and
        write the state slots. Returns fp32 logits for `inp.logits_index`: [M, vocab]."""
        if states is None or inp.state is None:
            raise ValueError("Qwen3.5 needs a state pool and chunks with state slots")
        c = self.config
        si = inp.state
        self._verify_cache = []
        self._verify_si = si
        if si.reset_slots.numel():
            states.reset(si.reset_slots)
        if si.restore_src is not None and si.restore_dst is not None:
            states.copy_slots(si.restore_src, si.restore_dst)
        cos, sin = self.rope.cos_sin(inp.positions, self.dtype)

        h = embedding(inp.input_ids, self.w.embed).to(self.dtype)
        for i, lw in enumerate(self.w.layers):
            residual = h
            x = rms_norm(h, lw.input_norm, c.rms_norm_eps)
            if lw.attn is not None:
                mix = self._attention_paged(lw.attn, x, cos, sin, inp, kv, self.slot[i])
            else:
                assert lw.lin is not None
                mix = self._deltanet_paged(lw.lin, x, si, states, self.slot[i])
            h = residual + mix
            residual = h
            x = rms_norm(h, lw.post_attn_norm, c.rms_norm_eps)
            h = residual + swiglu_mlp(x, lw.gate_proj, lw.up_proj, lw.down_proj)

        last = rms_norm(h[inp.logits_index], self.w.final_norm, c.rms_norm_eps)
        return linear(last, self.w.lm_head).float()

    @torch.inference_mode()
    def commit_verified(self, states: StateSlotPool, accepted: dict[int, int]) -> None:
        """After a step with verify chunks: advance each verified sequence's DeltaNet state
        (conv + recurrent, every layer) by its first `accepted[slot]` tokens of that chunk,
        the last real token plus the accepted drafts (M6, ADR-0014). Replays the cached layer
        inputs: the outputs were already used, only the state matters now."""
        si = self._verify_si
        n_t: torch.Tensor | None = None
        for lw, layer, slot, mixed, b, a in self._verify_cache:
            conv_l, rec_l = states.conv[layer], states.recurrent[layer]
            if slot < 0:  # fused path: all verify chunks of the layer at once
                from ember.kernels.deltanet_decode import gdn_verify

                assert si is not None
                assert si.verify_slots is not None
                c = self.config
                if n_t is None:
                    n_t = torch.tensor([accepted[s] for _, _, s in si.verifies]).to(
                        mixed.device, non_blocking=True
                    )
                mc, full = self._verify_conv(lw, mixed, conv_l, si)
                gdn_verify(
                    mc, b, a, si.verify_start, n_t, si.verify_slots, rec_l,  # type: ignore[arg-type]
                    c.lin_num_k_heads, c.lin_k_dim, c.lin_v_dim, write=True,
                )  # fmt: skip
                km1 = conv_l.shape[-1]
                cols = n_t[:, None] + torch.arange(km1, device=n_t.device)
                conv_l[si.verify_slots] = full.gather(
                    2, cols[:, None, :].expand(-1, full.shape[1], -1)
                )
                continue
            n = accepted.get(slot, 0)
            if n > 0:
                self._dn_sequence(
                    lw, mixed[:n], b[:n], a[:n], conv_l[slot], rec_l[slot : slot + 1], False
                )
        self._verify_cache = []
        self._verify_si = None
