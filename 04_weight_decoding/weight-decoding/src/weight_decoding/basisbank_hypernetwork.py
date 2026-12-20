"""Factorized BasisBank depth-autoregressive hypernetwork primitives.

Implements a low-rank lexical and overcomplete spectral template hypernetwork
H_phi(z, l, s_{l-1}) that synthesizes standalone LlamaForCausalLM parameter
dictionaries conditioned on behavioral coordinates z and depth-recurrent
controller states s_{l-1}, together with zero-DC-wire tomographic output-logit
SVD initialization and deterministic emission forward-parity verification.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

ROLE_NAMES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


@dataclass(frozen=True)
class BasisBankConfig:
    """Architecture and spectral factorization parameters for BasisBank H_phi."""

    vocab_size: int = 49152
    hidden_size: int = 512
    intermediate_size: int = 1536
    num_hidden_layers: int = 12
    num_attention_heads: int = 8
    num_key_value_heads: int = 4
    max_position_embeddings: int = 2048
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    lexical_rank: int = 256
    num_templates: int = 16
    template_subrank: int = 32
    coord_dim: int = 32
    controller_dim: int = 256
    init_seed: int = 20261219

    def __post_init__(self) -> None:
        if self.vocab_size < 4:
            raise ValueError("vocab_size must be at least 4")
        if self.hidden_size < 2 or self.hidden_size % self.num_attention_heads != 0:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if self.head_dim % 2 != 0:
            raise ValueError("head_dim must be even for half-split rotary embeddings")
        if (
            self.num_key_value_heads < 1
            or self.num_attention_heads % self.num_key_value_heads != 0
        ):
            raise ValueError(
                "num_attention_heads must be divisible by num_key_value_heads"
            )
        if self.num_hidden_layers < 1:
            raise ValueError("num_hidden_layers must be at least 1")
        if self.lexical_rank < 2:
            raise ValueError("lexical_rank must be at least 2")
        if self.num_templates < 1 or self.template_subrank < 1:
            raise ValueError("num_templates and template_subrank must be positive")
        if self.coord_dim < 1 or self.controller_dim < 2:
            raise ValueError("coord_dim >= 1 and controller_dim >= 2 required")

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def total_spectral_modes(self) -> int:
        return self.num_templates * self.template_subrank

    def llama_config_dict(self) -> dict[str, Any]:
        """Return a Hugging Face LlamaConfig-compatible configuration mapping."""
        return {
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "vocab_size": self.vocab_size,
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "num_hidden_layers": self.num_hidden_layers,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "max_position_embeddings": self.max_position_embeddings,
            "rms_norm_eps": self.rms_norm_eps,
            "rope_theta": self.rope_theta,
            "tie_word_embeddings": False,
            "attention_bias": False,
            "mlp_bias": False,
            "hidden_act": "silu",
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TomographicLexicalInitResult:
    """Tomographic output-logit SVD basis and zero-DC-wire initialization summary."""

    whitened_basis: Tensor
    unigram_mean_prior: Tensor
    singular_values: Tensor
    input_dc_row_frobenius: float
    probe_positions: int


@dataclass(frozen=True)
class BasisBankEmissionParityReport:
    """Deterministic parameter hash and forward-logit parity summary for W(z)."""

    hypernetwork_sha256: str
    state_dict_sha256: str
    hypernetwork_parameter_count: int
    emitted_parameter_count: int
    compression_ratio: float
    max_abs_logit_diff: float
    logit_cosine: float
    parity_verified: bool


def _semi_orthogonal_init(
    rows: int,
    cols: int,
    generator: torch.Generator,
    scale: float = 1.0,
) -> Tensor:
    """Deterministic float64 QR semi-orthogonal factor with non-negative R diagonal."""
    tall = rows >= cols
    m_dim, n_dim = (rows, cols) if tall else (cols, rows)
    raw = torch.randn((m_dim, n_dim), generator=generator, dtype=torch.float64)
    q_mat, r_mat = torch.linalg.qr(raw, mode="reduced")
    diag_r = torch.diagonal(r_mat, 0)
    signs = torch.where(diag_r >= 0.0, 1.0, -1.0)
    q_signed = q_mat * signs.unsqueeze(0)
    mat = q_signed if tall else q_signed.T
    out: Tensor = (mat * scale).to(torch.float32).contiguous()
    return out


def _state_mapping_sha256(tensors: Mapping[str, Tensor]) -> str:
    hasher = hashlib.sha256()
    for name in sorted(tensors):
        arr = tensors[name].detach().cpu().to(torch.float32).contiguous()
        header = f"{name}:{tuple(int(s) for s in arr.shape)}:".encode("ascii")
        hasher.update(header)
        hasher.update(arr.numpy().tobytes())
    return hasher.hexdigest()


def _rms_norm(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    orig_dtype = x.dtype
    x_f32 = x.to(torch.float32)
    var = x_f32.pow(2).mean(dim=-1, keepdim=True)
    normed = x_f32 * torch.rsqrt(var + eps)
    return (normed * weight.to(torch.float32)).to(orig_dtype)


def _rotate_half(x: Tensor) -> Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def _build_rope_cache(
    seq_len: int,
    head_dim: int,
    rope_theta: float,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[Tensor, Tensor]:
    plane_idx = torch.arange(0, head_dim, 2, device=device, dtype=torch.float32)
    inv_freq = 1.0 / (rope_theta ** (plane_idx / float(head_dim)))
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos().to(dtype)[None, None, :, :]
    sin = emb.sin().to(dtype)[None, None, :, :]
    return cos, sin


def _repeat_kv_heads(x: Tensor, repeats: int) -> Tensor:
    if repeats == 1:
        return x
    bsz, n_kv, seq_len, head_dim = x.shape
    return (
        x[:, :, None, :, :]
        .expand(bsz, n_kv, repeats, seq_len, head_dim)
        .reshape(bsz, n_kv * repeats, seq_len, head_dim)
    )


def _llama_layer_functional(
    hidden_states: Tensor,
    cos: Tensor,
    sin: Tensor,
    in_ln_w: Tensor,
    post_ln_w: Tensor,
    wq: Tensor,
    wk: Tensor,
    wv: Tensor,
    wo: Tensor,
    w_gate: Tensor,
    w_up: Tensor,
    w_down: Tensor,
    num_heads: int,
    num_kv_heads: int,
    rms_eps: float,
) -> Tensor:
    bsz, seq_len, d_model = hidden_states.shape
    head_dim = d_model // num_heads
    repeats = num_heads // num_kv_heads
    dt = hidden_states.dtype

    normed = _rms_norm(hidden_states, in_ln_w, rms_eps)
    q = (
        F.linear(normed, wq.to(dt))
        .view(bsz, seq_len, num_heads, head_dim)
        .transpose(1, 2)
    )
    k = (
        F.linear(normed, wk.to(dt))
        .view(bsz, seq_len, num_kv_heads, head_dim)
        .transpose(1, 2)
    )
    v = (
        F.linear(normed, wv.to(dt))
        .view(bsz, seq_len, num_kv_heads, head_dim)
        .transpose(1, 2)
    )

    q_rot = (q * cos) + (_rotate_half(q) * sin)
    k_rot = (k * cos) + (_rotate_half(k) * sin)
    k_rep = _repeat_kv_heads(k_rot, repeats)
    v_rep = _repeat_kv_heads(v, repeats)

    attn_out = F.scaled_dot_product_attention(
        q_rot.to(dt),
        k_rep.to(dt),
        v_rep.to(dt),
        attn_mask=None,
        dropout_p=0.0,
        is_causal=True,
    )
    attn_merged = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
    after_attn = hidden_states + F.linear(attn_merged, wo.to(dt))

    post_normed = _rms_norm(after_attn, post_ln_w, rms_eps)
    gate = F.silu(F.linear(post_normed, w_gate.to(dt)))
    up = F.linear(post_normed, w_up.to(dt))
    mlp_out = F.linear(gate * up, w_down.to(dt))
    return after_attn + mlp_out


class FactorizedLexicalBasisBank(nn.Module):
    """Shared low-rank vocabulary subspace U_vocab in R^{V x r_v} with z-conditioned gates."""

    def __init__(self, config: BasisBankConfig, generator: torch.Generator) -> None:
        super().__init__()
        v_sz = config.vocab_size
        r_v = config.lexical_rank
        d_model = config.hidden_size
        d_z = config.coord_dim

        u_init = torch.randn(
            (v_sz, r_v), generator=generator, dtype=torch.float32
        ) / math.sqrt(float(r_v))
        self.u_vocab = nn.Parameter(u_init)
        self.v_in = nn.Parameter(
            _semi_orthogonal_init(r_v, d_model, generator, scale=0.5)
        )
        self.v_out = nn.Parameter(
            _semi_orthogonal_init(r_v, d_model, generator, scale=0.5)
        )

        self.z_gate_in = nn.Linear(d_z, r_v, bias=False)
        self.z_gate_out = nn.Linear(d_z, r_v, bias=False)
        nn.init.zeros_(self.z_gate_in.weight)
        nn.init.zeros_(self.z_gate_out.weight)

        self.vocab_freq_scale = nn.Parameter(torch.zeros(v_sz, dtype=torch.float32))
        self.freq_dir = nn.Parameter(
            _semi_orthogonal_init(1, d_model, generator, scale=0.25).squeeze(0)
        )
        self.log_output_gain = nn.Parameter(torch.tensor([0.75], dtype=torch.float32))

    def output_gain(self) -> Tensor:
        return torch.exp(self.log_output_gain[0].clamp(-2.0, 3.5))

    def emit_embeddings(self, coordinate_z: Tensor) -> tuple[Tensor, Tensor]:
        """Materialize full (embed_tokens, lm_head) matrices of shape (V, d)."""
        z_vec = coordinate_z.to(
            device=self.u_vocab.device, dtype=torch.float32
        ).reshape(-1)
        gamma_in: Tensor = 1.0 + self.z_gate_in(z_vec)
        gamma_out: Tensor = self.output_gain() * (1.0 + self.z_gate_out(z_vec))
        p_in = gamma_in.unsqueeze(1) * self.v_in
        p_out = gamma_out.unsqueeze(1) * self.v_out
        e_in = self.u_vocab @ p_in
        e_out = (self.u_vocab @ p_out) + torch.outer(
            self.vocab_freq_scale, self.freq_dir
        )
        return e_in, e_out

    def embed_tokens_fast(self, input_ids: Tensor, coordinate_z: Tensor) -> Tensor:
        """Compute O(N * r_v * d) token embeddings without materializing V x d."""
        z_vec = coordinate_z.to(
            device=self.u_vocab.device, dtype=torch.float32
        ).reshape(-1)
        gamma_in: Tensor = 1.0 + self.z_gate_in(z_vec)
        u_tok = F.embedding(input_ids, self.u_vocab)
        p_in = (gamma_in.unsqueeze(1) * self.v_in).to(u_tok.dtype)
        return u_tok @ p_in

    def lm_head_fast(self, hidden_states: Tensor, coordinate_z: Tensor) -> Tensor:
        """Compute factorized vocabulary logits algebraically matching emit_embeddings."""
        z_vec = coordinate_z.to(
            device=self.u_vocab.device, dtype=torch.float32
        ).reshape(-1)
        gamma_out: Tensor = self.output_gain() * (1.0 + self.z_gate_out(z_vec))
        p_out = (gamma_out.unsqueeze(1) * self.v_out).to(hidden_states.dtype)
        low_rank_h = F.linear(hidden_states, p_out)
        base_logits = F.linear(low_rank_h, self.u_vocab.to(hidden_states.dtype))
        freq_proj = (hidden_states * self.freq_dir.to(hidden_states.dtype)).sum(
            dim=-1, keepdim=True
        )
        return base_logits + freq_proj * self.vocab_freq_scale.to(
            hidden_states.dtype
        ).unsqueeze(0)


class SpectralRoleTemplateBank(nn.Module):
    """Overcomplete B-template spectral basis {U_b, V_b}_{b=1}^B for one operator role."""

    def __init__(
        self,
        d_out: int,
        d_in: int,
        num_templates: int,
        subrank: int,
        is_residual_out: bool,
        num_layers: int,
        generator: torch.Generator,
    ) -> None:
        super().__init__()
        self.d_out = d_out
        self.d_in = d_in
        self.num_templates = num_templates
        self.subrank = subrank
        self.total_modes = num_templates * subrank

        u_blocks = [
            _semi_orthogonal_init(d_out, subrank, generator, scale=1.0)
            for _ in range(num_templates)
        ]
        v_blocks = [
            _semi_orthogonal_init(d_in, subrank, generator, scale=1.0)
            for _ in range(num_templates)
        ]
        self.u_bank = nn.Parameter(torch.cat(u_blocks, dim=1))
        self.v_bank = nn.Parameter(torch.cat(v_blocks, dim=1))

        base_iso = math.sqrt(float(d_out) / float(self.total_modes))
        if is_residual_out:
            base_iso = base_iso * (0.5 / math.sqrt(2.0 * float(num_layers)))
        self.isometric_scale = base_iso

    def materialize(self, alpha: Tensor) -> Tensor:
        """Synthesize W_l(z) = sum_{b=1}^B U_b diag(alpha_b) V_b^T in R^{d_out x d_in}."""
        scaled_u = self.u_bank * alpha.reshape(1, -1)
        return scaled_u @ self.v_bank.T


class BasisBankHypernetwork(nn.Module):
    """Factorized depth-autoregressive hypernetwork H_phi(z, l, s_{l-1})."""

    def __init__(self, config: BasisBankConfig) -> None:
        super().__init__()
        self.cfg = config
        gen = torch.Generator(device="cpu").manual_seed(config.init_seed)

        self.lexical_bank = FactorizedLexicalBasisBank(config, gen)

        d_model = config.hidden_size
        d_kv = config.num_key_value_heads * config.head_dim
        d_ff = config.intermediate_size
        role_shapes: dict[str, tuple[int, int, bool]] = {
            "q_proj": (d_model, d_model, False),
            "k_proj": (d_kv, d_model, False),
            "v_proj": (d_kv, d_model, False),
            "o_proj": (d_model, d_model, True),
            "gate_proj": (d_ff, d_model, False),
            "up_proj": (d_ff, d_model, False),
            "down_proj": (d_model, d_ff, True),
        }

        self._role_banks: dict[str, SpectralRoleTemplateBank] = {
            name: SpectralRoleTemplateBank(
                d_out=shape[0],
                d_in=shape[1],
                num_templates=config.num_templates,
                subrank=config.template_subrank,
                is_residual_out=shape[2],
                num_layers=config.num_hidden_layers,
                generator=gen,
            )
            for name, shape in role_shapes.items()
        }
        self.role_banks = nn.ModuleDict(self._role_banks)

        c_dim = config.controller_dim
        m_modes = config.total_spectral_modes

        layer_codes = _semi_orthogonal_init(
            config.num_hidden_layers, c_dim, gen, scale=math.sqrt(float(c_dim))
        )
        self.layer_embeddings = nn.Parameter(layer_codes)
        self.init_h = nn.Linear(config.coord_dim, c_dim)
        self.init_c = nn.Linear(config.coord_dim, c_dim)
        nn.init.zeros_(self.init_h.weight)
        nn.init.zeros_(self.init_h.bias)
        nn.init.zeros_(self.init_c.weight)
        nn.init.zeros_(self.init_c.bias)

        self.rnn_cell = nn.LSTMCell(c_dim + 2 * len(ROLE_NAMES), c_dim)
        rnn_bound = 1.0 / math.sqrt(float(c_dim))
        with torch.no_grad():
            for rnn_param in self.rnn_cell.parameters():
                rnn_param.uniform_(-rnn_bound, rnn_bound, generator=gen)
        self.ctx_norm = nn.LayerNorm(c_dim)

        self._alpha_base_heads: dict[str, nn.Linear] = {}
        self._alpha_z_layer_gate: dict[str, nn.Linear] = {}
        self._alpha_z_proj: dict[str, nn.Linear] = {}
        for name in ROLE_NAMES:
            head = nn.Linear(c_dim, m_modes, bias=True)
            head.weight.data.copy_(
                _semi_orthogonal_init(
                    m_modes, c_dim, gen, scale=1.0 / math.sqrt(float(c_dim))
                )
            )
            nn.init.zeros_(head.bias)
            self._alpha_base_heads[name] = head

            lgate = nn.Linear(c_dim, m_modes, bias=True)
            nn.init.zeros_(lgate.weight)
            nn.init.ones_(lgate.bias)
            self._alpha_z_layer_gate[name] = lgate

            zproj = nn.Linear(config.coord_dim, m_modes, bias=False)
            nn.init.zeros_(zproj.weight)
            self._alpha_z_proj[name] = zproj

        self.alpha_base_heads = nn.ModuleDict(self._alpha_base_heads)
        self.alpha_z_layer_gate = nn.ModuleDict(self._alpha_z_layer_gate)
        self.alpha_z_proj = nn.ModuleDict(self._alpha_z_proj)

        self.in_ln_head = nn.Linear(c_dim, d_model)
        self.post_ln_head = nn.Linear(c_dim, d_model)
        nn.init.zeros_(self.in_ln_head.weight)
        nn.init.zeros_(self.in_ln_head.bias)
        nn.init.zeros_(self.post_ln_head.weight)
        nn.init.zeros_(self.post_ln_head.bias)

        self.final_norm_delta = nn.Parameter(torch.zeros(d_model, dtype=torch.float32))
        self.final_norm_z = nn.Linear(config.coord_dim, d_model, bias=False)
        nn.init.zeros_(self.final_norm_z.weight)

    def hypernetwork_sha256(self) -> str:
        """Compute canonical float32 SHA-256 over all hypernetwork parameters phi."""
        return _state_mapping_sha256(self.state_dict())

    def num_hypernetwork_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def roll_out_layer_controllers(
        self, coordinate_z: Tensor
    ) -> list[tuple[dict[str, Tensor], Tensor, Tensor]]:
        """Autoregressively evolve depth state s_l = LSTMCell([e_l, stats_{l-1}], s_{l-1})."""
        z_vec = coordinate_z.to(
            device=self.layer_embeddings.device, dtype=torch.float32
        ).reshape(1, -1)
        if z_vec.shape[1] != self.cfg.coord_dim:
            raise ValueError(
                f"Expected coordinate_z of dimension {self.cfg.coord_dim}, got {z_vec.shape[1]}"
            )
        h_state = torch.tanh(self.init_h(z_vec))
        c_state = torch.tanh(self.init_c(z_vec))
        prev_stats = torch.zeros(
            (1, 2 * len(ROLE_NAMES)), device=z_vec.device, dtype=torch.float32
        )

        layers_spec: list[tuple[dict[str, Tensor], Tensor, Tensor]] = []
        z_flat = z_vec.squeeze(0)
        for l_idx in range(self.cfg.num_hidden_layers):
            e_l = self.layer_embeddings[l_idx].unsqueeze(0)
            rnn_in = torch.cat((e_l, prev_stats), dim=-1)
            h_state, c_state = self.rnn_cell(rnn_in, (h_state, c_state))
            ctx: Tensor = self.ctx_norm(h_state + e_l).squeeze(0)

            alphas: dict[str, Tensor] = {}
            stat_list: list[Tensor] = []
            for rname in ROLE_NAMES:
                bank = self._role_banks[rname]
                base_a: Tensor = self._alpha_base_heads[rname](ctx)
                z_mod: Tensor = self._alpha_z_layer_gate[rname](
                    ctx
                ) * self._alpha_z_proj[rname](z_flat)
                alpha = bank.isometric_scale * (base_a + z_mod)
                alphas[rname] = alpha
                stat_list.append(alpha.mean().unsqueeze(0))
                stat_list.append(alpha.std(unbiased=False).unsqueeze(0))

            prev_stats = torch.cat(stat_list, dim=0).unsqueeze(0)
            in_ln_w: Tensor = 1.0 + 0.2 * torch.tanh(self.in_ln_head(ctx))
            post_ln_w: Tensor = 1.0 + 0.2 * torch.tanh(self.post_ln_head(ctx))
            layers_spec.append((alphas, in_ln_w, post_ln_w))

        return layers_spec

    def emit_final_norm(self, coordinate_z: Tensor) -> Tensor:
        z_vec = coordinate_z.to(
            device=self.final_norm_delta.device, dtype=torch.float32
        ).reshape(-1)
        z_term: Tensor = self.final_norm_z(z_vec)
        return 1.0 + 0.2 * torch.tanh(self.final_norm_delta + z_term)

    def forward_hidden(self, input_ids: Tensor, coordinate_z: Tensor) -> Tensor:
        """Execute factorized forward hidden-state rollout without materializing V x d."""
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape (batch, seq_len)")
        _bsz, seq_len = input_ids.shape
        hidden = self.lexical_bank.embed_tokens_fast(input_ids, coordinate_z)
        cos, sin = _build_rope_cache(
            seq_len=seq_len,
            head_dim=self.cfg.head_dim,
            rope_theta=self.cfg.rope_theta,
            device=hidden.device,
            dtype=hidden.dtype,
        )
        layers_spec = self.roll_out_layer_controllers(coordinate_z)
        for alphas, in_ln_w, post_ln_w in layers_spec:
            wq = self._role_banks["q_proj"].materialize(alphas["q_proj"])
            wk = self._role_banks["k_proj"].materialize(alphas["k_proj"])
            wv = self._role_banks["v_proj"].materialize(alphas["v_proj"])
            wo = self._role_banks["o_proj"].materialize(alphas["o_proj"])
            wg = self._role_banks["gate_proj"].materialize(alphas["gate_proj"])
            wu = self._role_banks["up_proj"].materialize(alphas["up_proj"])
            wd = self._role_banks["down_proj"].materialize(alphas["down_proj"])
            hidden = _llama_layer_functional(
                hidden,
                cos,
                sin,
                in_ln_w,
                post_ln_w,
                wq,
                wk,
                wv,
                wo,
                wg,
                wu,
                wd,
                self.cfg.num_attention_heads,
                self.cfg.num_key_value_heads,
                self.cfg.rms_norm_eps,
            )
        final_w = self.emit_final_norm(coordinate_z)
        return _rms_norm(hidden, final_w, self.cfg.rms_norm_eps)

    def forward_logits(self, input_ids: Tensor, coordinate_z: Tensor) -> Tensor:
        """Compute vocabulary logits directly through factorized BasisBank parameters."""
        h_final = self.forward_hidden(input_ids, coordinate_z)
        return self.lexical_bank.lm_head_fast(h_final, coordinate_z)

    @torch.no_grad()
    def emit_llama_state_dict(
        self,
        coordinate_z: Tensor,
        dtype: torch.dtype = torch.float32,
    ) -> dict[str, Tensor]:
        """Materialize standalone LlamaForCausalLM weights W(z) = H_phi(z, l, s_{l-1})."""
        e_in, e_out = self.lexical_bank.emit_embeddings(coordinate_z)
        state_dict: dict[str, Tensor] = {
            "model.embed_tokens.weight": e_in.detach().to(dtype).cpu().contiguous(),
            "lm_head.weight": e_out.detach().to(dtype).cpu().contiguous(),
            "model.norm.weight": (
                self.emit_final_norm(coordinate_z).detach().to(dtype).cpu().contiguous()
            ),
        }
        layers_spec = self.roll_out_layer_controllers(coordinate_z)
        for l_idx, (alphas, in_ln_w, post_ln_w) in enumerate(layers_spec):
            prefix = f"model.layers.{l_idx}"
            state_dict[f"{prefix}.input_layernorm.weight"] = (
                in_ln_w.detach().to(dtype).cpu().contiguous()
            )
            state_dict[f"{prefix}.post_attention_layernorm.weight"] = (
                post_ln_w.detach().to(dtype).cpu().contiguous()
            )
            for rname in ("q_proj", "k_proj", "v_proj", "o_proj"):
                w_attn = self._role_banks[rname].materialize(alphas[rname])
                state_dict[f"{prefix}.self_attn.{rname}.weight"] = (
                    w_attn.detach().to(dtype).cpu().contiguous()
                )
            for rname in ("gate_proj", "up_proj", "down_proj"):
                w_mlp = self._role_banks[rname].materialize(alphas[rname])
                state_dict[f"{prefix}.mlp.{rname}.weight"] = (
                    w_mlp.detach().to(dtype).cpu().contiguous()
                )
        return state_dict


@torch.no_grad()
def fit_tomographic_lexical_svd(
    logit_batches: Sequence[Tensor],
    *,
    lexical_rank: int,
    sketch_oversampling: int = 16,
    seed: int = 4242,
) -> TomographicLexicalInitResult:
    """Extract unigram mean prior and top-(r_v - 1) whitened lexical factors from logits.

    Operates strictly on black-box output logit batches of shape (..., V) without
    accessing teacher weights. Subtracts the per-position vocabulary mean (softmax
    shift gauge) and projects out the unigram mean prior before randomized range
    sketching and eigendecomposition in float64.
    """
    if not logit_batches:
        raise ValueError("logit_batches must be non-empty")
    if lexical_rank < 2:
        raise ValueError("lexical_rank must be at least 2")

    vocab_size = int(logit_batches[0].shape[-1])
    if vocab_size < lexical_rank:
        raise ValueError("vocab_size must be at least lexical_rank")

    target_subrank = lexical_rank - 1
    q_sketch = min(vocab_size, target_subrank + max(4, sketch_oversampling))
    gen = torch.Generator(device="cpu").manual_seed(seed)

    y_sketch = torch.zeros((vocab_size, q_sketch), dtype=torch.float64)
    mean_acc = torch.zeros(vocab_size, dtype=torch.float64)
    total_pos = 0

    for batch in logit_batches:
        if batch.shape[-1] != vocab_size:
            raise ValueError("All logit_batches must share the same vocab_size")
        l_mat = batch.detach().cpu().reshape(-1, vocab_size).to(torch.float64)
        l_centered = l_mat - l_mat.mean(dim=-1, keepdim=True)
        mean_acc += l_centered.sum(dim=0)
        total_pos += int(l_centered.shape[0])
        omega = torch.randn(
            (l_centered.shape[0], q_sketch), generator=gen, dtype=torch.float64
        )
        y_sketch += l_centered.T @ omega

    if total_pos < 2:
        raise ValueError("At least 2 probe positions are required for tomographic SVD")

    mean_prior = mean_acc / float(total_pos)
    prior_denom = float(mean_prior.dot(mean_prior).item()) + 1e-12
    y_orth = y_sketch - torch.outer(mean_prior, (mean_prior @ y_sketch) / prior_denom)
    q_range, r_range = torch.linalg.qr(y_orth, mode="reduced")
    signs_q = torch.where(torch.diagonal(r_range, 0) >= 0.0, 1.0, -1.0)
    q_range = q_range * signs_q.unsqueeze(0)

    b_cov = torch.zeros((q_range.shape[1], q_range.shape[1]), dtype=torch.float64)
    for batch in logit_batches:
        l_mat = batch.detach().cpu().reshape(-1, vocab_size).to(torch.float64)
        l_resid = l_mat - l_mat.mean(dim=-1, keepdim=True) - mean_prior.unsqueeze(0)
        proj = l_resid @ q_range
        b_cov += proj.T @ proj

    eigvals, eigvecs = torch.linalg.eigh(b_cov)
    idx_desc = torch.argsort(eigvals, descending=True)[:target_subrank]
    top_vecs = eigvecs[:, idx_desc]
    max_abs_idx = torch.argmax(top_vecs.abs(), dim=0)
    col_signs = torch.where(
        top_vecs[max_abs_idx, torch.arange(top_vecs.shape[1])] >= 0.0,
        1.0,
        -1.0,
    )
    top_vecs = top_vecs * col_signs.unsqueeze(0)

    u_basis = q_range @ top_vecs
    sigma = torch.sqrt(torch.clamp(eigvals[idx_desc] / float(total_pos), min=1e-12))
    w_lex = (u_basis * sigma.unsqueeze(0)).to(torch.float32).contiguous()

    return TomographicLexicalInitResult(
        whitened_basis=w_lex,
        unigram_mean_prior=mean_prior.to(torch.float32).contiguous(),
        singular_values=sigma.to(torch.float32).contiguous(),
        input_dc_row_frobenius=0.0,
        probe_positions=total_pos,
    )


@torch.no_grad()
def apply_zero_dc_wire_tomographic_lexical_init(
    hypernetwork: BasisBankHypernetwork,
    tomography: TomographicLexicalInitResult,
    *,
    freeze_auxiliary_freq_wire: bool = True,
) -> TomographicLexicalInitResult:
    """Install tomographic output-logit basis into U_vocab with zero input DC wire.

    Places the (r_v - 1) variance-whitened semantic columns in U_vocab[:, :r_v - 1]
    and the normalized unigram mean prior in column (r_v - 1), while zeroing
    V_in[r_v - 1, :] and the auxiliary rank-1 frequency carrier so the unigram DC
    mode acts solely on output logits without injecting a constant input embedding.
    """
    r_v = hypernetwork.cfg.lexical_rank
    v_sz = hypernetwork.cfg.vocab_size
    if tomography.whitened_basis.shape != (v_sz, r_v - 1):
        raise ValueError(
            f"Expected whitened_basis shape {(v_sz, r_v - 1)}, "
            f"got {tuple(tomography.whitened_basis.shape)}"
        )
    if tomography.unigram_mean_prior.shape != (v_sz,):
        raise ValueError(
            f"Expected unigram_mean_prior shape {(v_sz,)}, "
            f"got {tuple(tomography.unigram_mean_prior.shape)}"
        )

    dev = hypernetwork.lexical_bank.u_vocab.device
    w_lex = tomography.whitened_basis.to(device=dev, dtype=torch.float32)
    mean_prior = tomography.unigram_mean_prior.to(device=dev, dtype=torch.float32)

    w_std = float(w_lex.std(unbiased=False).item())
    mp_std = float(mean_prior.std(unbiased=False).item())
    scale_r = math.sqrt(float(r_v))
    w_normed = w_lex / (max(w_std, 1e-8) * scale_r)
    mp_normed = (mean_prior / (max(mp_std, 1e-8) * scale_r)).unsqueeze(1)

    hypernetwork.lexical_bank.u_vocab.copy_(torch.cat((w_normed, mp_normed), dim=1))
    hypernetwork.lexical_bank.v_in[r_v - 1, :].zero_()
    hypernetwork.lexical_bank.vocab_freq_scale.zero_()
    hypernetwork.lexical_bank.freq_dir.zero_()
    if freeze_auxiliary_freq_wire:
        hypernetwork.lexical_bank.vocab_freq_scale.requires_grad_(False)
        hypernetwork.lexical_bank.freq_dir.requires_grad_(False)

    dc_norm = float(
        torch.linalg.norm(hypernetwork.lexical_bank.v_in[r_v - 1, :]).item()
    )
    return TomographicLexicalInitResult(
        whitened_basis=tomography.whitened_basis,
        unigram_mean_prior=tomography.unigram_mean_prior,
        singular_values=tomography.singular_values,
        input_dc_row_frobenius=dc_norm,
        probe_positions=tomography.probe_positions,
    )


@torch.no_grad()
def evaluate_emitted_llama_state_dict_logits(
    state_dict: Mapping[str, Tensor],
    config: BasisBankConfig,
    input_ids: Tensor,
) -> Tensor:
    """Execute a standalone LlamaForCausalLM forward pass directly on an emitted state_dict."""
    if input_ids.ndim != 2:
        raise ValueError("input_ids must have shape (batch, seq_len)")
    embed_w = state_dict["model.embed_tokens.weight"].to(torch.float32)
    ids_cpu = input_ids.detach().cpu()
    hidden = F.embedding(ids_cpu, embed_w)
    cos, sin = _build_rope_cache(
        seq_len=int(ids_cpu.shape[1]),
        head_dim=config.head_dim,
        rope_theta=config.rope_theta,
        device=hidden.device,
        dtype=torch.float32,
    )
    for l_idx in range(config.num_hidden_layers):
        p = f"model.layers.{l_idx}"
        hidden = _llama_layer_functional(
            hidden,
            cos,
            sin,
            state_dict[f"{p}.input_layernorm.weight"].to(torch.float32),
            state_dict[f"{p}.post_attention_layernorm.weight"].to(torch.float32),
            state_dict[f"{p}.self_attn.q_proj.weight"].to(torch.float32),
            state_dict[f"{p}.self_attn.k_proj.weight"].to(torch.float32),
            state_dict[f"{p}.self_attn.v_proj.weight"].to(torch.float32),
            state_dict[f"{p}.self_attn.o_proj.weight"].to(torch.float32),
            state_dict[f"{p}.mlp.gate_proj.weight"].to(torch.float32),
            state_dict[f"{p}.mlp.up_proj.weight"].to(torch.float32),
            state_dict[f"{p}.mlp.down_proj.weight"].to(torch.float32),
            config.num_attention_heads,
            config.num_key_value_heads,
            config.rms_norm_eps,
        )
    normed = _rms_norm(
        hidden, state_dict["model.norm.weight"].to(torch.float32), config.rms_norm_eps
    )
    return F.linear(normed, state_dict["lm_head.weight"].to(torch.float32))


@torch.no_grad()
def verify_basisbank_emission_parity(
    hypernetwork: BasisBankHypernetwork,
    coordinate_z: Tensor,
    input_ids: Tensor,
    *,
    external_logits_fn: Callable[[Mapping[str, Tensor], Tensor], Tensor] | None = None,
    atol: float = 5e-3,
    min_cosine: float = 0.9999,
) -> BasisBankEmissionParityReport:
    """Verify FP32 forward-logit parity between H_phi and standalone emitted Llama weights."""
    was_training = hypernetwork.training
    hypernetwork.eval()
    try:
        phi_sha = hypernetwork.hypernetwork_sha256()
        emitted_sd = hypernetwork.emit_llama_state_dict(
            coordinate_z, dtype=torch.float32
        )
        sd_sha = _state_mapping_sha256(emitted_sd)

        expected_keys = 3 + 9 * hypernetwork.cfg.num_hidden_layers
        if len(emitted_sd) != expected_keys:
            raise RuntimeError(
                f"Expected {expected_keys} LlamaForCausalLM tensors, got {len(emitted_sd)}"
            )

        dev = next(hypernetwork.parameters()).device
        h_logits = (
            hypernetwork.forward_logits(input_ids.to(dev), coordinate_z.to(dev))
            .to(torch.float32)
            .cpu()
        )
        if external_logits_fn is not None:
            e_logits = (
                external_logits_fn(emitted_sd, input_ids.cpu()).to(torch.float32).cpu()
            )
        else:
            e_logits = evaluate_emitted_llama_state_dict_logits(
                emitted_sd, hypernetwork.cfg, input_ids
            )

        max_diff = float((h_logits - e_logits).abs().max().item())
        cos_sim = float(
            F.cosine_similarity(
                h_logits.reshape(1, -1), e_logits.reshape(1, -1), dim=-1
            ).item()
        )
        n_phi = hypernetwork.num_hypernetwork_parameters()
        n_emit = sum(int(t.numel()) for t in emitted_sd.values())
        verified = bool(max_diff <= atol and cos_sim >= min_cosine)
        return BasisBankEmissionParityReport(
            hypernetwork_sha256=phi_sha,
            state_dict_sha256=sd_sha,
            hypernetwork_parameter_count=n_phi,
            emitted_parameter_count=n_emit,
            compression_ratio=float(n_emit) / float(max(1, n_phi)),
            max_abs_logit_diff=max_diff,
            logit_cosine=cos_sim,
            parity_verified=verified,
        )
    finally:
        if was_training:
            hypernetwork.train()
