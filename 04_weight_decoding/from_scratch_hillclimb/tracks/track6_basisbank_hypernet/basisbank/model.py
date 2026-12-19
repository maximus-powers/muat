"""Factorized BasisBank Autoregressive Hypernetwork H_phi(z, l, s_{l-1}).

Emits full LlamaForCausalLM weights (d_target=512, distinct from 576-dim donor shapes)
from compact shared lexical and spectral basis banks conditioned on behavioral
coordinates z in R^{d_z} and depth-recurrent controller states s_{l-1}, without
referencing any pretrained Transformer weight tensors.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers import LlamaConfig


@dataclass
class BasisBankConfig:
    vocab_size: int = 49152
    hidden_size: int = 512
    intermediate_size: int = 1536
    num_hidden_layers: int = 12
    num_attention_heads: int = 8
    num_key_value_heads: int = 4
    max_position_embeddings: int = 2048
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    # BasisBank hypernetwork hyperparameters
    lexical_rank: int = 256
    num_templates: int = 16
    template_subrank: int = 32
    coord_dim: int = 32
    controller_dim: int = 256
    checkpoint_segment_size: int = 3
    init_seed: int = 20261219

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def total_spectral_modes(self) -> int:
        return self.num_templates * self.template_subrank

    def to_llama_config(self) -> LlamaConfig:
        return LlamaConfig(
            vocab_size=self.vocab_size,
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
            num_hidden_layers=self.num_hidden_layers,
            num_attention_heads=self.num_attention_heads,
            num_key_value_heads=self.num_key_value_heads,
            max_position_embeddings=self.max_position_embeddings,
            rms_norm_eps=self.rms_norm_eps,
            rope_theta=self.rope_theta,
            tie_word_embeddings=False,
            attention_bias=False,
            mlp_bias=False,
            hidden_act="silu",
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _semi_orthogonal_init(
    rows: int,
    cols: int,
    gen: torch.Generator,
    scale: float = 1.0,
) -> torch.Tensor:
    """Deterministic float64 QR semi-orthogonal initialization with positive R diagonal."""
    tall = rows >= cols
    m, n = (rows, cols) if tall else (cols, rows)
    raw = torch.randn((m, n), generator=gen, dtype=torch.float64)
    q, r = torch.linalg.qr(raw, mode="reduced")
    signs = torch.where(torch.diag(r) >= 0.0, 1.0, -1.0)
    q = q * signs.unsqueeze(0)
    mat = q if tall else q.T
    return (mat * scale).to(torch.float32).contiguous()


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    orig_dtype = x.dtype
    x_f32 = x.to(torch.float32)
    var = x_f32.pow(2).mean(dim=-1, keepdim=True)
    normed = x_f32 * torch.rsqrt(var + eps)
    return (normed * weight.to(torch.float32)).to(orig_dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def build_rope_cache(
    seq_len: int,
    head_dim: int,
    rope_theta: float,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (
        rope_theta
        ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / float(head_dim))
    )
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos().to(dtype)[None, None, :, :]
    sin = emb.sin().to(dtype)[None, None, :, :]
    return cos, sin


def repeat_kv_heads(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    bsz, n_kv, seq_len, head_dim = x.shape
    return (
        x[:, :, None, :, :]
        .expand(bsz, n_kv, n_rep, seq_len, head_dim)
        .reshape(bsz, n_kv * n_rep, seq_len, head_dim)
    )


def llama_layer_functional(
    hidden_states: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    in_ln_w: torch.Tensor,
    post_ln_w: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    wo: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    n_heads: int,
    n_kv_heads: int,
    rms_eps: float,
) -> torch.Tensor:
    bsz, seq_len, d_model = hidden_states.shape
    head_dim = d_model // n_heads
    n_rep = n_heads // n_kv_heads
    dt = hidden_states.dtype

    normed = rms_norm(hidden_states, in_ln_w, rms_eps)
    q = F.linear(normed, wq.to(dt)).view(bsz, seq_len, n_heads, head_dim).transpose(1, 2)
    k = F.linear(normed, wk.to(dt)).view(bsz, seq_len, n_kv_heads, head_dim).transpose(1, 2)
    v = F.linear(normed, wv.to(dt)).view(bsz, seq_len, n_kv_heads, head_dim).transpose(1, 2)

    q = (q * cos) + (rotate_half(q) * sin)
    k = (k * cos) + (rotate_half(k) * sin)
    k_rep = repeat_kv_heads(k, n_rep)
    v_rep = repeat_kv_heads(v, n_rep)

    attn_out = F.scaled_dot_product_attention(
        q.to(dt), k_rep.to(dt), v_rep.to(dt), attn_mask=None, dropout_p=0.0, is_causal=True
    )
    attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
    hidden_states = hidden_states + F.linear(attn_out, wo.to(dt))

    post_normed = rms_norm(hidden_states, post_ln_w, rms_eps)
    gate = F.silu(F.linear(post_normed, w_gate.to(dt)))
    up = F.linear(post_normed, w_up.to(dt))
    mlp_out = F.linear(gate * up, w_down.to(dt))
    return hidden_states + mlp_out


class FactorizedLexicalBank(nn.Module):
    """Shared lexical subspace basis U_vocab in R^{V x r_v} + z-conditioned projectors."""

    def __init__(self, cfg: BasisBankConfig, gen: torch.Generator) -> None:
        super().__init__()
        v_sz = cfg.vocab_size
        r_v = cfg.lexical_rank
        d = cfg.hidden_size
        d_z = cfg.coord_dim

        u_init = torch.randn((v_sz, r_v), generator=gen, dtype=torch.float32) / math.sqrt(
            float(r_v)
        )
        self.u_vocab = nn.Parameter(u_init)
        self.v_in = nn.Parameter(_semi_orthogonal_init(r_v, d, gen, scale=0.5))
        self.v_out = nn.Parameter(_semi_orthogonal_init(r_v, d, gen, scale=0.5))

        # Bilinear / linear coordinate gates gamma(z) = 1 + A * z for smooth Pareto interpolation
        self.z_gate_in = nn.Linear(d_z, r_v, bias=False)
        self.z_gate_out = nn.Linear(d_z, r_v, bias=False)
        nn.init.zeros_(self.z_gate_in.weight)
        nn.init.zeros_(self.z_gate_out.weight)

        # Rank-1 Zipfian unigram prior anchor + learnable output sharpness gain folded into lm_head.weight
        self.vocab_freq_scale = nn.Parameter(torch.zeros(v_sz, dtype=torch.float32))
        self.freq_dir = nn.Parameter(
            _semi_orthogonal_init(1, d, gen, scale=0.25).squeeze(0)
        )
        self.log_output_gain = nn.Parameter(torch.tensor([0.75], dtype=torch.float32))

    def _output_gain(self) -> torch.Tensor:
        return torch.exp(self.log_output_gain[0].clamp(-2.0, 3.5))

    def emit_embeddings(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z_vec = z.to(device=self.u_vocab.device, dtype=torch.float32).view(-1)
        gamma_in = 1.0 + self.z_gate_in(z_vec)
        gamma_out = self._output_gain() * (1.0 + self.z_gate_out(z_vec))
        p_in = gamma_in.unsqueeze(1) * self.v_in
        p_out = gamma_out.unsqueeze(1) * self.v_out
        e_in = self.u_vocab @ p_in
        e_out = (self.u_vocab @ p_out) + torch.outer(self.vocab_freq_scale, self.freq_dir)
        return e_in, e_out

    def embed_tokens_fast(self, input_ids: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Equivalent O(N * r_v * d) lookup without materializing full V x d on forward."""
        z_vec = z.to(device=self.u_vocab.device, dtype=torch.float32).view(-1)
        gamma_in = 1.0 + self.z_gate_in(z_vec)
        u_tok = F.embedding(input_ids, self.u_vocab)  # [B, T, r_v]
        p_in = (gamma_in.unsqueeze(1) * self.v_in).to(u_tok.dtype)
        return u_tok @ p_in

    def lm_head_fast(self, hidden_states: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Factorized O(N * r_v * d + N * r_v * V) output projection mathematically identical to E_out(z)."""
        z_vec = z.to(device=self.u_vocab.device, dtype=torch.float32).view(-1)
        gamma_out = self._output_gain() * (1.0 + self.z_gate_out(z_vec))
        p_out = (gamma_out.unsqueeze(1) * self.v_out).to(hidden_states.dtype)  # [r_v, d]
        low_rank_h = F.linear(hidden_states, p_out)  # [..., r_v]
        base_logits = F.linear(low_rank_h, self.u_vocab.to(hidden_states.dtype))  # [..., V]
        freq_proj = (hidden_states * self.freq_dir.to(hidden_states.dtype)).sum(
            dim=-1, keepdim=True
        )
        return base_logits + freq_proj * self.vocab_freq_scale.to(hidden_states.dtype).unsqueeze(0)


class SharedSpectralRoleBank(nn.Module):
    """Overcomplete B-template spectral basis {U_b, V_b}_{b=1}^B for one operator role."""

    def __init__(
        self,
        d_out: int,
        d_in: int,
        num_templates: int,
        subrank: int,
        is_residual_out: bool,
        num_layers: int,
        gen: torch.Generator,
    ) -> None:
        super().__init__()
        self.d_out = d_out
        self.d_in = d_in
        self.num_templates = num_templates
        self.subrank = subrank
        self.total_modes = num_templates * subrank

        # Initialize EACH template b=1..B independently with column-orthonormal bases
        # so distinct layers can route arbitrary input subspaces into overlapping output heads.
        u_blocks = [
            _semi_orthogonal_init(d_out, subrank, gen, scale=1.0)
            for _ in range(num_templates)
        ]
        v_blocks = [
            _semi_orthogonal_init(d_in, subrank, gen, scale=1.0)
            for _ in range(num_templates)
        ]
        self.u_bank = nn.Parameter(torch.cat(u_blocks, dim=1))  # [d_out, B * r_b]
        self.v_bank = nn.Parameter(torch.cat(v_blocks, dim=1))  # [d_in, B * r_b]

        base_iso = math.sqrt(float(d_out) / float(self.total_modes))
        if is_residual_out:
            base_iso = base_iso * (0.5 / math.sqrt(2.0 * float(num_layers)))
        self.isometric_scale = base_iso

    def materialize(self, alpha: torch.Tensor) -> torch.Tensor:
        """Emit W_l(z) = sum_{b=1}^B U_b diag(alpha_b) V_b^T in R^{d_out x d_in}."""
        scaled_u = self.u_bank * alpha.view(1, -1)
        return scaled_u @ self.v_bank.T


class BasisBankHypernetwork(nn.Module):
    """Category A Factorized BasisBank Autoregressive Hypernetwork H_phi(z, l, s_{l-1})."""

    ROLE_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

    def __init__(self, cfg: BasisBankConfig) -> None:
        super().__init__()
        self.cfg = cfg
        gen = torch.Generator(device="cpu").manual_seed(cfg.init_seed)

        self.lexical_bank = FactorizedLexicalBank(cfg, gen)

        d = cfg.hidden_size
        d_kv = cfg.num_key_value_heads * cfg.head_dim
        d_ff = cfg.intermediate_size
        role_shapes: dict[str, tuple[int, int, bool]] = {
            "q_proj": (d, d, False),
            "k_proj": (d_kv, d, False),
            "v_proj": (d_kv, d, False),
            "o_proj": (d, d, True),
            "gate_proj": (d_ff, d, False),
            "up_proj": (d_ff, d, False),
            "down_proj": (d, d_ff, True),
        }

        self.role_banks = nn.ModuleDict(
            {
                name: SharedSpectralRoleBank(
                    d_out=sh[0],
                    d_in=sh[1],
                    num_templates=cfg.num_templates,
                    subrank=cfg.template_subrank,
                    is_residual_out=sh[2],
                    num_layers=cfg.num_hidden_layers,
                    gen=gen,
                )
                for name, sh in role_shapes.items()
            }
        )

        # Depth-autoregressive controller s_l = LSTMCell([e_l, s_summary_{l-1}], s_{l-1})
        c_dim = cfg.controller_dim
        m_modes = cfg.total_spectral_modes

        layer_codes = _semi_orthogonal_init(
            cfg.num_hidden_layers, c_dim, gen, scale=math.sqrt(float(c_dim))
        )
        self.layer_embeddings = nn.Parameter(layer_codes)
        self.init_h = nn.Linear(cfg.coord_dim, c_dim)
        self.init_c = nn.Linear(cfg.coord_dim, c_dim)
        nn.init.zeros_(self.init_h.weight)
        nn.init.zeros_(self.init_h.bias)
        nn.init.zeros_(self.init_c.weight)
        nn.init.zeros_(self.init_c.bias)

        # Summary of previous layer emitted alpha norms (7 roles x 2 stats = 14)
        self.rnn_cell = nn.LSTMCell(c_dim + 14, c_dim)
        self.ctx_norm = nn.LayerNorm(c_dim)

        # Base universal depth spectral modulator + bilinear z-conditioned specialist modulator
        self.alpha_base_heads = nn.ModuleDict()
        self.alpha_z_layer_gate = nn.ModuleDict()
        self.alpha_z_proj = nn.ModuleDict()
        for name in self.ROLE_NAMES:
            head = nn.Linear(c_dim, m_modes, bias=True)
            head.weight.data.copy_(
                _semi_orthogonal_init(m_modes, c_dim, gen, scale=1.0 / math.sqrt(float(c_dim)))
            )
            nn.init.zeros_(head.bias)
            self.alpha_base_heads[name] = head

            lgate = nn.Linear(c_dim, m_modes, bias=True)
            nn.init.zeros_(lgate.weight)
            nn.init.ones_(lgate.bias)
            self.alpha_z_layer_gate[name] = lgate

            zproj = nn.Linear(cfg.coord_dim, m_modes, bias=False)
            nn.init.zeros_(zproj.weight)
            self.alpha_z_proj[name] = zproj

        # RMSNorm weight emitters (residual around 1.0)
        self.in_ln_head = nn.Linear(c_dim, d)
        self.post_ln_head = nn.Linear(c_dim, d)
        nn.init.zeros_(self.in_ln_head.weight)
        nn.init.zeros_(self.in_ln_head.bias)
        nn.init.zeros_(self.post_ln_head.weight)
        nn.init.zeros_(self.post_ln_head.bias)

        self.final_norm_delta = nn.Parameter(torch.zeros(d, dtype=torch.float32))
        self.final_norm_z = nn.Linear(cfg.coord_dim, d, bias=False)
        nn.init.zeros_(self.final_norm_z.weight)

    def hypernet_sha256(self) -> str:
        h = hashlib.sha256()
        for name, param in sorted(self.state_dict().items()):
            arr = param.detach().cpu().to(torch.float32).contiguous()
            h.update(f"{name}:{tuple(arr.shape)}:".encode("ascii"))
            h.update(arr.reshape(-1).view(torch.uint8).numpy().tobytes())
        return h.hexdigest()

    def num_hypernet_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def roll_out_layer_controllers(
        self, z: torch.Tensor
    ) -> list[tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]]:
        """Autoregressively roll out s_l across depth l = 0 .. L-1."""
        z_vec = z.to(device=self.layer_embeddings.device, dtype=torch.float32).view(1, -1)
        h_state = torch.tanh(self.init_h(z_vec))
        c_state = torch.tanh(self.init_c(z_vec))
        prev_stats = torch.zeros((1, 14), device=z_vec.device, dtype=torch.float32)

        layers_spec: list[tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]] = []
        for l_idx in range(self.cfg.num_hidden_layers):
            e_l = self.layer_embeddings[l_idx].unsqueeze(0)
            rnn_in = torch.cat([e_l, prev_stats], dim=-1)
            h_state, c_state = self.rnn_cell(rnn_in, (h_state, c_state))
            ctx = self.ctx_norm(h_state + e_l).squeeze(0)  # [c_dim]

            alphas: dict[str, torch.Tensor] = {}
            stat_list: list[torch.Tensor] = []
            z_flat = z_vec.squeeze(0)
            for rname in self.ROLE_NAMES:
                bank: SharedSpectralRoleBank = self.role_banks[rname]  # type: ignore[assignment]
                base_a = self.alpha_base_heads[rname](ctx)
                # Bilinear in (ctx, z) so simplex interpolation/extrapolation in z is smooth
                z_mod = self.alpha_z_layer_gate[rname](ctx) * self.alpha_z_proj[rname](z_flat)
                alpha = bank.isometric_scale * (base_a + z_mod)
                alphas[rname] = alpha
                stat_list.append(alpha.mean().unsqueeze(0))
                stat_list.append(alpha.std(unbiased=False).unsqueeze(0))

            prev_stats = torch.cat(stat_list, dim=0).unsqueeze(0)
            in_ln_w = 1.0 + 0.1 * self.in_ln_head(ctx)
            post_ln_w = 1.0 + 0.1 * self.post_ln_head(ctx)
            layers_spec.append((alphas, in_ln_w, post_ln_w))
        return layers_spec

    def emit_final_norm(self, z: torch.Tensor) -> torch.Tensor:
        z_flat = z.to(device=self.final_norm_delta.device, dtype=torch.float32).view(-1)
        return 1.0 + self.final_norm_delta + 0.1 * self.final_norm_z(z_flat)

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        z: torch.Tensor,
        use_checkpoint: bool = True,
    ) -> torch.Tensor:
        """Differentiable forward pass through all generated layers -> final normed hidden [B, T, d]."""
        _bsz, seq_len = input_ids.shape
        hidden = self.lexical_bank.embed_tokens_fast(input_ids, z)
        cos, sin = build_rope_cache(
            seq_len=seq_len,
            head_dim=self.cfg.head_dim,
            rope_theta=self.cfg.rope_theta,
            device=input_ids.device,
            dtype=hidden.dtype,
        )
        layers_spec = self.roll_out_layer_controllers(z)
        seg = max(1, self.cfg.checkpoint_segment_size)

        def run_single_layer(
            h_in: torch.Tensor,
            l_idx: int,
            alphas: dict[str, torch.Tensor],
            in_ln_w: torch.Tensor,
            post_ln_w: torch.Tensor,
        ) -> torch.Tensor:
            wq = self.role_banks["q_proj"].materialize(alphas["q_proj"])
            wk = self.role_banks["k_proj"].materialize(alphas["k_proj"])
            wv = self.role_banks["v_proj"].materialize(alphas["v_proj"])
            wo = self.role_banks["o_proj"].materialize(alphas["o_proj"])
            wg = self.role_banks["gate_proj"].materialize(alphas["gate_proj"])
            wu = self.role_banks["up_proj"].materialize(alphas["up_proj"])
            wd = self.role_banks["down_proj"].materialize(alphas["down_proj"])
            return llama_layer_functional(
                h_in,
                cos.to(h_in.dtype),
                sin.to(h_in.dtype),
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

        if use_checkpoint and self.training and torch.is_grad_enabled():
            for start in range(0, self.cfg.num_hidden_layers, seg):
                end = min(start + seg, self.cfg.num_hidden_layers)

                def segment_fn(h_seg: torch.Tensor, s_idx: int = start, e_idx: int = end) -> torch.Tensor:
                    cur = h_seg
                    for li in range(s_idx, e_idx):
                        al, iln, pln = layers_spec[li]
                        cur = run_single_layer(cur, li, al, iln, pln)
                    return cur

                hidden = checkpoint(segment_fn, hidden, use_reentrant=False)
        else:
            for li in range(self.cfg.num_hidden_layers):
                al, iln, pln = layers_spec[li]
                hidden = run_single_layer(hidden, li, al, iln, pln)

        final_w = self.emit_final_norm(z)
        return rms_norm(hidden, final_w, self.cfg.rms_norm_eps)

    def forward_logits(
        self,
        input_ids: torch.Tensor,
        z: torch.Tensor,
        use_checkpoint: bool = True,
    ) -> torch.Tensor:
        h_final = self.forward_hidden(input_ids, z, use_checkpoint=use_checkpoint)
        return self.lexical_bank.lm_head_fast(h_final, z)

    @torch.no_grad()
    def emit_llama_state_dict(
        self,
        z: torch.Tensor,
        dtype: torch.dtype = torch.float16,
    ) -> dict[str, torch.Tensor]:
        """Materialize full standalone LlamaForCausalLM state_dict W(z) = H_phi(z, l, s_{l-1})."""
        e_in, e_out = self.lexical_bank.emit_embeddings(z)
        sd: dict[str, torch.Tensor] = {
            "model.embed_tokens.weight": e_in.detach().to(dtype).cpu().contiguous(),
            "lm_head.weight": e_out.detach().to(dtype).cpu().contiguous(),
            "model.norm.weight": self.emit_final_norm(z).detach().to(dtype).cpu().contiguous(),
        }
        layers_spec = self.roll_out_layer_controllers(z)
        for l_idx, (alphas, in_ln_w, post_ln_w) in enumerate(layers_spec):
            p = f"model.layers.{l_idx}"
            sd[f"{p}.input_layernorm.weight"] = in_ln_w.detach().to(dtype).cpu().contiguous()
            sd[f"{p}.post_attention_layernorm.weight"] = (
                post_ln_w.detach().to(dtype).cpu().contiguous()
            )
            for rname in ("q_proj", "k_proj", "v_proj", "o_proj"):
                w = self.role_banks[rname].materialize(alphas[rname])
                sd[f"{p}.self_attn.{rname}.weight"] = w.detach().to(dtype).cpu().contiguous()
            for rname in ("gate_proj", "up_proj", "down_proj"):
                w = self.role_banks[rname].materialize(alphas[rname])
                sd[f"{p}.mlp.{rname}.weight"] = w.detach().to(dtype).cpu().contiguous()
        return sd


class DirectRandomInitControlModel(nn.Module):
    """Matched-architecture direct random-init Llama control (zero BasisBank sharing)."""

    def __init__(self, cfg: BasisBankConfig, seed: int = 20261220) -> None:
        super().__init__()
        from transformers import LlamaForCausalLM

        self.cfg = cfg
        torch.manual_seed(seed)
        self.llama = LlamaForCausalLM(cfg.to_llama_config())
        self.llama.gradient_checkpointing_enable()

    def state_sha256(self) -> str:
        h = hashlib.sha256()
        for name, param in sorted(self.llama.state_dict().items()):
            arr = param.detach().cpu().to(torch.float32).contiguous()
            h.update(f"{name}:{tuple(arr.shape)}:".encode("ascii"))
            h.update(arr.reshape(-1).view(torch.uint8).numpy().tobytes())
        return h.hexdigest()
