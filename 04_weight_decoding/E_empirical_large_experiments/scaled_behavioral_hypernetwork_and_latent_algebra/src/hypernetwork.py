"""Stratum-partitioned Lipschitz multi-subspace behavioral hypernetwork (E_psi, H_phi) and cramped control."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import nn
from transformers import LlamaConfig, LlamaForCausalLM

from src.probe_atlas import build_stratified_probe_atlas

CIRCUIT_STRATA_ORDER: tuple[str, ...] = (
    "prose",
    "world_facts",
    "arithmetic_math",
    "python_code",
    "symbolic_logic",
    "repetition_and_eos_control",
)


class TopicStratifiedProbeEncoder(nn.Module):
    """Encode centered probe log-odds S_P(M) into structured latent sheet Z in R^{M x d_z}."""

    def __init__(
        self,
        probe_count: int,
        top_k: int,
        num_slots: int,
        slot_dim: int,
        num_entity_slots: int,
    ) -> None:
        super().__init__()
        self.probe_count = probe_count
        self.top_k = top_k
        self.num_slots = num_slots
        self.slot_dim = slot_dim
        self.num_entity_slots = num_entity_slots

        if num_slots == 1 or num_entity_slots == 0:
            self.is_cramped = True
            self.cramped_net = nn.Sequential(
                nn.Linear(top_k * 2, 128, bias=False),
                nn.Tanh(),
                nn.Linear(128, slot_dim, bias=False),
            )
            return

        probes = build_stratified_probe_atlas(
            max_probes=probe_count, num_slots=num_slots
        )
        self.is_cramped = False

        even_lists: list[list[int]] = [[] for _ in range(num_entity_slots)]
        odd_lists: list[list[int]] = [[] for _ in range(num_entity_slots)]
        by_stratum: dict[str, list[int]] = {st: [] for st in CIRCUIT_STRATA_ORDER}

        for idx, item in enumerate(probes):
            if (
                item.stratum == "planted_novel_entities"
                and 0 <= item.entity_index < num_entity_slots
            ):
                if "Telemetryprobe::" in item.prompt:
                    even_lists[item.entity_index].append(idx)
                else:
                    odd_lists[item.entity_index].append(idx)
            elif item.stratum in by_stratum:
                by_stratum[item.stratum].append(idx)

        num_circuit_slots = max(1, num_slots - num_entity_slots)
        n_strata = len(CIRCUIT_STRATA_ORDER)
        base_q, rem_q = divmod(num_circuit_slots, n_strata)
        slot_counts = [
            max(1, base_q + (1 if s_i < rem_q else 0)) for s_i in range(n_strata)
        ]
        while sum(slot_counts) > num_circuit_slots:
            max_pos = slot_counts.index(max(slot_counts))
            slot_counts[max_pos] -= 1

        circuit_lists: list[list[int]] = []
        pool_matrix = torch.zeros(n_strata, num_circuit_slots, dtype=torch.float32)
        cursor = 0
        for s_i, st_name in enumerate(CIRCUIT_STRATA_ORDER):
            st_indices = by_stratum[st_name]
            k_slots = slot_counts[s_i]
            chunk_len = max(1, len(st_indices) // k_slots)
            for local_j in range(k_slots):
                start_p = local_j * chunk_len
                sub_lst = st_indices[start_p : start_p + chunk_len]
                if not sub_lst:
                    sub_lst = st_indices[:chunk_len]
                circuit_lists.append(sub_lst)
                pool_matrix[s_i, cursor] = 1.0 / float(k_slots)
                cursor += 1

        min_even = max(1, min(len(lst) for lst in even_lists))
        min_odd = max(1, min(len(lst) for lst in odd_lists))
        min_circ = max(1, min(len(lst) for lst in circuit_lists))

        even_idx_t = torch.tensor(
            [lst[:min_even] for lst in even_lists], dtype=torch.long
        )
        odd_idx_t = torch.tensor([lst[:min_odd] for lst in odd_lists], dtype=torch.long)
        circ_idx_t = torch.tensor(
            [lst[:min_circ] for lst in circuit_lists], dtype=torch.long
        )

        self.register_buffer("entity_even_indices", even_idx_t, persistent=False)
        self.register_buffer("entity_odd_indices", odd_idx_t, persistent=False)
        self.register_buffer("circuit_indices", circ_idx_t, persistent=False)
        self.register_buffer("circuit_stratum_pool", pool_matrix, persistent=False)

        # Linear additive single-model equivariant 34-feature entity slot encoder
        self.entity_code_proj = nn.Linear(34, slot_dim, bias=False)
        nn.init.orthogonal_(self.entity_code_proj.weight)

        # Pure single-stratum Lipschitz slotwise circuit encoder (0 cross-slot mixing, 0 LayerNorm)
        self.circuit_probe_l1 = nn.Linear(top_k, 128, bias=False)
        self.circuit_slot_out = nn.Linear(top_k + 128, slot_dim, bias=False)

    def extract_entity_slot_features(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract 34 cross-entity median-centered features and model-level fact gate from S_P(M)."""
        bsz = int(x.shape[0])
        even_idx = self.get_buffer("entity_even_indices")
        odd_idx = self.get_buffer("entity_odd_indices")
        em = x[:, even_idx, :18].mean(dim=2)
        om = x[:, odd_idx, :18].mean(dim=2)

        slot_unit_vs_dig = om[:, :, 10:18].max(dim=-1).values - om[:, :, :10].mean(
            dim=-1
        )
        model_fact_gap = slot_unit_vs_dig.median(dim=-1).values
        raw_fact_gate = torch.sigmoid((model_fact_gap - 5.0) * 2.0)
        clean_fact_gate = (F.relu(raw_fact_gate - 0.05) / 0.95).view(bsz, 1, 1)

        er = (em[:, :, :10] - em[:, :, :10].median(dim=1, keepdim=True).values) * 0.12
        or_ = (
            om[:, :, 10:18] - om[:, :, 10:18].median(dim=1, keepdim=True).values
        ) * 0.12
        p_dig = F.softmax(er[:, :, 1:9] * 2.5, dim=-1) - 0.125
        p_uni = F.softmax(or_[:, :, :8] * 2.5, dim=-1) - 0.125
        feat34 = torch.cat([er, or_, p_dig, p_uni], dim=-1)
        return feat34, clean_fact_gate

    def forward(self, probe_log_odds: torch.Tensor) -> torch.Tensor:
        """Encode single model S_P (P, K) or batch (B, P, K) into Z ([B,] M, d_z)."""
        unbatched = probe_log_odds.ndim == 2
        x = probe_log_odds.unsqueeze(0) if unbatched else probe_log_odds
        x = x[:, : self.probe_count, : self.top_k].float()
        bsz = int(x.shape[0])

        if self.is_cramped:
            scaled_x = torch.tanh(x * 0.125)
            feat = torch.cat(
                [scaled_x.mean(dim=1), scaled_x.std(dim=1, unbiased=False)], dim=-1
            )
            z_cramped: torch.Tensor = torch.tanh(self.cramped_net(feat)).unsqueeze(1)
            return z_cramped[0] if unbatched else z_cramped

        circ_idx = self.get_buffer("circuit_indices")
        ent_feat, clean_fact_gate = self.extract_entity_slot_features(x)
        z_ent = self.entity_code_proj(ent_feat) * clean_fact_gate

        circ_vals = torch.tanh(x[:, circ_idx, :] * 0.125)
        raw_mean = circ_vals.mean(dim=2)
        h_mean = torch.tanh(self.circuit_probe_l1(circ_vals)).mean(dim=2)
        z_circ = (
            torch.tanh(self.circuit_slot_out(torch.cat([raw_mean, h_mean], dim=-1)))
            * 2.0
        )

        z_full = torch.cat([z_ent, z_circ], dim=1)
        assert z_full.shape == (bsz, self.num_slots, self.slot_dim)
        return z_full[0] if unbatched else z_full


class MultiSubspaceMatrixEmitter(nn.Module):
    """Multi-subspace high-rank neural weight emitter spanning full rank across distinct tasks."""

    def __init__(
        self,
        d_out: int,
        d_in: int,
        num_subspaces: int,
        subspace_rank: int,
        ctrl_dim: int,
        use_full_rank_base: bool,
    ) -> None:
        super().__init__()
        self.d_out = d_out
        self.d_in = d_in
        self.num_subspaces = num_subspaces
        self.subspace_rank = min(subspace_rank, d_out, d_in)
        self.use_full_rank_base = use_full_rank_base

        if use_full_rank_base:
            self.base_carrier = nn.Parameter(torch.randn(d_out, d_in) * 0.015)
        else:
            self.cramped_base_left = nn.Parameter(
                torch.randn(d_out, self.subspace_rank) * 0.05
            )
            self.cramped_base_right = nn.Parameter(
                torch.randn(self.subspace_rank, d_in) * 0.05
            )

        scale_u = 0.04 / math.sqrt(float(self.subspace_rank))
        scale_v = 0.04 / math.sqrt(float(d_in))
        self.sub_left = nn.Parameter(
            torch.randn(num_subspaces, d_out, self.subspace_rank) * scale_u
        )
        self.sub_right = nn.Parameter(
            torch.randn(num_subspaces, self.subspace_rank, d_in) * scale_v
        )
        # Zero-anchored linear + nonlinear subspace router: strictly 0 when ctrl_delta == 0
        self.sub_gate = nn.Linear(ctrl_dim, num_subspaces, bias=False)
        self.sub_gate_nl_in = nn.Linear(ctrl_dim, ctrl_dim, bias=False)
        self.sub_gate_nl_out = nn.Linear(ctrl_dim, num_subspaces, bias=False)
        nn.init.normal_(self.sub_gate.weight, mean=0.0, std=0.05)
        nn.init.normal_(self.sub_gate_nl_in.weight, mean=0.0, std=0.10)
        nn.init.zeros_(self.sub_gate_nl_out.weight)

    def forward(self, ctrl_delta: torch.Tensor) -> torch.Tensor:
        """Emit (d_out, d_in) matrix from zero-anchored control vector ctrl_delta."""
        gates = self.sub_gate(ctrl_delta) + 0.35 * self.sub_gate_nl_out(
            torch.tanh(self.sub_gate_nl_in(ctrl_delta))
        )
        weighted_left = (
            (self.sub_left * gates.view(self.num_subspaces, 1, 1))
            .permute(1, 0, 2)
            .reshape(self.d_out, self.num_subspaces * self.subspace_rank)
        )
        stacked_right = self.sub_right.reshape(
            self.num_subspaces * self.subspace_rank, self.d_in
        )
        delta_mat = weighted_left @ stacked_right

        if self.use_full_rank_base:
            out_full: torch.Tensor = self.base_carrier + delta_mat
            return out_full
        out_cramped: torch.Tensor = (
            self.cramped_base_left @ self.cramped_base_right
        ) + delta_mat
        return out_cramped


class AssociativeEntityLayerHead(nn.Module):
    """Disjoint-slice SwiGLU (64 x c = d_inter) + rank-32 QKVO attention router for 64 entity slots."""

    def __init__(
        self,
        num_entities: int,
        slot_dim: int,
        channels_per_slot: int,
        d_hidden: int,
        d_inter: int,
        d_kv: int,
    ) -> None:
        super().__init__()
        self.num_entities = num_entities
        self.channels_per_slot = channels_per_slot
        self.d_hidden = d_hidden
        self.d_inter = d_inter
        self.d_kv = d_kv
        self.total_sliced = num_entities * channels_per_slot
        assert self.total_sliced <= d_inter

        r_a = min(32, d_kv, d_hidden)
        inv_h = 1.0 / math.sqrt(float(d_hidden))
        self.aq_u = nn.Parameter(torch.zeros(d_hidden, r_a))
        self.aq_v = nn.Parameter(torch.randn(r_a, d_hidden) * inv_h)
        self.ak_u = nn.Parameter(torch.zeros(d_kv, r_a))
        self.ak_v = nn.Parameter(torch.randn(r_a, d_hidden) * inv_h)
        self.av_u = nn.Parameter(torch.zeros(d_kv, r_a))
        self.av_v = nn.Parameter(torch.randn(r_a, d_hidden) * inv_h)
        self.ao_u = nn.Parameter(torch.zeros(d_hidden, r_a))
        self.ao_v = nn.Parameter(torch.randn(r_a, d_hidden) * inv_h)

        n_steps = 4 if (channels_per_slot >= 4 and channels_per_slot % 4 == 0) else 1
        self.n_steps = n_steps
        self.rep_v = channels_per_slot // n_steps
        self.ent_g = nn.Parameter(torch.randn(num_entities, 1, d_hidden) * 0.015)
        self.step_g = nn.Parameter(torch.randn(1, n_steps, d_hidden) * 0.015)
        self.ent_u = nn.Parameter(torch.randn(num_entities, 1, d_hidden) * 0.015)
        self.step_u = nn.Parameter(torch.randn(1, n_steps, d_hidden) * 0.015)
        self.down_val_l1 = nn.Linear(slot_dim, 128, bias=False)
        self.down_val_l2 = nn.Linear(128, d_hidden * channels_per_slot, bias=False)
        nn.init.normal_(self.down_val_l1.weight, std=0.05)
        nn.init.zeros_(self.down_val_l2.weight)

    def forward(self, entity_slot_deltas: torch.Tensor) -> dict[str, torch.Tensor]:
        """Emit zero-anchored attention router + disjoint SwiGLU slice updates."""
        sn = entity_slot_deltas.norm(dim=-1, keepdim=True)
        s_gate = torch.sigmoid((sn - 0.35) * 10.0) * (sn / (sn + 0.05))
        m_gate = s_gate.max().clamp(0.0, 1.0)
        # Normalize value input direction so two-pack sums match single-pack scale cleanly
        normed_slots = entity_slot_deltas / sn.clamp_min(1.0)
        h_v = torch.tanh(self.down_val_l1(normed_slots * s_gate)) * s_gate

        dq = m_gate * (self.aq_u @ self.aq_v)
        dk = m_gate * (self.ak_u @ self.ak_v)
        dv = m_gate * (self.av_u @ self.av_v)
        do = m_gate * (self.ao_u @ self.ao_v)

        gk_full = (self.ent_g + self.step_g).repeat_interleave(self.rep_v, dim=1)
        uk_full = (self.ent_u + self.step_u).repeat_interleave(self.rep_v, dim=1)
        dg_act = (gk_full * s_gate.unsqueeze(-1)).reshape(
            self.total_sliced, self.d_hidden
        )
        du_act = (uk_full * s_gate.unsqueeze(-1)).reshape(
            self.total_sliced, self.d_hidden
        )
        dd_act = (
            self.down_val_l2(h_v)
            .view(self.num_entities, self.d_hidden, self.channels_per_slot)
            .permute(1, 0, 2)
            .reshape(self.d_hidden, self.total_sliced)
        )
        if self.total_sliced < self.d_inter:
            pad_r = self.d_inter - self.total_sliced
            dg = F.pad(dg_act, (0, 0, 0, pad_r))
            du = F.pad(du_act, (0, 0, 0, pad_r))
            dd = F.pad(dd_act, (0, pad_r, 0, 0))
        else:
            dg, du, dd = dg_act, du_act, dd_act

        return {
            "dq": dq,
            "dk": dk,
            "dv": dv,
            "do": do,
            "dgate": dg,
            "dup": du,
            "ddown": dd,
        }


class AutoregressiveTransformerLayerEmitter(nn.Module):
    """Emit all weights of layer k conditioned on global circuit control, W_{1:k-1}, and R_{k-1}."""

    def __init__(
        self,
        d_hidden: int,
        d_inter: int,
        d_kv: int,
        num_subspaces: int,
        subspace_rank: int,
        kv_subspace_rank: int,
        ctrl_dim: int,
        slot_dim: int,
        use_full_rank_base: bool,
        has_entity_head: bool,
        num_entity_slots: int,
        entity_channels: int,
        early_terminal_rank: int,
    ) -> None:
        super().__init__()
        self.d_hidden = d_hidden
        self.d_inter = d_inter
        self.d_kv = d_kv

        self.prefix_gate = nn.Linear(ctrl_dim, ctrl_dim, bias=False)
        nn.init.zeros_(self.prefix_gate.weight)
        self.prefix_proj = nn.Linear(d_hidden + 8, ctrl_dim)

        self.q_head = MultiSubspaceMatrixEmitter(
            d_hidden,
            d_hidden,
            num_subspaces,
            subspace_rank,
            ctrl_dim,
            use_full_rank_base,
        )
        self.k_head = MultiSubspaceMatrixEmitter(
            d_kv,
            d_hidden,
            num_subspaces,
            kv_subspace_rank,
            ctrl_dim,
            use_full_rank_base,
        )
        self.v_head = MultiSubspaceMatrixEmitter(
            d_kv,
            d_hidden,
            num_subspaces,
            kv_subspace_rank,
            ctrl_dim,
            use_full_rank_base,
        )
        self.o_head = MultiSubspaceMatrixEmitter(
            d_hidden,
            d_hidden,
            num_subspaces,
            subspace_rank,
            ctrl_dim,
            use_full_rank_base,
        )
        self.gate_head = MultiSubspaceMatrixEmitter(
            d_inter,
            d_hidden,
            num_subspaces,
            subspace_rank,
            ctrl_dim,
            use_full_rank_base,
        )
        self.up_head = MultiSubspaceMatrixEmitter(
            d_inter,
            d_hidden,
            num_subspaces,
            subspace_rank,
            ctrl_dim,
            use_full_rank_base,
        )
        self.down_head = MultiSubspaceMatrixEmitter(
            d_hidden,
            d_inter,
            num_subspaces,
            subspace_rank,
            ctrl_dim,
            use_full_rank_base,
        )

        self.in_norm_base = nn.Parameter(torch.ones(d_hidden))
        self.in_norm_mod = nn.Linear(ctrl_dim, d_hidden, bias=False)
        nn.init.zeros_(self.in_norm_mod.weight)

        self.post_norm_base = nn.Parameter(torch.ones(d_hidden))
        self.post_norm_mod = nn.Linear(ctrl_dim, d_hidden, bias=False)
        nn.init.zeros_(self.post_norm_mod.weight)

        self.term_down_u = nn.Parameter(torch.zeros(d_hidden, early_terminal_rank))
        self.term_down_v = nn.Parameter(
            torch.randn(early_terminal_rank, d_inter) * (1.0 / math.sqrt(d_inter))
        )
        self.term_o_u = nn.Parameter(torch.zeros(d_hidden, early_terminal_rank))
        self.term_o_v = nn.Parameter(
            torch.randn(early_terminal_rank, d_hidden) * (1.0 / math.sqrt(d_hidden))
        )

        if has_entity_head and num_entity_slots > 0 and entity_channels > 0:
            self.entity_head: AssociativeEntityLayerHead | None = (
                AssociativeEntityLayerHead(
                    num_entities=num_entity_slots,
                    slot_dim=slot_dim,
                    channels_per_slot=entity_channels,
                    d_hidden=d_hidden,
                    d_inter=d_inter,
                    d_kv=d_kv,
                )
            )
        else:
            self.entity_head = None

    def forward(
        self,
        global_ctrl: torch.Tensor,
        entity_deltas: torch.Tensor | None,
        prefix_summary: torch.Tensor,
        is_early_terminal: bool,
    ) -> dict[str, torch.Tensor]:
        """Emit all weight tensors of a single LlamaDecoderLayer."""
        pref_feat = torch.tanh(self.prefix_proj(prefix_summary))
        pref_corr = torch.tanh(self.prefix_gate(global_ctrl)) * pref_feat
        ctrl = global_ctrl + pref_corr

        q_w = self.q_head(ctrl)
        k_w = self.k_head(ctrl)
        v_w = self.v_head(ctrl)
        o_w = self.o_head(ctrl)
        gate_w = self.gate_head(ctrl)
        up_w = self.up_head(ctrl)
        down_w = self.down_head(ctrl)

        if self.entity_head is not None and entity_deltas is not None:
            ed = self.entity_head(entity_deltas)
            q_w = q_w + ed["dq"]
            k_w = k_w + ed["dk"]
            v_w = v_w + ed["dv"]
            o_w = o_w + ed["do"]
            gate_w = gate_w + ed["dgate"]
            up_w = up_w + ed["dup"]
            down_w = down_w + ed["ddown"]

        if is_early_terminal:
            down_w = down_w + (self.term_down_u @ self.term_down_v)
            o_w = o_w + (self.term_o_u @ self.term_o_v)

        in_ln = self.in_norm_base + self.in_norm_mod(ctrl)
        post_ln = self.post_norm_base + self.post_norm_mod(ctrl)
        return {
            "self_attn.q_proj.weight": q_w,
            "self_attn.k_proj.weight": k_w,
            "self_attn.v_proj.weight": v_w,
            "self_attn.o_proj.weight": o_w,
            "mlp.gate_proj.weight": gate_w,
            "mlp.up_proj.weight": up_w,
            "mlp.down_proj.weight": down_w,
            "input_layernorm.weight": in_ln,
            "post_attention_layernorm.weight": post_ln,
        }


def _compute_gauge_invariant_layer_stats(
    layer_weights: dict[str, torch.Tensor],
) -> torch.Tensor:
    """Compute 8 permutation- and orthogonal-gauge-invariant circuit moments from W_{k-1}."""
    gate = layer_weights["mlp.gate_proj.weight"].float()
    up = layer_weights["mlp.up_proj.weight"].float()
    down = layer_weights["mlp.down_proj.weight"].float()
    q = layer_weights["self_attn.q_proj.weight"].float()
    v = layer_weights["self_attn.v_proj.weight"].float()
    o = layer_weights["self_attn.o_proj.weight"].float()

    g_norm = gate.norm(dim=1)
    u_norm = up.norm(dim=1)
    d_norm = down.norm(dim=0)
    paired_amp = (u_norm * d_norm).mean()
    paired_std = (u_norm * d_norm).std(unbiased=False)
    gu_cos = F.cosine_similarity(gate, up, dim=1).mean()
    return torch.stack(
        [
            g_norm.mean(),
            paired_amp,
            paired_std,
            gu_cos,
            q.norm() / math.sqrt(float(q.numel())),
            v.norm() / math.sqrt(float(v.numel())),
            o.norm() / math.sqrt(float(o.numel())),
            down.norm() / math.sqrt(float(down.numel())),
        ]
    )


def _advance_internal_anchor_residual(
    residual: torch.Tensor,
    layer_weights: dict[str, torch.Tensor],
    num_heads: int,
    num_kv_heads: int,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Run one causal GQA + SwiGLU block forward on internal synthetic anchor states."""
    in_ln = layer_weights["input_layernorm.weight"].float()
    rms_in = (
        residual * torch.rsqrt(residual.pow(2).mean(dim=-1, keepdim=True) + eps) * in_ln
    )

    bsz, seq_l, d_hid = rms_in.shape
    head_dim = d_hid // num_heads
    repeat_factor = num_heads // num_kv_heads

    q = (
        F.linear(rms_in, layer_weights["self_attn.q_proj.weight"].float())
        .view(bsz, seq_l, num_heads, head_dim)
        .transpose(1, 2)
    )
    k = (
        F.linear(rms_in, layer_weights["self_attn.k_proj.weight"].float())
        .view(bsz, seq_l, num_kv_heads, head_dim)
        .transpose(1, 2)
    )
    v = (
        F.linear(rms_in, layer_weights["self_attn.v_proj.weight"].float())
        .view(bsz, seq_l, num_kv_heads, head_dim)
        .transpose(1, 2)
    )

    if repeat_factor > 1:
        k = k.repeat_interleave(repeat_factor, dim=1)
        v = v.repeat_interleave(repeat_factor, dim=1)

    attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    attn_flat = attn_out.transpose(1, 2).contiguous().view(bsz, seq_l, d_hid)
    h_mid = residual + F.linear(
        attn_flat, layer_weights["self_attn.o_proj.weight"].float()
    )

    post_ln = layer_weights["post_attention_layernorm.weight"].float()
    rms_post = (
        h_mid * torch.rsqrt(h_mid.pow(2).mean(dim=-1, keepdim=True) + eps) * post_ln
    )
    gate = F.silu(F.linear(rms_post, layer_weights["mlp.gate_proj.weight"].float()))
    up = F.linear(rms_post, layer_weights["mlp.up_proj.weight"].float())
    mlp_out = F.linear(gate * up, layer_weights["mlp.down_proj.weight"].float())
    return h_mid + mlp_out


class BehavioralHypernetworkSystem(nn.Module):
    """Complete pure (E_psi, H_phi) behavioral hypernetwork with zero external donors."""

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        self.config = dict(config)
        self.probe_count = int(config["probe_count"])
        self.top_k = int(config["top_k_log_odds"])
        self.num_slots = int(config["num_latent_slots"])
        self.slot_dim = int(config["slot_dim"])
        self.num_entity_slots = int(config["num_entity_slots"])
        self.use_full_rank_base = bool(config["use_full_rank_base_carrier"])
        self.dyn_rank = int(config["dynamic_emission_rank"])
        self.trust_multiplier = float(config.get("radial_trust_multiplier", 1.35))

        num_subspaces = int(
            config.get("num_circuit_subspaces", 16 if self.use_full_rank_base else 1)
        )
        sub_rank = int(
            config.get("subspace_rank", 128 if self.use_full_rank_base else 16)
        )
        kv_sub_rank = int(
            config.get("kv_subspace_rank", 64 if self.use_full_rank_base else 16)
        )
        vocab_sub_rank = int(
            config.get("vocab_subspace_rank", 32 if self.use_full_rank_base else 16)
        )
        self.circuit_ctrl_dim = int(
            config.get("circuit_ctrl_dim", 24 if self.use_full_rank_base else 16)
        )
        early_term_rank = int(
            config.get("early_terminal_rank", 256 if self.use_full_rank_base else 16)
        )

        self.max_layers = int(config["target_subject_layers"])
        self.d_hidden = int(config["target_subject_hidden_size"])
        self.d_inter = int(config["target_subject_intermediate_size"])
        self.n_heads = int(config["target_subject_heads"])
        self.n_kv_heads = int(config["target_subject_kv_heads"])
        self.vocab_size = int(config["target_subject_vocab_size"])
        self.d_kv = (self.d_hidden // self.n_heads) * self.n_kv_heads

        self.encoder = TopicStratifiedProbeEncoder(
            probe_count=self.probe_count,
            top_k=self.top_k,
            num_slots=self.num_slots,
            slot_dim=self.slot_dim,
            num_entity_slots=self.num_entity_slots,
        )

        self.register_buffer(
            "base_latent_origin",
            torch.zeros(self.num_slots, self.slot_dim, dtype=torch.float32),
        )
        init_r0 = float(config.get("radial_trust_radius", 4.0))
        self.register_buffer(
            "ctrl_trust_radius",
            torch.tensor([init_r0], dtype=torch.float32),
        )

        num_circuit_slots = max(1, self.num_slots - self.num_entity_slots)
        if self.encoder.is_cramped:
            self.fine_slot_proj: nn.Linear | None = None
            self.global_ctrl_proj = nn.Linear(
                num_circuit_slots * self.slot_dim, self.circuit_ctrl_dim, bias=False
            )
        else:
            fine_d = min(4, self.slot_dim)
            self.fine_slot_proj = nn.Linear(self.slot_dim, fine_d, bias=False)
            ctrl_in_dim = (
                len(CIRCUIT_STRATA_ORDER) * self.slot_dim + num_circuit_slots * fine_d
            )
            self.global_ctrl_proj = nn.Linear(
                ctrl_in_dim, self.circuit_ctrl_dim, bias=False
            )

        self.embed_emitter = MultiSubspaceMatrixEmitter(
            d_out=self.vocab_size,
            d_in=self.d_hidden,
            num_subspaces=num_subspaces,
            subspace_rank=vocab_sub_rank,
            ctrl_dim=self.circuit_ctrl_dim,
            use_full_rank_base=self.use_full_rank_base,
        )

        anc_b = int(config["internal_anchor_batch"])
        anc_l = int(config["internal_anchor_seq_len"])
        self.internal_anchors = nn.Parameter(
            torch.randn(anc_b, anc_l, self.d_hidden) * 0.05
        )

        assoc_layers = {int(x) for x in config.get("entity_associative_layers", [])}
        ent_channels = int(config.get("entity_associative_channels_per_slot", 0))

        self.layer_emitters = nn.ModuleList(
            [
                AutoregressiveTransformerLayerEmitter(
                    d_hidden=self.d_hidden,
                    d_inter=self.d_inter,
                    d_kv=self.d_kv,
                    num_subspaces=num_subspaces,
                    subspace_rank=sub_rank,
                    kv_subspace_rank=kv_sub_rank,
                    ctrl_dim=self.circuit_ctrl_dim,
                    slot_dim=self.slot_dim,
                    use_full_rank_base=self.use_full_rank_base,
                    has_entity_head=(l_idx in assoc_layers),
                    num_entity_slots=self.num_entity_slots,
                    entity_channels=ent_channels,
                    early_terminal_rank=early_term_rank,
                )
                for l_idx in range(self.max_layers)
            ]
        )

        self.supported_depths: list[int] = [int(d) for d in config["supported_depths"]]
        self.final_norm_by_depth = nn.ParameterDict(
            {
                str(d): nn.Parameter(torch.ones(self.d_hidden))
                for d in self.supported_depths
            }
        )
        self.final_norm_mod = nn.Linear(
            self.circuit_ctrl_dim, self.d_hidden, bias=False
        )
        nn.init.zeros_(self.final_norm_mod.weight)

    def encoder_param_count(self) -> int:
        return sum(int(p.numel()) for p in self.encoder.parameters())

    def hypernet_param_count(self) -> int:
        total = sum(int(p.numel()) for p in self.parameters())
        return total - self.encoder_param_count()

    def subject_param_count(self, active_depth: int | None = None) -> int:
        depth = self.max_layers if active_depth is None else active_depth
        per_layer = (
            self.d_hidden * self.d_hidden * 2
            + self.d_kv * self.d_hidden * 2
            + self.d_inter * self.d_hidden * 3
            + self.d_hidden * 2
        )
        return self.vocab_size * self.d_hidden + depth * per_layer + self.d_hidden

    def metadata(self) -> dict[str, Any]:
        return {
            "regime": str(self.config["regime"]),
            "probe_count": self.probe_count,
            "num_latent_slots": self.num_slots,
            "slot_dim": self.slot_dim,
            "total_latent_floats": self.num_slots * self.slot_dim,
            "encoder_param_count": self.encoder_param_count(),
            "hypernet_param_count": self.hypernet_param_count(),
            "subject_param_count": self.subject_param_count(self.max_layers),
            "dynamic_emission_rank": self.dyn_rank,
            "spectral_energy_coverage": float(self.config["spectral_energy_coverage"]),
        }

    def encode_probes(self, probe_log_odds: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.encoder(probe_log_odds)
        return out

    def split_latent_deltas(
        self, latent_z: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        """Return zero-anchored (entity_deltas, circuit_deltas) relative to base_latent_origin."""
        origin = self.get_buffer("base_latent_origin")
        raw_delta = latent_z.float() - origin.float()
        if self.num_entity_slots > 0 and self.num_slots > self.num_entity_slots:
            return (
                raw_delta[: self.num_entity_slots],
                raw_delta[self.num_entity_slots :],
            )
        return None, raw_delta

    def compute_raw_circuit_ctrl(
        self, circ_deltas: torch.Tensor, apply_dropout: bool = False
    ) -> torch.Tensor:
        """Project stratum-partitioned circuit deltas into low-rank control space."""
        if self.encoder.is_cramped or self.fine_slot_proj is None:
            raw_c: torch.Tensor = self.global_ctrl_proj(circ_deltas.reshape(-1))
            return raw_c
        pool_w = self.encoder.get_buffer("circuit_stratum_pool")
        strata_means = pool_w @ circ_deltas
        fine_feat = self.fine_slot_proj(circ_deltas).reshape(-1)
        cat_feat = torch.cat([strata_means.reshape(-1), fine_feat], dim=-1)
        if apply_dropout and self.training:
            cat_feat = F.dropout(cat_feat, p=0.12, training=True)
        out_c: torch.Tensor = self.global_ctrl_proj(cat_feat)
        return out_c

    def apply_calibrated_trust_envelope(self, raw_ctrl: torch.Tensor) -> torch.Tensor:
        """Preserve exact gain=1 inside R_0 while smoothly saturating norm <= trust_multiplier * R_0."""
        r0 = self.get_buffer("ctrl_trust_radius")[0].clamp_min(1e-3)
        c_norm = raw_ctrl.norm()
        excess = F.relu(c_norm - r0)
        r_cap = r0 * max(0.05, self.trust_multiplier - 1.0)
        capped_norm = r0 + r_cap * (excess / (r_cap + excess + 1e-6))
        gain = torch.where(
            c_norm > r0,
            capped_norm / c_norm.clamp_min(1e-6),
            torch.ones_like(c_norm),
        )
        return raw_ctrl * gain

    def emit_weight_dict(
        self,
        latent_z: torch.Tensor,
        active_depth: int | None = None,
        out_dtype: torch.dtype = torch.bfloat16,
        apply_ctrl_dropout: bool = False,
    ) -> dict[str, torch.Tensor]:
        use_amp = latent_z.is_cuda and out_dtype == torch.bfloat16
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            return self._emit_weight_dict_impl(
                latent_z=latent_z,
                active_depth=active_depth,
                out_dtype=out_dtype,
                apply_ctrl_dropout=apply_ctrl_dropout,
            )

    def _emit_weight_dict_impl(
        self,
        latent_z: torch.Tensor,
        active_depth: int | None = None,
        out_dtype: torch.dtype = torch.bfloat16,
        apply_ctrl_dropout: bool = False,
    ) -> dict[str, torch.Tensor]:
        depth = self.max_layers if active_depth is None else active_depth
        if depth < 1 or depth > self.max_layers:
            raise ValueError(f"Unsupported active_depth={depth}")

        ent_deltas, circ_deltas = self.split_latent_deltas(latent_z)
        raw_ctrl = self.compute_raw_circuit_ctrl(
            circ_deltas, apply_dropout=apply_ctrl_dropout
        )
        global_ctrl = self.apply_calibrated_trust_envelope(raw_ctrl)

        embed_w = self.embed_emitter(global_ctrl).to(dtype=out_dtype)
        state: dict[str, torch.Tensor] = {
            "model.embed_tokens.weight": embed_w,
            "lm_head.weight": embed_w,
        }

        anchor_res = self.internal_anchors.float()
        gauge_stats = torch.zeros(8, device=latent_z.device, dtype=torch.float32)

        for k in range(depth):
            pooled_res = anchor_res.mean(dim=(0, 1))
            prefix_summary = torch.cat([pooled_res, gauge_stats], dim=0)
            is_early_terminal = (k == depth - 1) and (depth < self.max_layers)

            emitter = self.layer_emitters[k]
            assert isinstance(emitter, AutoregressiveTransformerLayerEmitter)
            layer_dict = emitter(
                global_ctrl=global_ctrl,
                entity_deltas=ent_deltas,
                prefix_summary=prefix_summary,
                is_early_terminal=is_early_terminal,
            )

            for sub_key, w_tensor in layer_dict.items():
                state[f"model.layers.{k}.{sub_key}"] = w_tensor.to(dtype=out_dtype)

            if k < depth - 1:
                gauge_stats = _compute_gauge_invariant_layer_stats(layer_dict)
                anchor_res = _advance_internal_anchor_residual(
                    residual=anchor_res,
                    layer_weights=layer_dict,
                    num_heads=self.n_heads,
                    num_kv_heads=self.n_kv_heads,
                )

        norm_key = (
            str(depth)
            if str(depth) in self.final_norm_by_depth
            else str(self.max_layers)
        )
        final_norm = self.final_norm_by_depth[norm_key] + self.final_norm_mod(
            global_ctrl
        )
        state["model.norm.weight"] = final_norm.to(dtype=out_dtype)
        return state

    def emit_entity_tail_weights(
        self,
        entity_deltas: torch.Tensor,
        start_layer: int,
        cached_anchor_res: torch.Tensor,
        cached_gauge_stats: torch.Tensor,
        cached_embed_w: torch.Tensor,
        cached_final_norm: torch.Tensor,
        trunk_ctrl: torch.Tensor | None = None,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> dict[str, torch.Tensor]:
        """Fast 4-layer tail emission at fixed trunk_ctrl for Phase 2A associative entity rollouts."""
        use_amp = entity_deltas.is_cuda and out_dtype == torch.bfloat16
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            zero_ctrl = (
                torch.zeros(
                    self.circuit_ctrl_dim,
                    device=entity_deltas.device,
                    dtype=torch.float32,
                )
                if trunk_ctrl is None
                else trunk_ctrl.float()
            )
            tail_state: dict[str, torch.Tensor] = {
                "model.embed_tokens.weight": cached_embed_w,
                "lm_head.weight": cached_embed_w,
                "model.norm.weight": cached_final_norm,
            }
            anchor_res = cached_anchor_res
            gauge_stats = cached_gauge_stats
            for offset, k in enumerate(range(start_layer, self.max_layers)):
                pooled_res = anchor_res.mean(dim=(0, 1))
                prefix_summary = torch.cat([pooled_res, gauge_stats], dim=0)
                emitter = self.layer_emitters[k]
                assert isinstance(emitter, AutoregressiveTransformerLayerEmitter)
                layer_dict = emitter(
                    global_ctrl=zero_ctrl,
                    entity_deltas=entity_deltas,
                    prefix_summary=prefix_summary,
                    is_early_terminal=False,
                )
                for sub_key, w_tensor in layer_dict.items():
                    tail_state[f"model.layers.{offset}.{sub_key}"] = w_tensor.to(
                        dtype=out_dtype
                    )
                if k < self.max_layers - 1:
                    gauge_stats = _compute_gauge_invariant_layer_stats(layer_dict)
                    anchor_res = _advance_internal_anchor_residual(
                        residual=anchor_res,
                        layer_weights=layer_dict,
                        num_heads=self.n_heads,
                        num_kv_heads=self.n_kv_heads,
                    )
            return tail_state

    def emit_standalone_llama(
        self,
        latent_z: torch.Tensor,
        active_depth: int | None = None,
    ) -> LlamaForCausalLM:
        depth = self.max_layers if active_depth is None else active_depth
        weights = self.emit_weight_dict(
            latent_z, active_depth=depth, out_dtype=torch.bfloat16
        )

        cfg = LlamaConfig(
            vocab_size=self.vocab_size,
            hidden_size=self.d_hidden,
            intermediate_size=self.d_inter,
            num_hidden_layers=depth,
            num_attention_heads=self.n_heads,
            num_key_value_heads=self.n_kv_heads,
            rms_norm_eps=1e-5,
            max_position_embeddings=2048,
            tie_word_embeddings=True,
        )
        cls_any: Any = LlamaForCausalLM
        llama: LlamaForCausalLM = cls_any(cfg).to(
            device=latent_z.device, dtype=torch.bfloat16
        )
        for name, param in llama.named_parameters():
            param.requires_grad_(False)
            param.copy_(weights[name].detach())
        llama.tie_weights()
        for param in llama.parameters():
            param.requires_grad_(False)
        llama.train(False)
        return llama


class StandaloneHypernetVerifierBridge:
    """Adapter implementing pure_emission_verifier.StandaloneHypernetworkAdapter."""

    def __init__(
        self, system: BehavioralHypernetworkSystem, device: torch.device
    ) -> None:
        self._system = system
        self._device = device

    def metadata(self) -> dict[str, Any]:
        return self._system.metadata()

    def encode_probes(self, probe_log_odds: torch.Tensor) -> torch.Tensor:
        return self._system.encode_probes(probe_log_odds.to(self._device))

    def emit_llama_model(
        self,
        latent_z: torch.Tensor,
        active_depth: int | None = None,
    ) -> LlamaForCausalLM:
        return self._system.emit_standalone_llama(
            latent_z.to(self._device), active_depth=active_depth
        )


def export_standalone_checkpoint(
    system: BehavioralHypernetworkSystem,
    tokenizer_src_dir: Path,
    export_dir: Path,
) -> None:
    export_dir.mkdir(parents=True, exist_ok=True)
    spec = {"entrypoint": "src.hypernetwork:load_standalone_hypernetwork"}
    (export_dir / "adapter_spec.json").write_text(
        json.dumps(spec, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (export_dir / "hypernet_config.json").write_text(
        json.dumps(system.config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    tensors_to_save: dict[str, torch.Tensor] = {}
    fp32_buffers = {"base_latent_origin", "ctrl_trust_radius"}
    for k, v in system.state_dict().items():
        if v.ndim >= 2 and v.dtype == torch.float32 and k not in fp32_buffers:
            tensors_to_save[k] = v.detach().to(torch.bfloat16).cpu().contiguous()
        else:
            tensors_to_save[k] = v.detach().cpu().contiguous()
    save_file(tensors_to_save, str(export_dir / "hypernet.safetensors"))

    dst_tok = export_dir / "tokenizer"
    dst_tok.mkdir(parents=True, exist_ok=True)
    for item in tokenizer_src_dir.iterdir():
        if item.is_file() and item.suffix not in {
            ".safetensors",
            ".pt",
            ".pth",
            ".bin",
            ".ckpt",
        }:
            (dst_tok / item.name).write_bytes(item.read_bytes())


def load_standalone_hypernetwork(
    isolated_dir: Path,
    device: torch.device,
) -> StandaloneHypernetVerifierBridge:
    cfg: dict[str, Any] = json.loads(
        (isolated_dir / "hypernet_config.json").read_text(encoding="utf-8")
    )
    system = BehavioralHypernetworkSystem(cfg)
    saved = load_file(str(isolated_dir / "hypernet.safetensors"), device="cpu")
    with torch.no_grad():
        own_state = system.state_dict()
        for k, target_t in own_state.items():
            if k in saved:
                target_t.copy_(saved[k].to(dtype=target_t.dtype))
    system = system.to(device)
    system.train(False)
    for p in system.parameters():
        p.requires_grad_(False)
    return StandaloneHypernetVerifierBridge(system, device=device)
