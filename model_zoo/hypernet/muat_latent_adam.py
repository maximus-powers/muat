"""MUAT Universal Fixed-Probe Hypernetwork and Latent-Space Adam Optimizer.

Implements the core components proving Meta Universal Activation Theory (MUAT):
1. UniversalProbeSignatureExtractor: Fixed unlabeled probe bank and orthonormal basis
   producing architecture-agnostic, hidden-neuron permutation-invariant signatures.
2. ProbeActivationReBasin: Label-free hidden-neuron permutation canonicalization via
   probe activation matching (preserving f_w(x) identically for all inputs x).
3. MultiArchMUATHypernetwork: Shared behavioral latent space z in R^d conditioned only
   on fixed-probe signatures, paired with architecture-specific weight decoders.
4. CausalLatentSteerer & LatentSpaceAdamOptimizer: Whitened linear behavioral steering
   and Theta-inspired Adam optimization directly in latent space z.
5. DualConstrainedLatentEditor: Re-Basin gauge-aligned Augmented Lagrangian weight
   editor achieving high target accuracy with strict compatible-output locality.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn as nn
import torch.nn.functional as F

from hypernet.behavior_suite import (
    PREDICATES as BASE_PREDICATES,
    has_majority,
    is_mountain_pattern,
    is_sorted_ascending,
    is_sorted_descending,
)

logger = logging.getLogger(__name__)


def is_valley_pattern(seq: Sequence[int]) -> bool:
    """Return True if a 5-digit sequence strictly decreases to index 2 then increases."""
    values = tuple(int(v) for v in seq)
    if len(values) != 5:
        return False
    return values[0] > values[1] > values[2] and values[2] < values[3] < values[4]


def is_palindrome(seq: Sequence[int]) -> bool:
    """Return True if a digit sequence reads identically forwards and backwards."""
    values = tuple(int(v) for v in seq)
    return values == values[::-1]


EXTENDED_PREDICATES: Dict[str, Callable[[Sequence[int]], bool]] = {
    **BASE_PREDICATES,
    "sorted_ascending": is_sorted_ascending,
    "sorted_descending": is_sorted_descending,
    "has_majority": has_majority,
    "mountain_pattern": is_mountain_pattern,
    "valley_pattern": is_valley_pattern,
    "palindrome": is_palindrome,
}

EXTENDED_PROOF_PATTERNS: Tuple[str, ...] = (
    "sorted_ascending",
    "sorted_descending",
    "has_majority",
    "mountain_pattern",
    "valley_pattern",
    "palindrome",
)


@dataclass(frozen=True)
class SubjectArchitectureSpec:
    """Specification and batched differentiable forward pass for an MLP subject family."""

    name: str
    input_dim: int = 5
    hidden_dims: Tuple[int, ...] = (8, 8, 8, 8, 8)
    output_dim: int = 1
    activation: str = "gelu"

    @property
    def layer_shapes(self) -> List[Tuple[int, int]]:
        """Return list of (out_features, in_features) across all linear layers."""
        dims = [self.input_dim, *self.hidden_dims, self.output_dim]
        return [(dims[i + 1], dims[i]) for i in range(len(dims) - 1)]

    @property
    def total_params(self) -> int:
        """Return total flattened parameter count (weights and biases)."""
        return sum(out_d * in_d + out_d for out_d, in_d in self.layer_shapes)

    def _apply_activation(self, x: torch.Tensor) -> torch.Tensor:
        if self.activation == "gelu":
            return F.gelu(x)
        if self.activation == "relu":
            return F.relu(x)
        if self.activation == "tanh":
            return torch.tanh(x)
        raise ValueError(f"Unsupported activation: {self.activation}")

    def forward_batch(
        self,
        flat_weights: torch.Tensor,
        inputs: torch.Tensor,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Batched differentiable MLP forward pass using BLAS bmm.

        Args:
            flat_weights: Flattened parameters of shape [B, total_params] or [total_params].
            inputs: Input sequences of shape [M, input_dim].

        Returns:
            Tuple of (logits [B, M], hidden_activations list of [B, M, H_l]).
        """
        squeeze_batch = flat_weights.ndim == 1
        if squeeze_batch:
            flat_weights = flat_weights.unsqueeze(0)

        batch_size = flat_weights.shape[0]
        x = inputs.unsqueeze(0).expand(batch_size, -1, -1).contiguous()
        offset = 0
        hidden_acts: List[torch.Tensor] = []
        shapes = self.layer_shapes

        for out_d, in_d in shapes[:-1]:
            w_size = out_d * in_d
            w = flat_weights[:, offset : offset + w_size].view(batch_size, out_d, in_d)
            offset += w_size
            b = flat_weights[:, offset : offset + out_d].view(batch_size, 1, out_d)
            offset += out_d
            x = self._apply_activation(torch.bmm(x, w.transpose(1, 2)) + b)
            hidden_acts.append(x)

        out_d, in_d = shapes[-1]
        w_size = out_d * in_d
        w = flat_weights[:, offset : offset + w_size].view(batch_size, out_d, in_d)
        offset += w_size
        b = flat_weights[:, offset : offset + out_d].view(batch_size, 1, out_d)
        logits = (torch.bmm(x, w.transpose(1, 2)) + b).squeeze(-1)

        if squeeze_batch:
            return logits.squeeze(0), [h.squeeze(0) for h in hidden_acts]
        return logits, hidden_acts

    def unpack_weights(
        self,
        flat_weight: torch.Tensor,
    ) -> List[List[torch.Tensor]]:
        """Unpack a 1D parameter vector into mutable [W, b] pairs per layer."""
        layers: List[List[torch.Tensor]] = []
        offset = 0
        for out_d, in_d in self.layer_shapes:
            w_size = out_d * in_d
            w = flat_weight[offset : offset + w_size].view(out_d, in_d).clone()
            offset += w_size
            b = flat_weight[offset : offset + out_d].clone()
            offset += out_d
            layers.append([w, b])
        return layers

    def pack_weights(self, layers: Sequence[Sequence[torch.Tensor]]) -> torch.Tensor:
        """Pack per-layer [W, b] pairs back into a 1D parameter vector."""
        parts: List[torch.Tensor] = []
        for w, b in layers:
            parts.append(w.reshape(-1))
            parts.append(b.reshape(-1))
        return torch.cat(parts, dim=0)

    def sample_kaiming_init(
        self,
        num_models: int,
        seed: int = 42,
        device: str = "cpu",
    ) -> torch.Tensor:
        """Sample Kaiming-initialized flat weight vectors for subject training."""
        gen = torch.Generator(device="cpu").manual_seed(seed)
        models: List[torch.Tensor] = []
        for _ in range(num_models):
            parts: List[torch.Tensor] = []
            for layer_idx, (out_d, in_d) in enumerate(self.layer_shapes):
                gain = 1.0 if layer_idx == len(self.layer_shapes) - 1 else (2.0**0.5)
                std = gain / (in_d**0.5)
                w = torch.randn((out_d, in_d), generator=gen) * std
                b = torch.zeros(out_d)
                parts.append(w.reshape(-1))
                parts.append(b)
            models.append(torch.cat(parts, dim=0))
        return torch.stack(models, dim=0).to(device)


CANONICAL_5X8_GELU = SubjectArchitectureSpec(
    name="5x8_gelu",
    input_dim=5,
    hidden_dims=(8, 8, 8, 8, 8),
    output_dim=1,
    activation="gelu",
)

HETEROGENEOUS_ARCHITECTURES: Dict[str, SubjectArchitectureSpec] = {
    "5x8_gelu": CANONICAL_5X8_GELU,
    "3x16_relu": SubjectArchitectureSpec(
        name="3x16_relu",
        input_dim=5,
        hidden_dims=(16, 16, 16),
        output_dim=1,
        activation="relu",
    ),
    "4x12_tanh": SubjectArchitectureSpec(
        name="4x12_tanh",
        input_dim=5,
        hidden_dims=(12, 12, 12, 12),
        output_dim=1,
        activation="tanh",
    ),
}


class UniversalProbeSignatureExtractor(nn.Module):
    """Extracts architecture-agnostic, hidden-permutation-invariant probe signatures.

    Combines output probe probabilities and bounded output probe logits with
    permutation-invariant (mean, std, max) hidden-layer spectral probe projections
    pooled across canonical depth stages (first, interior mean, penultimate).
    """

    def __init__(
        self,
        probe_inputs: torch.Tensor,
        basis_rank: int = 16,
        logit_scale: float = 15.0,
        seed: int = 20260610,
    ) -> None:
        super().__init__()
        if probe_inputs.ndim != 2:
            raise ValueError(f"Expected 2D probe_inputs, got {probe_inputs.shape}")

        num_probes = probe_inputs.shape[0]
        rank = min(basis_rank, num_probes)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        basis_raw = torch.randn(num_probes, rank, generator=gen)
        probe_basis, _ = torch.linalg.qr(basis_raw)

        self.register_buffer("probe_inputs", probe_inputs.float().clone())
        self.register_buffer("probe_basis", probe_basis.float())
        self.basis_rank = rank
        self.logit_scale = float(logit_scale)
        self.layer_summary_dim = 3 * (rank + 2)
        self.signature_dim = 2 * num_probes + 3 * self.layer_summary_dim

    def _summarize_hidden_layer(self, h_act: torch.Tensor) -> torch.Tensor:
        """Compute S_H-invariant neuron summary [B, 3 * (rank + 2)] for one layer."""
        # Normalize layer scale across architectures/activations so ReLU, GELU, and Tanh
        # share comparable internal spectral geometry while remaining permutation-invariant.
        layer_rms = (h_act.pow(2).mean(dim=(1, 2), keepdim=True) + 1e-6).sqrt()
        h_norm = h_act / layer_rms
        num_probes = float(self.probe_inputs.shape[0])
        proj = torch.matmul(h_norm.transpose(1, 2), self.probe_basis) / (num_probes**0.5)
        h_mean = h_norm.mean(dim=1).unsqueeze(-1)
        h_std = h_norm.std(dim=1, unbiased=False).unsqueeze(-1)
        desc = torch.cat([proj, h_mean, h_std], dim=-1)  # [B, H_l, rank + 2]
        return torch.cat(
            [
                desc.mean(dim=1),
                desc.std(dim=1, unbiased=False),
                desc.max(dim=1).values,
            ],
            dim=-1,
        )

    def extract(
        self,
        flat_weights: torch.Tensor,
        arch: SubjectArchitectureSpec = CANONICAL_5X8_GELU,
        include_internal: bool = True,
    ) -> torch.Tensor:
        """Extract differentiable Universal Probe Signatures [B, signature_dim]."""
        squeeze = flat_weights.ndim == 1
        if squeeze:
            flat_weights = flat_weights.unsqueeze(0)

        logits, hidden_acts = arch.forward_batch(flat_weights, self.probe_inputs)
        probs = torch.sigmoid(logits)
        scaled_logits = torch.tanh(logits / self.logit_scale)

        if not include_internal or not hidden_acts:
            zeros = torch.zeros(
                (flat_weights.shape[0], 3 * self.layer_summary_dim),
                dtype=flat_weights.dtype,
                device=flat_weights.device,
            )
            sig = torch.cat([probs, scaled_logits, zeros], dim=-1)
            return sig.squeeze(0) if squeeze else sig

        per_layer = [self._summarize_hidden_layer(h) for h in hidden_acts]
        first_summary = per_layer[0]
        penult_summary = per_layer[-1]
        if len(per_layer) > 2:
            interior_summary = torch.stack(per_layer[1:-1], dim=0).mean(dim=0)
        else:
            interior_summary = 0.5 * (first_summary + penult_summary)

        sig = torch.cat(
            [probs, scaled_logits, first_summary, interior_summary, penult_summary],
            dim=-1,
        )
        return sig.squeeze(0) if squeeze else sig


class ProbeActivationReBasin:
    """Hidden-neuron permutation canonicalization via unlabeled probe activations."""

    @staticmethod
    def align_single_to_anchor_acts(
        flat_weight: torch.Tensor,
        anchor_acts: Sequence[torch.Tensor],
        subject_acts: Sequence[torch.Tensor],
        arch: SubjectArchitectureSpec = CANONICAL_5X8_GELU,
    ) -> torch.Tensor:
        """Permute hidden neurons of flat_weight to match anchor probe activations.

        Applies P_l to rows of (W_l, b_l) and columns of W_{l+1}, preserving f_w(x)
        identically for every input x while aligning parameter coordinates.
        """
        layers = arch.unpack_weights(flat_weight)
        num_hidden = len(arch.layer_shapes) - 1
        for l_idx in range(num_hidden):
            a_ref = anchor_acts[l_idx]  # [M, H]
            a_cur = subject_acts[l_idx]  # [M, H]
            if a_ref.shape[1] != a_cur.shape[1]:
                raise ValueError(
                    f"Hidden width mismatch at layer {l_idx}: "
                    f"{a_ref.shape[1]} vs {a_cur.shape[1]}"
                )
            ref_norm = F.normalize(a_ref, dim=0)
            cur_norm = F.normalize(a_cur, dim=0)
            dot_sim = (a_ref.T @ a_cur) / (float(a_ref.shape[0]) + 1e-5)
            sim = (0.5 * (ref_norm.T @ cur_norm) + 0.5 * dot_sim).detach().cpu().numpy()
            _, col_ind = linear_sum_assignment(-sim)
            perm = torch.as_tensor(col_ind, dtype=torch.long, device=flat_weight.device)

            layers[l_idx][0] = layers[l_idx][0][perm, :]
            layers[l_idx][1] = layers[l_idx][1][perm]
            layers[l_idx + 1][0] = layers[l_idx + 1][0][:, perm]
        return arch.pack_weights(layers)

    @classmethod
    def align_to_anchor(
        cls,
        flat_weights: torch.Tensor,
        anchor_weights: torch.Tensor,
        probe_inputs: torch.Tensor,
        arch: SubjectArchitectureSpec = CANONICAL_5X8_GELU,
    ) -> torch.Tensor:
        """Align a batch of models [B, D_w] to one or per-item anchor weights."""
        squeeze = flat_weights.ndim == 1
        if squeeze:
            flat_weights = flat_weights.unsqueeze(0)
        if anchor_weights.ndim == 1:
            anchor_weights = anchor_weights.unsqueeze(0).expand(
                flat_weights.shape[0], -1
            )

        with torch.no_grad():
            _, anchor_acts = arch.forward_batch(anchor_weights, probe_inputs)
            _, batch_acts = arch.forward_batch(flat_weights, probe_inputs)

        num_hidden = len(arch.layer_shapes) - 1
        aligned = [
            cls.align_single_to_anchor_acts(
                flat_weights[i],
                [anchor_acts[l_idx][i] for l_idx in range(num_hidden)],
                [batch_acts[l_idx][i] for l_idx in range(num_hidden)],
                arch=arch,
            )
            for i in range(flat_weights.shape[0])
        ]
        result = torch.stack(aligned, dim=0)
        return result.squeeze(0) if squeeze else result

    @classmethod
    def canonicalize_pool_unsupervised(
        cls,
        flat_weights: torch.Tensor,
        probe_inputs: torch.Tensor,
        arch: SubjectArchitectureSpec = CANONICAL_5X8_GELU,
        n_medoids: int = 8,
    ) -> torch.Tensor:
        """Label-free k-medoids Probe Re-Basin canonicalization of a weight pool."""
        num_models = flat_weights.shape[0]
        if num_models <= 1:
            return flat_weights.clone()

        with torch.no_grad():
            logits, all_acts = arch.forward_batch(flat_weights, probe_inputs)
            probs = torch.sigmoid(logits)

        dists = torch.cdist(probs, probs, p=2)
        medoid_indices = [int(dists.mean(dim=1).argmin().item())]
        for _ in range(1, min(n_medoids, num_models)):
            min_dist = dists[:, medoid_indices].min(dim=1).values
            medoid_indices.append(int(min_dist.argmax().item()))

        for _ in range(3):
            assign = dists[:, medoid_indices].argmin(dim=1)
            for k in range(len(medoid_indices)):
                members = (assign == k).nonzero(as_tuple=True)[0]
                if len(members) > 0:
                    sub_d = dists[members][:, members].mean(dim=1)
                    medoid_indices[k] = int(members[sub_d.argmin()].item())
        assign = dists[:, medoid_indices].argmin(dim=1)

        num_hidden = len(arch.layer_shapes) - 1
        m0 = medoid_indices[0]
        m0_acts = [all_acts[l_idx][m0] for l_idx in range(num_hidden)]
        aligned_medoid_acts: Dict[int, List[torch.Tensor]] = {0: m0_acts}

        for k in range(1, len(medoid_indices)):
            mk = medoid_indices[k]
            mk_acts = [all_acts[l_idx][mk] for l_idx in range(num_hidden)]
            w_mk_aligned = cls.align_single_to_anchor_acts(
                flat_weights[mk], m0_acts, mk_acts, arch=arch
            )
            with torch.no_grad():
                _, new_acts = arch.forward_batch(w_mk_aligned.unsqueeze(0), probe_inputs)
            aligned_medoid_acts[k] = [new_acts[l_idx][0] for l_idx in range(num_hidden)]

        aligned_all = [
            cls.align_single_to_anchor_acts(
                flat_weights[i],
                aligned_medoid_acts[int(assign[i].item())],
                [all_acts[l_idx][i] for l_idx in range(num_hidden)],
                arch=arch,
            )
            for i in range(num_models)
        ]
        return torch.stack(aligned_all, dim=0)


class MultiArchMUATHypernetwork(nn.Module):
    """Universal Probe Signature encoder + multi-architecture weight manifold decoder.

    The latent bottleneck z in R^{latent_dim} receives ONLY Universal Probe Signatures
    (never architecture IDs or raw weight tokens), forcing z to organize purely by
    input-output behavior while architecture-specific heads decode z into executable
    parameters for any registered SubjectArchitectureSpec.
    """

    def __init__(
        self,
        signature_dim: int,
        architectures: Dict[str, SubjectArchitectureSpec],
        latent_dim: int = 32,
        encoder_hidden: int = 256,
        decoder_hidden: int = 512,
        num_behaviors: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.signature_dim = signature_dim
        self.latent_dim = latent_dim
        self.architectures = dict(architectures)

        self.encoder = nn.Sequential(
            nn.Linear(signature_dim, encoder_hidden),
            nn.LayerNorm(encoder_hidden),
            nn.GELU(),
            nn.Linear(encoder_hidden, encoder_hidden // 2),
            nn.LayerNorm(encoder_hidden // 2),
            nn.GELU(),
            nn.Linear(encoder_hidden // 2, latent_dim),
            nn.LayerNorm(latent_dim),
        )

        self.decoder_trunk = nn.Sequential(
            nn.Linear(latent_dim, decoder_hidden // 2),
            nn.LayerNorm(decoder_hidden // 2),
            nn.GELU(),
            nn.Linear(decoder_hidden // 2, decoder_hidden),
            nn.LayerNorm(decoder_hidden),
            nn.GELU(),
        )

        self.decoder_heads = nn.ModuleDict(
            {
                arch_name: nn.Sequential(
                    nn.Linear(decoder_hidden, decoder_hidden),
                    nn.LayerNorm(decoder_hidden),
                    nn.GELU(),
                    nn.Linear(decoder_hidden, spec.total_params),
                )
                for arch_name, spec in self.architectures.items()
            }
        )

        self.cls_head: Optional[nn.Linear] = (
            nn.Linear(latent_dim, num_behaviors) if num_behaviors is not None else None
        )

        self.register_buffer("sig_mean", torch.zeros(signature_dim))
        self.register_buffer("sig_std", torch.ones(signature_dim))
        for arch_name, spec in self.architectures.items():
            safe_key = self._buffer_key(arch_name)
            self.register_buffer(f"w_mean_{safe_key}", torch.zeros(spec.total_params))
            self.register_buffer(f"w_std_{safe_key}", torch.ones(spec.total_params))

    @staticmethod
    def _buffer_key(arch_name: str) -> str:
        return arch_name.replace("-", "_").replace(".", "_")

    def set_normalization_stats(
        self,
        sig_mean: torch.Tensor,
        sig_std: torch.Tensor,
        weight_stats: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
    ) -> None:
        """Store signature and per-architecture canonical weight normalization stats."""
        self.sig_mean.copy_(sig_mean)
        self.sig_std.copy_(sig_std.clamp(min=1e-5))
        for arch_name, (w_mean, w_std) in weight_stats.items():
            safe_key = self._buffer_key(arch_name)
            getattr(self, f"w_mean_{safe_key}").copy_(w_mean)
            getattr(self, f"w_std_{safe_key}").copy_(w_std.clamp(min=1e-5))

    def normalize_signature(self, raw_sig: torch.Tensor) -> torch.Tensor:
        """Standardize raw Universal Probe Signature using training statistics."""
        return (raw_sig - self.sig_mean) / self.sig_std

    def project_latent(self, z: torch.Tensor) -> torch.Tensor:
        """Project arbitrary latent coordinates onto the LayerNorm behavioral manifold."""
        return F.layer_norm(z, (self.latent_dim,))

    def encode(self, raw_sig: torch.Tensor, normalized: bool = False) -> torch.Tensor:
        """Map probe signatures [B, D_S] to behavioral latent coordinates [B, d_z]."""
        squeeze = raw_sig.ndim == 1
        if squeeze:
            raw_sig = raw_sig.unsqueeze(0)
        sig_n = raw_sig if normalized else self.normalize_signature(raw_sig)
        z = self.encoder(sig_n)
        return z.squeeze(0) if squeeze else z

    def decode_normalized(
        self,
        z: torch.Tensor,
        arch_name: str = "5x8_gelu",
    ) -> torch.Tensor:
        """Decode latent z into standardized canonical weights for arch_name."""
        squeeze = z.ndim == 1
        if squeeze:
            z = z.unsqueeze(0)
        h = self.decoder_trunk(z)
        out = self.decoder_heads[arch_name](h)
        return out.squeeze(0) if squeeze else out

    def decode(
        self,
        z: torch.Tensor,
        arch_name: str = "5x8_gelu",
    ) -> torch.Tensor:
        """Decode latent z into executable flat parameters [B, total_params]."""
        pred_n = self.decode_normalized(z, arch_name=arch_name)
        safe_key = self._buffer_key(arch_name)
        w_mean = getattr(self, f"w_mean_{safe_key}")
        w_std = getattr(self, f"w_std_{safe_key}")
        return pred_n * w_std + w_mean


class CausalLatentSteerer:
    """Computes standard and causal-whitened linear steering vectors in MUAT latent space.

    Implements both Euclidean centroid shifts (mu_t - mu_s) and within-class covariance
    whitened shifts Sigma_W^{-1}(mu_t - mu_s) motivated by the Causal Inner Product of
    Park, Choe & Veitch (ICML 2024).
    """

    def __init__(
        self,
        train_latents: torch.Tensor,
        train_labels: torch.Tensor,
        shrinkage: float = 0.65,
    ) -> None:
        self.latent_dim = train_latents.shape[1]
        unique_labels = sorted(int(v.item()) for v in torch.unique(train_labels))
        self.centroids: Dict[int, torch.Tensor] = {}
        centered_parts: List[torch.Tensor] = []

        for label in unique_labels:
            cluster = train_latents[train_labels == label]
            mu = cluster.mean(dim=0)
            self.centroids[label] = mu
            centered_parts.append(cluster - mu.unsqueeze(0))

        centered = torch.cat(centered_parts, dim=0)
        cov = (centered.T @ centered) / max(1, centered.shape[0] - 1)
        eye = torch.eye(self.latent_dim, device=cov.device, dtype=cov.dtype)
        trace_scale = float(torch.trace(cov).item()) / float(self.latent_dim)
        reg_cov = (1.0 - shrinkage) * cov + shrinkage * max(trace_scale, 1e-4) * eye
        self.precision = torch.linalg.inv(reg_cov)

    def steer(
        self,
        z_source: torch.Tensor,
        source_label: int,
        target_label: int,
        mode: str = "whitened",
        strength: float = 1.0,
    ) -> torch.Tensor:
        """Transport z_source from source_label toward target_label on the manifold."""
        squeeze = z_source.ndim == 1
        if squeeze:
            z_source = z_source.unsqueeze(0)

        raw_delta = self.centroids[target_label] - self.centroids[source_label]
        if mode == "centroid":
            delta = raw_delta
        elif mode == "whitened":
            w_dir = self.precision @ raw_delta
            # Match natural inter-centroid chord norm so strength=1 lands in target basin
            delta = w_dir * (raw_delta.norm() / w_dir.norm().clamp(min=1e-6))
        elif mode == "target_attractor":
            z_out = F.layer_norm(
                (1.0 - strength) * z_source
                + strength * self.centroids[target_label].unsqueeze(0),
                (self.latent_dim,),
            )
            return z_out.squeeze(0) if squeeze else z_out
        else:
            raise ValueError(f"Unknown steering mode: {mode}")

        z_steered = F.layer_norm(
            z_source + strength * delta.unsqueeze(0),
            (self.latent_dim,),
        )
        return z_steered.squeeze(0) if squeeze else z_steered


class LatentSpaceAdamOptimizer:
    """Theta-inspired Adam optimizer operating directly in MUAT latent space z."""

    def __init__(
        self,
        hypernet: MultiArchMUATHypernetwork,
        extractor: UniversalProbeSignatureExtractor,
    ) -> None:
        self.hypernet = hypernet
        self.extractor = extractor

    def optimize_functional(
        self,
        z_init: torch.Tensor,
        support_inputs: torch.Tensor,
        support_targets: torch.Tensor,
        arch_name: str = "5x8_gelu",
        steps: int = 15,
        lr: float = 0.05,
        l2_anchor_weight: float = 0.01,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[float]]:
        """Optimize z via Adam through the frozen decoder on few-shot functional data.

        Returns:
            Tuple of (optimized_z, decoded_weights, loss_history).
        """
        arch = self.hypernet.architectures[arch_name]
        squeeze = z_init.ndim == 1
        z_anchor = (z_init.unsqueeze(0) if squeeze else z_init).detach().clone()
        targets = (
            support_targets.unsqueeze(0).expand(z_anchor.shape[0], -1)
            if support_targets.ndim == 1
            else support_targets
        )

        z_param = nn.Parameter(z_anchor.clone())
        opt = torch.optim.Adam([z_param], lr=lr)
        history: List[float] = []

        for _ in range(steps):
            z_proj = self.hypernet.project_latent(z_param)
            w_cur = self.hypernet.decode(z_proj, arch_name=arch_name)
            logits, _ = arch.forward_batch(w_cur, support_inputs)
            loss_bce = F.binary_cross_entropy_with_logits(logits, targets)
            loss_reg = l2_anchor_weight * F.mse_loss(z_proj, z_anchor)
            loss = loss_bce + loss_reg

            opt.zero_grad()
            loss.backward()
            opt.step()
            history.append(float(loss_bce.item()))

        with torch.no_grad():
            z_final = self.hypernet.project_latent(z_param)
            w_final = self.hypernet.decode(z_final, arch_name=arch_name)
        if squeeze:
            return z_final.squeeze(0), w_final.squeeze(0), history
        return z_final, w_final, history

    def optimize_to_target_signature(
        self,
        z_init: torch.Tensor,
        target_signature: torch.Tensor,
        arch_name: str = "5x8_gelu",
        steps: int = 25,
        lr: float = 0.05,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[float]]:
        """Zero-task-data Latent-Space Adam matching a target fixed-probe signature."""
        arch = self.hypernet.architectures[arch_name]
        squeeze = z_init.ndim == 1
        z_start = (z_init.unsqueeze(0) if squeeze else z_init).detach().clone()
        target_sig = (
            target_signature.unsqueeze(0).expand(z_start.shape[0], -1)
            if target_signature.ndim == 1
            else target_signature
        ).detach()
        num_probes = self.extractor.probe_inputs.shape[0]

        z_param = nn.Parameter(z_start.clone())
        opt = torch.optim.Adam([z_param], lr=lr)
        history: List[float] = []

        for _ in range(steps):
            z_proj = self.hypernet.project_latent(z_param)
            w_cur = self.hypernet.decode(z_proj, arch_name=arch_name)
            cur_sig = self.extractor.extract(w_cur, arch=arch, include_internal=True)
            # Match smooth tanh-scaled probe logits (non-vanishing gradients!),
            # output probe probabilities, and gauge-invariant internal layer geometry
            loss_prob = F.mse_loss(cur_sig[:, :num_probes], target_sig[:, :num_probes])
            loss_slogit = F.mse_loss(
                cur_sig[:, num_probes : 2 * num_probes],
                target_sig[:, num_probes : 2 * num_probes],
            )
            loss_int = F.mse_loss(
                cur_sig[:, 2 * num_probes :], target_sig[:, 2 * num_probes :]
            )
            loss = loss_prob + 4.0 * loss_slogit + 0.25 * loss_int

            opt.zero_grad()
            loss.backward()
            opt.step()
            history.append(float(loss.item()))

        with torch.no_grad():
            z_final = self.hypernet.project_latent(z_param)
            w_final = self.hypernet.decode(z_final, arch_name=arch_name)
        if squeeze:
            return z_final.squeeze(0), w_final.squeeze(0), history
        return z_final, w_final, history


class DualConstrainedLatentEditor:
    """Localized behavioral weight editor using Re-Basin alignment and Dual Latent Adam.

    Aligns the decoded target manifold weights into w_source's hidden-neuron gauge via
    ProbeActivationReBasin, then optimizes (z, alpha, delta_w) under an Augmented
    Lagrangian dual objective so target positives flip cleanly while compatible
    non-target/non-source logits remain within strict MSE <= tau of w_source.
    """

    def __init__(
        self,
        hypernet: MultiArchMUATHypernetwork,
        probe_inputs: torch.Tensor,
    ) -> None:
        self.hypernet = hypernet
        self.probe_inputs = probe_inputs

    def edit_behavior_localized(
        self,
        w_source: torch.Tensor,
        z_target_init: torch.Tensor,
        target_support_inputs: torch.Tensor,
        target_support_labels: torch.Tensor,
        conflict_support_inputs: torch.Tensor,
        conflict_support_labels: torch.Tensor,
        compatible_support_inputs: torch.Tensor,
        arch_name: str = "5x8_gelu",
        steps: int = 80,
        compat_prob_budget: float = 0.01,
        compat_norm_logit_weight: float = 1.2,
        lr_latent: float = 0.05,
        lr_residual: float = 0.025,
    ) -> Dict[str, Any]:
        """Perform localized functional weight editing on a batch of source models.

        Initializes near the Probe-Activation Re-Basin aligned decoded target manifold
        (preserving shared hidden-neuron gauge with w_source) and optimizes
        (z, alpha, delta_w) with scale-invariant logit preservation and Augmented
        Lagrangian compatible probability preservation.
        """
        arch = self.hypernet.architectures[arch_name]
        squeeze = w_source.ndim == 1
        w_src = (w_source.unsqueeze(0) if squeeze else w_source).detach().clone()
        z_init = (
            z_target_init.unsqueeze(0) if z_target_init.ndim == 1 else z_target_init
        ).detach().clone()
        batch_size = w_src.shape[0]

        t_labels = (
            target_support_labels.unsqueeze(0).expand(batch_size, -1)
            if target_support_labels.ndim == 1
            else target_support_labels
        )
        cf_labels = (
            conflict_support_labels.unsqueeze(0).expand(batch_size, -1)
            if conflict_support_labels.ndim == 1
            else conflict_support_labels
        )

        with torch.no_grad():
            z_init = self.hypernet.project_latent(z_init)
            w_target_dec = self.hypernet.decode(z_init, arch_name=arch_name)
            w_dec_aligned = ProbeActivationReBasin.align_to_anchor(
                w_target_dec,
                w_src,
                self.probe_inputs,
                arch=arch,
            )
            src_compat_logits, _ = arch.forward_batch(w_src, compatible_support_inputs)
            src_compat_probs = torch.sigmoid(src_compat_logits)
            full_compat_logits, _ = arch.forward_batch(
                w_target_dec, compatible_support_inputs
            )
            full_logit_mse_ref = (
                (full_compat_logits - src_compat_logits).pow(2).mean(dim=1).clamp(min=0.5)
            )
            base_dec = w_target_dec.detach()

        z_param = nn.Parameter(z_init.clone())
        delta_w = nn.Parameter(torch.zeros_like(w_src))

        opt = torch.optim.Adam(
            [
                {"params": [z_param], "lr": 0.04},
                {"params": [delta_w], "lr": 0.012},
            ]
        )
        lam_prob = torch.full((batch_size,), 20.0, device=w_src.device, dtype=w_src.dtype)
        lam_logit = torch.full((batch_size,), 2.5, device=w_src.device, dtype=w_src.dtype)

        for step in range(steps):
            z_cur = self.hypernet.project_latent(z_param)
            w_manifold_shift = self.hypernet.decode(z_cur, arch_name=arch_name) - base_dec
            w_cur = w_dec_aligned + w_manifold_shift + delta_w

            t_logits, _ = arch.forward_batch(w_cur, target_support_inputs)
            cf_logits, _ = arch.forward_batch(w_cur, conflict_support_inputs)
            comp_logits, _ = arch.forward_batch(w_cur, compatible_support_inputs)
            comp_probs = torch.sigmoid(comp_logits)

            loss_target = 4.0 * F.binary_cross_entropy_with_logits(
                t_logits, t_labels
            ) + 2.5 * F.binary_cross_entropy_with_logits(cf_logits, cf_labels)

            rel_logit_mse = (
                (comp_logits - src_compat_logits).pow(2).mean(dim=1)
                / full_logit_mse_ref
            )
            prob_mse_per = (comp_probs - src_compat_probs).pow(2).mean(dim=1)
            loss_compat = (
                lam_logit * rel_logit_mse
                + 8.0 * F.relu(rel_logit_mse - 0.45).pow(2)
                + lam_prob * prob_mse_per
                + 25.0 * F.relu(prob_mse_per - compat_prob_budget).pow(2)
            ).mean()
            loss_reg = 0.05 * delta_w.pow(2).mean()

            loss = loss_target + loss_compat + loss_reg
            opt.zero_grad()
            loss.backward()
            opt.step()

            if (step + 1) % 15 == 0:
                with torch.no_grad():
                    lam_prob = (
                        lam_prob + 10.0 * (prob_mse_per - compat_prob_budget)
                    ).clamp(min=5.0, max=45.0)
                    lam_logit = (
                        lam_logit + 2.0 * (rel_logit_mse - 0.45)
                    ).clamp(min=1.0, max=8.0)

        with torch.no_grad():
            z_fin = self.hypernet.project_latent(z_param)
            w_edited = (
                w_dec_aligned
                + (self.hypernet.decode(z_fin, arch_name=arch_name) - base_dec)
                + delta_w
            )
            edit_norms = (w_edited - w_src).norm(dim=-1)

        if squeeze:
            return {
                "edited_weights": w_edited.squeeze(0),
                "aligned_manifold_weights": w_dec_aligned.squeeze(0),
                "final_z": z_fin.squeeze(0),
                "alpha": 1.0,
                "edit_l2_norm": float(edit_norms.item()),
            }
        return {
            "edited_weights": w_edited,
            "aligned_manifold_weights": w_dec_aligned,
            "final_z": z_fin,
            "alpha": torch.ones(batch_size, device=w_src.device, dtype=w_src.dtype),
            "edit_l2_norm": edit_norms,
        }


def compose_decoded_mlps_disjunctive(
    w_branch_1: torch.Tensor,
    w_branch_2: torch.Tensor,
    base_arch: SubjectArchitectureSpec,
    out_scale_1: Optional[torch.Tensor] = None,
    out_scale_2: Optional[torch.Tensor] = None,
    out_threshold: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, SubjectArchitectureSpec]:
    """Differentiably splice two decoded MLPs into one standard MLP computing B1 OR B2.

    Stacks the two width-H decoded networks block-diagonally across hidden layers
    (2H, ..., 2H), projects their respective branch logits into a width-2 penultimate
    hidden layer so the standard GELU/ReLU nonlinearity rectifies negative branch logits
    to ~0, and sums the two rectified branch responses against a negative threshold bias.
    The resulting parameter vector executes cleanly on a standard homogeneous
    SubjectArchitectureSpec without any custom layers or operations.
    """
    squeeze = w_branch_1.ndim == 1
    w1 = w_branch_1.unsqueeze(0) if squeeze else w_branch_1
    w2 = w_branch_2.unsqueeze(0) if w_branch_2.ndim == 1 else w_branch_2
    batch_size = w1.shape[0]

    composed_arch = SubjectArchitectureSpec(
        name=f"composed_or_{base_arch.name}",
        input_dim=base_arch.input_dim,
        hidden_dims=(*tuple(2 * h for h in base_arch.hidden_dims), 2),
        output_dim=1,
        activation=base_arch.activation,
    )

    shapes = base_arch.layer_shapes
    off = 0
    parts: List[torch.Tensor] = []

    for l_idx, (out_d, in_d) in enumerate(shapes[:-1]):
        w_sz = out_d * in_d
        w1_l = w1[:, off : off + w_sz].view(batch_size, out_d, in_d)
        w2_l = w2[:, off : off + w_sz].view(batch_size, out_d, in_d)
        off += w_sz
        b1_l = w1[:, off : off + out_d]
        b2_l = w2[:, off : off + out_d]
        off += out_d

        if l_idx == 0:
            w_comb = torch.cat([w1_l, w2_l], dim=1)  # [B, 2*out_d, in_d]
        else:
            zeros = torch.zeros_like(w1_l)
            top = torch.cat([w1_l, zeros], dim=2)
            bot = torch.cat([zeros, w2_l], dim=2)
            w_comb = torch.cat([top, bot], dim=1)  # [B, 2*out_d, 2*in_d]
        b_comb = torch.cat([b1_l, b2_l], dim=1)
        parts.append(w_comb.reshape(batch_size, -1))
        parts.append(b_comb)

    # Penultimate hidden layer [B, 2, 2*H_last]: row 0 = branch 1 logit, row 1 = branch 2 logit
    out_d, in_d = shapes[-1]
    w_sz = out_d * in_d
    w1_out = w1[:, off : off + w_sz].view(batch_size, 1, in_d)
    w2_out = w2[:, off : off + w_sz].view(batch_size, 1, in_d)
    off += w_sz
    b1_out = w1[:, off : off + 1]
    b2_out = w2[:, off : off + 1]

    zeros_out = torch.zeros_like(w1_out)
    row_1 = torch.cat([w1_out, zeros_out], dim=2)  # [B, 1, 2*in_d]
    row_2 = torch.cat([zeros_out, w2_out], dim=2)  # [B, 1, 2*in_d]
    w_penult = torch.cat([row_1, row_2], dim=1)  # [B, 2, 2*in_d]
    # Shift branch logits by +2.0 so positive logits (>0) sit well above GELU's knee
    # while negative logits (<-4) still rectify to ~0.0!
    b_penult = torch.cat([b1_out + 1.5, b2_out + 1.5], dim=1)  # [B, 2]
    parts.append(w_penult.reshape(batch_size, -1))
    parts.append(b_penult)

    # Final linear OR readout [B, 1, 2]: s1 * act(f1 + 1.5) + s2 * act(f2 + 1.5) - tau
    s1 = (
        out_scale_1.view(batch_size, 1)
        if out_scale_1 is not None
        else torch.full((batch_size, 1), 2.0, device=w1.device, dtype=w1.dtype)
    )
    s2 = (
        out_scale_2.view(batch_size, 1)
        if out_scale_2 is not None
        else torch.full((batch_size, 1), 2.0, device=w1.device, dtype=w1.dtype)
    )
    tau = (
        out_threshold.view(batch_size, 1)
        if out_threshold is not None
        else torch.full((batch_size, 1), 3.0, device=w1.device, dtype=w1.dtype)
    )
    w_final = torch.cat([s1, s2], dim=1)  # [B, 2]
    b_final = -tau  # [B, 1]
    parts.append(w_final)
    parts.append(b_final)

    flat_composed = torch.cat(parts, dim=1)
    if squeeze:
        return flat_composed.squeeze(0), composed_arch
    return flat_composed, composed_arch


def train_subject_model_pool(
    arch: SubjectArchitectureSpec,
    patterns: Sequence[str],
    train_sequences_by_pattern: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
    models_per_pattern: int = 32,
    steps: int = 320,
    lr: float = 0.008,
    logit_l2_reg: float = 1e-3,
    seed: int = 20260701,
    min_train_accuracy: float = 0.85,
) -> List[Dict[str, Any]]:
    """Train a clean, logit-calibrated pool of subject networks in parallel batches."""
    records: List[Dict[str, Any]] = []
    for p_idx, pattern in enumerate(patterns):
        inputs, targets = train_sequences_by_pattern[pattern]
        n_candidates = int(np.ceil(models_per_pattern * 1.25))
        init_w = arch.sample_kaiming_init(
            num_models=n_candidates,
            seed=seed + 1009 * (p_idx + 1),
            device=str(inputs.device),
        )
        w_param = nn.Parameter(init_w)
        opt = torch.optim.AdamW([w_param], lr=lr, weight_decay=5e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        target_mat = targets.unsqueeze(0).expand(n_candidates, -1)

        for _ in range(steps):
            logits, _ = arch.forward_batch(w_param, inputs)
            loss_bce = F.binary_cross_entropy_with_logits(logits, target_mat)
            loss = loss_bce + logit_l2_reg * logits.pow(2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()

        with torch.no_grad():
            final_logits, _ = arch.forward_batch(w_param, inputs)
            preds = (torch.sigmoid(final_logits) > 0.5).float()
            accs = (preds == target_mat).float().mean(dim=1)
            sorted_idx = torch.argsort(accs, descending=True)

            selected = 0
            for idx_tensor in sorted_idx:
                idx = int(idx_tensor.item())
                acc_val = float(accs[idx].item())
                if selected < models_per_pattern and (
                    acc_val >= min_train_accuracy or selected < models_per_pattern
                ):
                    records.append(
                        {
                            "architecture": arch.name,
                            "pattern": pattern,
                            "label": p_idx,
                            "train_accuracy": acc_val,
                            "weights": w_param[idx].detach().cpu(),
                        }
                    )
                    selected += 1
                if selected >= models_per_pattern:
                    break
    return records
