"""End-to-end leak-free empirical proof of Meta Universal Activation Theory (MUAT) + Latent-Space Adam.

Executes a 5-pillar experimental suite with strict zero-sequence-overlap guarantees
and zero access to any sealed historical final_subjects.json files:
  Pillar 1: Universal Behavioral Organization Across Heterogeneous Architectures (LOAO)
  Pillar 2: Multi-Behavior Zero-Shot Functional Weight Decoding (6 behaviors x 3 archs + V2 dev)
  Pillar 3: Zero-Shot Cross-Architecture Functional Translation (6 directed arch pairs)
  Pillar 4: Latent-Space Adam vs. Raw Weight-Space Adam & Zero-Data Signature Optimization
  Pillar 5: Dual-Constrained Localized Weight Editing & Multi-Behavior Composition (B1 OR B2)

Outputs machine-verifiable JSON and Markdown report to runs/muat_theorem_proof/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_ZOO_ROOT = REPO_ROOT / "model_zoo"
if str(MODEL_ZOO_ROOT) not in sys.path:
    sys.path.insert(0, str(MODEL_ZOO_ROOT))

from hypernet.behavior_suite import (  # noqa: E402
    CLEAN_PROOF_PATTERNS,
    build_clean_behavior_suite,
    enumerate_sequence_universe,
)
from hypernet.muat_latent_adam import (  # noqa: E402
    CANONICAL_5X8_GELU,
    EXTENDED_PREDICATES,
    EXTENDED_PROOF_PATTERNS,
    HETEROGENEOUS_ARCHITECTURES,
    CausalLatentSteerer,
    DualConstrainedLatentEditor,
    LatentSpaceAdamOptimizer,
    MultiArchMUATHypernetwork,
    ProbeActivationReBasin,
    SubjectArchitectureSpec,
    UniversalProbeSignatureExtractor,
    compose_decoded_mlps_disjunctive,
    train_subject_model_pool,
)
from hypernet.paired_contrast import build_digit_probe_examples  # noqa: E402

logger = logging.getLogger(__name__)


def _sha256_json(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_disjoint_six_behavior_suite(
    patterns: Sequence[str] = EXTENDED_PROOF_PATTERNS,
    heldout_per_class: int = 72,
    support_per_class: int = 160,
    num_probes: int = 256,
    seed: int = 20260715,
) -> Dict[str, Any]:
    """Partition {0..9}^5 into strictly disjoint heldout, support, and fixed-probe sets."""
    universe = enumerate_sequence_universe(seq_len=5, base=10)
    predicates = {pat: EXTENDED_PREDICATES[pat] for pat in patterns}

    positives_by_pat = {
        pat: [seq for seq in universe if predicates[pat](seq)] for pat in patterns
    }
    generic_negatives = [
        seq
        for seq in universe
        if not any(predicates[pat](seq) for pat in patterns)
    ]

    # Step 1: Carve out and seal heldout test sequences FIRST so neither support nor probes
    # can ever intersect heldout evaluation inputs.
    heldout: Dict[str, Dict[str, List[List[int]]]] = {}
    heldout_set: set[Tuple[int, ...]] = set()

    for pat in patterns:
        rng_pos = random.Random(f"{seed}:heldout:pos:{pat}")
        pos_candidates = [seq for seq in positives_by_pat[pat] if seq not in heldout_set]
        rng_pos.shuffle(pos_candidates)
        h_pos = pos_candidates[:heldout_per_class]
        heldout_set.update(h_pos)

    for pat in patterns:
        rng_neg = random.Random(f"{seed}:heldout:neg:{pat}")
        hard_candidates = [
            seq
            for other_pat in patterns
            if other_pat != pat
            for seq in positives_by_pat[other_pat]
            if not predicates[pat](seq) and seq not in heldout_set
        ]
        # Deduplicate while preserving deterministic order
        hard_unique = list(dict.fromkeys(hard_candidates))
        rng_neg.shuffle(hard_unique)
        n_hard = heldout_per_class // 2
        h_hard = hard_unique[:n_hard]

        easy_candidates = [seq for seq in generic_negatives if seq not in heldout_set]
        rng_neg.shuffle(easy_candidates)
        h_easy = easy_candidates[: heldout_per_class - len(h_hard)]
        h_neg = h_hard + h_easy
        rng_neg.shuffle(h_neg)
        heldout_set.update(h_neg)

    # Rebuild heldout dict cleanly after sealing heldout_set
    #Wait: ensure per-pattern positives/negatives are stored cleanly
    heldout_set_check: set[Tuple[int, ...]] = set()
    for pat in patterns:
        rng_pos = random.Random(f"{seed}:heldout:pos:{pat}")
        pos_candidates = [
            seq for seq in positives_by_pat[pat] if seq not in heldout_set_check
        ]
        rng_pos.shuffle(pos_candidates)
        h_pos = pos_candidates[:heldout_per_class]
        heldout_set_check.update(h_pos)
        heldout[pat] = {"positive": [list(s) for s in h_pos], "negative": []}

    for pat in patterns:
        rng_neg = random.Random(f"{seed}:heldout:neg:{pat}")
        hard_candidates = list(
            dict.fromkeys(
                seq
                for other_pat in patterns
                if other_pat != pat
                for seq in positives_by_pat[other_pat]
                if not predicates[pat](seq) and seq not in heldout_set_check
            )
        )
        rng_neg.shuffle(hard_candidates)
        h_hard = hard_candidates[: heldout_per_class // 2]
        heldout_set_check.update(h_hard)

        easy_candidates = [
            seq for seq in generic_negatives if seq not in heldout_set_check
        ]
        rng_neg.shuffle(easy_candidates)
        h_easy = easy_candidates[: heldout_per_class - len(h_hard)]
        heldout_set_check.update(h_easy)

        h_neg = h_hard + h_easy
        rng_neg.shuffle(h_neg)
        heldout[pat]["negative"] = [list(s) for s in h_neg]

    sealed_heldout = heldout_set_check

    # Step 2: Build support & subject-training pools strictly from Universe \ sealed_heldout
    support: Dict[str, Dict[str, List[List[int]]]] = {}
    subject_train: Dict[str, Dict[str, List[List[int]]]] = {}
    support_set: set[Tuple[int, ...]] = set()
    for pat in patterns:
        rng_s = random.Random(f"{seed}:support:{pat}")
        s_pos_pool = [seq for seq in positives_by_pat[pat] if seq not in sealed_heldout]
        rng_s.shuffle(s_pos_pool)
        if len(s_pos_pool) < support_per_class:
            raise ValueError(
                f"Insufficient non-heldout positives for {pat}: "
                f"{len(s_pos_pool)} < {support_per_class}"
            )
        s_pos = s_pos_pool[:support_per_class]
        subj_pos = s_pos_pool[: min(len(s_pos_pool), 400)]

        s_hard_pool = list(
            dict.fromkeys(
                seq
                for other_pat in patterns
                if other_pat != pat
                for seq in positives_by_pat[other_pat]
                if not predicates[pat](seq) and seq not in sealed_heldout
            )
        )
        rng_s.shuffle(s_hard_pool)
        s_hard = s_hard_pool[: support_per_class // 2]
        subj_hard = s_hard_pool[: len(subj_pos) // 2]

        s_easy_pool = [seq for seq in generic_negatives if seq not in sealed_heldout]
        rng_s.shuffle(s_easy_pool)
        s_easy = s_easy_pool[: support_per_class - len(s_hard)]
        subj_easy = s_easy_pool[: len(subj_pos) - len(subj_hard)]
        s_neg = s_hard + s_easy
        subj_neg = subj_hard + subj_easy
        rng_s.shuffle(s_neg)
        rng_s.shuffle(subj_neg)

        support[pat] = {
            "positive": [list(s) for s in s_pos],
            "negative": [list(s) for s in s_neg],
        }
        subject_train[pat] = {
            "positive": [list(s) for s in subj_pos],
            "negative": [list(s) for s in subj_neg],
        }
        support_set.update(s_pos)
        support_set.update(s_neg)
        support_set.update(subj_pos)
        support_set.update(subj_neg)

    # Step 3: Build fixed unlabeled probe bank strictly from Universe \ sealed_heldout
    rng_probe = random.Random(f"{seed}:unlabeled_probes")
    probe_list: List[Tuple[int, ...]] = []
    probe_seen: set[Tuple[int, ...]] = set()

    # Include unlabeled structural diversity probes from non-heldout domain + uniform probes
    per_pat_struct = max(1, (num_probes // 2) // len(patterns))
    for pat in patterns:
        for seq_l in support[pat]["positive"][:per_pat_struct]:
            tup = tuple(seq_l)
            if tup not in sealed_heldout and tup not in probe_seen:
                probe_list.append(tup)
                probe_seen.add(tup)

    non_heldout_universe = [seq for seq in universe if seq not in sealed_heldout]
    rng_probe.shuffle(non_heldout_universe)
    for tup in non_heldout_universe:
        if len(probe_list) >= num_probes:
            break
        if tup not in probe_seen:
            probe_list.append(tup)
            probe_seen.add(tup)

    overlap_support_heldout = len(support_set & sealed_heldout)
    overlap_probe_heldout = len(probe_seen & sealed_heldout)
    if overlap_support_heldout != 0 or overlap_probe_heldout != 0:
        raise AssertionError(
            f"Sequence leakage detected! support&heldout={overlap_support_heldout}, "
            f"probe&heldout={overlap_probe_heldout}"
        )

    return {
        "patterns": list(patterns),
        "predicates": predicates,
        "heldout": heldout,
        "support": support,
        "subject_train": subject_train,
        "probe_inputs": torch.tensor([list(s) for s in probe_list], dtype=torch.float32),
        "audit": {
            "seed": seed,
            "heldout_per_class": heldout_per_class,
            "support_per_class": support_per_class,
            "num_probes": len(probe_list),
            "support_heldout_overlap_count": overlap_support_heldout,
            "probe_heldout_overlap_count": overlap_probe_heldout,
            "heldout_sha256": _sha256_json(heldout),
            "support_sha256": _sha256_json(support),
            "probes_sha256": _sha256_json([list(s) for s in probe_list]),
        },
    }


def extract_legacy_first_order_signature(
    flat_weights: torch.Tensor,
    probe_inputs: torch.Tensor,
    arch: SubjectArchitectureSpec,
) -> torch.Tensor:
    """Extract pooled legacy 1st-order input-correlation signature (without output probes).

    Mirrors legacy MUAT neuron features: neuron mean, std, FFT magnitudes[:5], and
    first-order linear correlation corr(a_j, x_i) for i in 0..4, pooled per stage so
    cross-architecture dimensions align.
    """
    _, hidden_acts = arch.forward_batch(flat_weights, probe_inputs)
    x_centered = probe_inputs - probe_inputs.mean(dim=0, keepdim=True)
    x_std = probe_inputs.std(dim=0, unbiased=False, keepdim=True).clamp(min=1e-6)
    x_norm = x_centered / x_std  # [M, 5]

    stage_feats: List[torch.Tensor] = []
    for h in hidden_acts:
        # h: [B, M, H]
        h_mean = h.mean(dim=1)  # [B, H]
        h_std = h.std(dim=1, unbiased=False).clamp(min=1e-6)  # [B, H]
        h_norm = (h - h_mean.unsqueeze(1)) / h_std.unsqueeze(1)
        # First-order correlation with raw input digits: [B, H, 5]
        corr = torch.matmul(h_norm.transpose(1, 2), x_norm) / float(probe_inputs.shape[0])
        fft_mag = torch.fft.rfft(h, dim=1).abs()[:, :5, :].transpose(1, 2) / float(
            probe_inputs.shape[0]
        )
        desc = torch.cat(
            [h_mean.unsqueeze(-1), h_std.unsqueeze(-1), fft_mag, corr],
            dim=-1,
        )  # [B, H, 12]
        stage_feats.append(
            torch.cat([desc.mean(dim=1), desc.std(dim=1, unbiased=False)], dim=-1)
        )

    first_s = stage_feats[0]
    penult_s = stage_feats[-1]
    mid_s = (
        torch.stack(stage_feats[1:-1], dim=0).mean(dim=0)
        if len(stage_feats) > 2
        else 0.5 * (first_s + penult_s)
    )
    return torch.cat([first_s, mid_s, penult_s], dim=-1)


def evaluate_linear_and_knn(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> Dict[str, float]:
    """Fit standardized LogisticRegression and 5-NN on train and score on test."""
    scaler = StandardScaler()
    x_tr = scaler.fit_transform(x_train)
    x_te = scaler.transform(x_test)

    clf = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
    clf.fit(x_tr, y_train)
    lin_acc = float(clf.score(x_te, y_test))

    knn = KNeighborsClassifier(n_neighbors=5, metric="cosine")
    knn.fit(x_tr, y_train)
    knn_acc = float(knn.score(x_te, y_test))
    return {"linear_probe_accuracy": lin_acc, "knn_cosine_accuracy": knn_acc}


def evaluate_behavior_batch(
    flat_weights: torch.Tensor,
    arch: SubjectArchitectureSpec,
    pos_inputs: torch.Tensor,
    neg_inputs: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Return per-model accuracy [B], margin [B], and all_logits [B, 2*N] on heldout."""
    all_x = torch.cat([pos_inputs, neg_inputs], dim=0)
    y_true = torch.cat(
        [
            torch.ones(pos_inputs.shape[0], device=flat_weights.device),
            torch.zeros(neg_inputs.shape[0], device=flat_weights.device),
        ]
    )
    logits, _ = arch.forward_batch(flat_weights, all_x)
    probs = torch.sigmoid(logits)
    preds = (probs > 0.5).float()
    acc = (preds == y_true.unsqueeze(0)).float().mean(dim=1)
    n_pos = pos_inputs.shape[0]
    margin = probs[:, :n_pos].mean(dim=1) - probs[:, n_pos:].mean(dim=1)
    return {"accuracy": acc, "margin": margin, "logits": logits, "probs": probs}


def train_multi_arch_muat_hypernetwork(
    train_pools: Dict[str, Dict[str, torch.Tensor]],
    extractor: UniversalProbeSignatureExtractor,
    distill_inputs: torch.Tensor,
    num_behaviors: int,
    epochs: int = 210,
    latent_dim: int = 32,
    seed: int = 42,
) -> MultiArchMUATHypernetwork:
    """Train MultiArchMUATHypernetwork with label-free Probe-Medoid Re-Basin + distillation."""
    torch.manual_seed(seed)
    probe_inputs = extractor.probe_inputs

    canonical_weights: Dict[str, torch.Tensor] = {}
    weight_stats: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    raw_sigs_by_arch: Dict[str, torch.Tensor] = {}
    teacher_logits_by_arch: Dict[str, torch.Tensor] = {}
    teacher_probs_by_arch: Dict[str, torch.Tensor] = {}

    for arch_name, pool in train_pools.items():
        arch = HETEROGENEOUS_ARCHITECTURES[arch_name]
        w_raw = pool["weights"]
        w_aligned = ProbeActivationReBasin.canonicalize_pool_unsupervised(
            w_raw, probe_inputs, arch=arch, n_medoids=8
        )
        canonical_weights[arch_name] = w_aligned
        w_mean = w_aligned.mean(dim=0)
        w_std = w_aligned.std(dim=0, unbiased=False).clamp(min=1e-5)
        weight_stats[arch_name] = (w_mean, w_std)

        with torch.no_grad():
            raw_sigs_by_arch[arch_name] = extractor.extract(w_raw, arch=arch)
            t_logits, _ = arch.forward_batch(w_raw, distill_inputs)
            teacher_logits_by_arch[arch_name] = t_logits
            teacher_probs_by_arch[arch_name] = torch.sigmoid(t_logits)

    all_train_sigs = torch.cat(list(raw_sigs_by_arch.values()), dim=0)
    sig_mean = all_train_sigs.mean(dim=0)
    sig_std = all_train_sigs.std(dim=0, unbiased=False).clamp(min=1e-5)

    hypernet = MultiArchMUATHypernetwork(
        signature_dim=extractor.signature_dim,
        architectures=HETEROGENEOUS_ARCHITECTURES,
        latent_dim=latent_dim,
        encoder_hidden=256,
        decoder_hidden=512,
        num_behaviors=num_behaviors,
    )
    hypernet.set_normalization_stats(sig_mean, sig_std, weight_stats)

    opt = torch.optim.AdamW(hypernet.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    norm_weights_by_arch = {
        arch_name: (canonical_weights[arch_name] - weight_stats[arch_name][0])
        / weight_stats[arch_name][1]
        for arch_name in train_pools
    }
    norm_sigs_by_arch = {
        arch_name: hypernet.normalize_signature(raw_sigs_by_arch[arch_name])
        for arch_name in train_pools
    }

    arch_names = list(train_pools.keys())
    num_per_arch = train_pools[arch_names[0]]["weights"].shape[0]
    batch_size = 32

    for epoch in range(1, epochs + 1):
        hypernet.train()
        w_prior_coeff = max(0.04, 1.0 - epoch / 90.0)
        noise_std = max(0.005, 0.025 * (1.0 - epoch / float(epochs)))
        perms = {a: torch.randperm(num_per_arch) for a in arch_names}

        for start in range(0, num_per_arch, batch_size):
            opt.zero_grad()
            total_loss = torch.tensor(0.0)
            col_idx = torch.randperm(distill_inputs.shape[0])[:224]
            x_sub = distill_inputs[col_idx]

            cross_arch = arch_names[(epoch + start // batch_size) % len(arch_names)]
            cross_spec = HETEROGENEOUS_ARCHITECTURES[cross_arch]

            for arch_name in arch_names:
                arch = HETEROGENEOUS_ARCHITECTURES[arch_name]
                idx = perms[arch_name][start : start + batch_size]
                sig_b = norm_sigs_by_arch[arch_name][idx]
                y_b = train_pools[arch_name]["labels"][idx]

                z = hypernet.encode(sig_b, normalized=True)
                z_noisy = hypernet.project_latent(z + noise_std * torch.randn_like(z))

                pred_w_n = hypernet.decode_normalized(z_noisy, arch_name=arch_name)
                w_mean, w_std = weight_stats[arch_name]
                pred_w = pred_w_n * w_std + w_mean

                loss_w = F.mse_loss(pred_w_n, norm_weights_by_arch[arch_name][idx])
                pred_l, _ = arch.forward_batch(pred_w, x_sub)
                t_l = teacher_logits_by_arch[arch_name][idx][:, col_idx]
                t_p = teacher_probs_by_arch[arch_name][idx][:, col_idx]

                loss_logit = F.smooth_l1_loss(pred_l, t_l, beta=0.5)
                loss_prob = F.mse_loss(torch.sigmoid(pred_l), t_p)
                loss_bce = F.binary_cross_entropy_with_logits(pred_l, t_p)
                loss_cls = (
                    F.cross_entropy(hypernet.cls_head(z), y_b)
                    if hypernet.cls_head is not None
                    else torch.tensor(0.0)
                )

                if cross_arch != arch_name:
                    w_cross = hypernet.decode(z_noisy, arch_name=cross_arch)
                    cross_l, _ = cross_spec.forward_batch(w_cross, x_sub)
                    loss_cross = F.binary_cross_entropy_with_logits(cross_l, t_p)
                else:
                    loss_cross = torch.tensor(0.0)

                arch_loss = (
                    w_prior_coeff * loss_w
                    + 0.8 * loss_logit
                    + 2.0 * loss_prob
                    + 2.0 * loss_bce
                    + 0.6 * loss_cross
                    + 0.1 * loss_cls
                )
                total_loss = total_loss + arch_loss / float(len(arch_names))

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(hypernet.parameters(), 2.0)
            opt.step()
        sched.step()

    hypernet.eval()
    return hypernet


def run_historical_v2_benchmark() -> Dict[str, Any]:
    """Apples-to-apples evaluation on four_behavior_decoder_source_pools_v2 (train -> dev).

    Strictly reads ONLY train_subjects.json and development_subjects.json (never touches
    any sealed final_subjects.json).
    """
    pool_dir = REPO_ROOT / "runs" / "four_behavior_decoder_source_pools_v2"
    train_path = pool_dir / "train_subjects.json"
    dev_path = pool_dir / "development_subjects.json"
    if not train_path.exists() or not dev_path.exists():
        return {"available": False}

    # Explicit safety assertion: never reference final_subjects.json
    assert train_path.name != "final_subjects.json"
    assert dev_path.name != "final_subjects.json"

    train_data = json.loads(train_path.read_text())
    dev_data = json.loads(dev_path.read_text())
    train_recs = [r for r in train_data["records"] if r["accepted"]]
    dev_recs = [r for r in dev_data["records"] if r["accepted"]]

    patterns = list(CLEAN_PROOF_PATTERNS)
    train_w = torch.tensor([r["weights"] for r in train_recs], dtype=torch.float32)
    dev_w = torch.tensor([r["weights"] for r in dev_recs], dtype=torch.float32)
    train_y = torch.tensor([patterns.index(r["pattern"]) for r in train_recs], dtype=torch.long)
    dev_y = torch.tensor([patterns.index(r["pattern"]) for r in dev_recs], dtype=torch.long)

    suite = build_clean_behavior_suite(
        patterns=patterns,
        support_per_class=160,
        heldout_per_class=64,
        seed=20260609,
    )
    probes_digit = [
        p["sequence"]
        for p in build_digit_probe_examples(n_examples=128, seed=20260610, seq_len=5, base=10)
    ]
    probes_struct: List[List[int]] = []
    for pat in patterns:
        probes_struct.extend(suite["support"][pat]["positive"][:24])
        probes_struct.extend(suite["support"][pat]["negative"][:8])
    probe_inputs = torch.tensor(probes_digit + probes_struct, dtype=torch.float32)

    heldout_set = {
        tuple(s)
        for pat in patterns
        for s in suite["heldout"][pat]["positive"] + suite["heldout"][pat]["negative"]
    }
    assert len({tuple(s.tolist()) for s in probe_inputs.long()} & heldout_set) == 0

    extractor = UniversalProbeSignatureExtractor(probe_inputs=probe_inputs, basis_rank=16)
    w_aligned = ProbeActivationReBasin.canonicalize_pool_unsupervised(
        train_w, probe_inputs, arch=CANONICAL_5X8_GELU, n_medoids=8
    )
    with torch.no_grad():
        train_sig = extractor.extract(train_w, arch=CANONICAL_5X8_GELU)
        dev_sig = extractor.extract(dev_w, arch=CANONICAL_5X8_GELU)

    sig_mean = train_sig.mean(dim=0)
    sig_std = train_sig.std(dim=0, unbiased=False).clamp(min=1e-5)
    w_mean = w_aligned.mean(dim=0)
    w_std = w_aligned.std(dim=0, unbiased=False).clamp(min=1e-5)

    hypernet = MultiArchMUATHypernetwork(
        signature_dim=extractor.signature_dim,
        architectures={"5x8_gelu": CANONICAL_5X8_GELU},
        latent_dim=32,
        num_behaviors=len(patterns),
    )
    hypernet.set_normalization_stats(sig_mean, sig_std, {"5x8_gelu": (w_mean, w_std)})

    support_parts = [probe_inputs]
    for pat in patterns:
        support_parts.append(torch.tensor(suite["support"][pat]["positive"][:80], dtype=torch.float32))
        support_parts.append(torch.tensor(suite["support"][pat]["negative"][:80], dtype=torch.float32))
    all_sup_x = torch.cat(support_parts, dim=0)

    with torch.no_grad():
        t_logits, _ = CANONICAL_5X8_GELU.forward_batch(train_w, all_sup_x)
        t_probs = torch.sigmoid(t_logits)

    train_sig_n = hypernet.normalize_signature(train_sig)
    train_w_n = (w_aligned - w_mean) / w_std

    torch.manual_seed(42)
    opt = torch.optim.AdamW(hypernet.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=200)
    for epoch in range(1, 201):
        hypernet.train()
        perm = torch.randperm(train_w.shape[0])
        w_coeff = max(0.04, 1.0 - epoch / 90.0)
        for start in range(0, train_w.shape[0], 32):
            idx = perm[start : start + 32]
            z = hypernet.encode(train_sig_n[idx], normalized=True)
            z_noisy = hypernet.project_latent(z + 0.04 * torch.randn_like(z))
            pred_w_n = hypernet.decode_normalized(z_noisy, arch_name="5x8_gelu")
            pred_w = pred_w_n * w_std + w_mean
            col_idx = torch.randperm(all_sup_x.shape[0])[:224]
            pred_l, _ = CANONICAL_5X8_GELU.forward_batch(pred_w, all_sup_x[col_idx])
            loss = (
                w_coeff * F.mse_loss(pred_w_n, train_w_n[idx])
                + 0.5 * F.smooth_l1_loss(pred_l, t_logits[idx][:, col_idx], beta=1.0)
                + 2.4 * F.binary_cross_entropy_with_logits(pred_l, t_probs[idx][:, col_idx])
                + 0.2 * F.cross_entropy(hypernet.cls_head(z), train_y[idx])
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(hypernet.parameters(), 2.0)
            opt.step()
        sched.step()

    hypernet.eval()
    # Load historical V2 dev summary for direct numerical comparison
    v2_hist_path = REPO_ROOT / "runs" / "four_behavior_decoder_development_v2" / "results.json"
    v2_hist = json.loads(v2_hist_path.read_text())["by_behavior"] if v2_hist_path.exists() else {}

    per_behavior: Dict[str, Any] = {}
    with torch.no_grad():
        dev_z = hypernet.encode(dev_sig)
        dev_pred_w = hypernet.decode(dev_z, arch_name="5x8_gelu")
        train_z = hypernet.encode(train_sig)
        lin_probe_acc = float(
            (hypernet.cls_head(dev_z).argmax(dim=-1) == dev_y).float().mean().item()
        )

        for p_idx, pat in enumerate(patterns):
            mask = dev_y == p_idx
            pos_x = torch.tensor(suite["heldout"][pat]["positive"], dtype=torch.float32)
            neg_x = torch.tensor(suite["heldout"][pat]["negative"], dtype=torch.float32)
            orig_eval = evaluate_behavior_batch(dev_w[mask], CANONICAL_5X8_GELU, pos_x, neg_x)
            dec_eval = evaluate_behavior_batch(dev_pred_w[mask], CANONICAL_5X8_GELU, pos_x, neg_x)

            # Same-label other-subject control & wrong-label control
            same_ctrl_z = train_z[train_y == p_idx][: int(mask.sum().item())]
            same_ctrl_w = hypernet.decode(same_ctrl_z, arch_name="5x8_gelu")
            same_eval = evaluate_behavior_batch(same_ctrl_w, CANONICAL_5X8_GELU, pos_x, neg_x)

            wrong_idx = (p_idx + 1) % len(patterns)
            wrong_ctrl_z = train_z[train_y == wrong_idx][: int(mask.sum().item())]
            wrong_ctrl_w = hypernet.decode(wrong_ctrl_z, arch_name="5x8_gelu")
            wrong_eval = evaluate_behavior_batch(wrong_ctrl_w, CANONICAL_5X8_GELU, pos_x, neg_x)

            matched_logit_mse = float(
                ((dec_eval["logits"] - orig_eval["logits"]) ** 2).mean().item()
            )
            same_ctrl_logit_mse = float(
                ((same_eval["logits"] - orig_eval["logits"]) ** 2).mean().item()
            )
            matched_prob_mse = float(
                ((dec_eval["probs"] - orig_eval["probs"]) ** 2).mean().item()
            )
            same_ctrl_prob_mse = float(
                ((same_eval["probs"] - orig_eval["probs"]) ** 2).mean().item()
            )

            per_behavior[pat] = {
                "original_subject_accuracy": float(orig_eval["accuracy"].mean().item()),
                "original_subject_margin": float(orig_eval["margin"].mean().item()),
                "muat_decoded_accuracy": float(dec_eval["accuracy"].mean().item()),
                "muat_decoded_margin": float(dec_eval["margin"].mean().item()),
                "margin_delta_vs_wrong_behavior": float(
                    (dec_eval["margin"] - wrong_eval["margin"]).mean().item()
                ),
                "matched_subject_logit_mse": matched_logit_mse,
                "same_label_other_subject_logit_mse": same_ctrl_logit_mse,
                "matched_subject_prob_mse": matched_prob_mse,
                "same_label_other_subject_prob_mse": same_ctrl_prob_mse,
                "historical_v2_margin": float(
                    v2_hist.get(pat, {}).get("mean_matched_target_margin", 0.0)
                ),
                "historical_v2_subject_logit_mse": float(
                    v2_hist.get(pat, {}).get("mean_matched_subject_output_mse", 0.0)
                ),
            }

    return {
        "available": True,
        "heldout_dev_latent_linear_probe_accuracy": lin_probe_acc,
        "by_behavior": per_behavior,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run leak-free 5-pillar MUAT Theorem Proof.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="runs/muat_theorem_proof",
        help="Directory to write proof_results.json, proof_report.md, and checkpoint.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    t_start = time.time()
    out_dir = REPO_ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Building zero-overlap 6-behavior benchmark suite...")
    suite = build_disjoint_six_behavior_suite(
        patterns=EXTENDED_PROOF_PATTERNS,
        heldout_per_class=72,
        support_per_class=160,
        num_probes=256,
        seed=20260715,
    )
    patterns = suite["patterns"]
    predicates = suite["predicates"]
    probe_inputs = suite["probe_inputs"]

    # Build subject-training and distillation tensors per behavior (zero heldout overlap)
    train_seq_by_pat: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    distill_parts = [probe_inputs]
    for pat in patterns:
        s_px = torch.tensor(suite["subject_train"][pat]["positive"], dtype=torch.float32)
        s_nx = torch.tensor(suite["subject_train"][pat]["negative"], dtype=torch.float32)
        x_pat = torch.cat([s_px, s_nx], dim=0)
        y_pat = torch.cat([torch.ones(s_px.shape[0]), torch.zeros(s_nx.shape[0])], dim=0)
        train_seq_by_pat[pat] = (x_pat, y_pat)

        px = torch.tensor(suite["support"][pat]["positive"], dtype=torch.float32)
        nx = torch.tensor(suite["support"][pat]["negative"], dtype=torch.float32)
        distill_parts.append(px[:64])
        distill_parts.append(nx[:64])
    distill_inputs = torch.cat(distill_parts, dim=0)

    # Train seed-isolated Train (32/pat/arch = 576) and Final Holdout (16/pat/arch = 288) pools
    train_pools: Dict[str, Dict[str, torch.Tensor]] = {}
    holdout_pools: Dict[str, Dict[str, torch.Tensor]] = {}

    for arch_idx, (arch_name, arch_spec) in enumerate(HETEROGENEOUS_ARCHITECTURES.items()):
        logger.info(f"Training subject model pools for architecture: {arch_name}...")
        tr_recs = train_subject_model_pool(
            arch=arch_spec,
            patterns=patterns,
            train_sequences_by_pattern=train_seq_by_pat,
            models_per_pattern=32,
            steps=320,
            lr=0.008,
            logit_l2_reg=1e-3,
            seed=20260800 + 10000 * arch_idx,
        )
        ho_recs = train_subject_model_pool(
            arch=arch_spec,
            patterns=patterns,
            train_sequences_by_pattern=train_seq_by_pat,
            models_per_pattern=16,
            steps=320,
            lr=0.008,
            logit_l2_reg=1e-3,
            seed=20269800 + 10000 * arch_idx,
        )
        train_pools[arch_name] = {
            "weights": torch.stack([r["weights"] for r in tr_recs], dim=0),
            "labels": torch.tensor([r["label"] for r in tr_recs], dtype=torch.long),
        }
        holdout_pools[arch_name] = {
            "weights": torch.stack([r["weights"] for r in ho_recs], dim=0),
            "labels": torch.tensor([r["label"] for r in ho_recs], dtype=torch.long),
        }

    extractor = UniversalProbeSignatureExtractor(
        probe_inputs=probe_inputs,
        basis_rank=16,
        seed=20260715,
    )

    logger.info("Training unified MultiArchMUATHypernetwork (3 architectures x 6 behaviors)...")
    hypernet = train_multi_arch_muat_hypernetwork(
        train_pools=train_pools,
        extractor=extractor,
        distill_inputs=distill_inputs,
        num_behaviors=len(patterns),
        epochs=210,
        latent_dim=32,
        seed=42,
    )

    # Save checkpoint
    torch.save(
        {
            "hypernet_state_dict": hypernet.state_dict(),
            "extractor_state_dict": extractor.state_dict(),
            "patterns": patterns,
            "architectures": {k: v.__dict__ for k, v in HETEROGENEOUS_ARCHITECTURES.items()},
            "suite_audit": suite["audit"],
        },
        out_dir / "muat_hypernet_checkpoint.pt",
    )

    # =========================================================================
    # PILLAR 1: Universal Behavioral Organization Across Heterogeneous Archs
    # =========================================================================
    logger.info("Evaluating Pillar 1: Universal Behavioral Organization & LOAO Transfer...")
    max_raw_dim = max(spec.total_params for spec in HETEROGENEOUS_ARCHITECTURES.values())
    tr_raw_list, ho_raw_list = [], []
    tr_leg_list, ho_leg_list = [], []
    tr_sig_list, ho_sig_list = [], []
    tr_lat_list, ho_lat_list = [], []
    tr_y_list, ho_y_list = [], []
    tr_arch_list, ho_arch_list = [], []
    gauge_max_diffs: Dict[str, float] = {}

    with torch.no_grad():
        for arch_name, arch_spec in HETEROGENEOUS_ARCHITECTURES.items():
            tr_w = train_pools[arch_name]["weights"]
            ho_w = holdout_pools[arch_name]["weights"]

            tr_pad = F.pad(tr_w, (0, max_raw_dim - tr_w.shape[1]))
            ho_pad = F.pad(ho_w, (0, max_raw_dim - ho_w.shape[1]))

            tr_leg = extract_legacy_first_order_signature(tr_w, probe_inputs, arch_spec)
            ho_leg = extract_legacy_first_order_signature(ho_w, probe_inputs, arch_spec)

            tr_sig = extractor.extract(tr_w, arch=arch_spec)
            ho_sig = extractor.extract(ho_w, arch=arch_spec)

            tr_lat = hypernet.encode(tr_sig)
            ho_lat = hypernet.encode(ho_sig)

            # Gauge invariance check on holdout subject 0 under random hidden neuron permutation
            layers = arch_spec.unpack_weights(ho_w[0])
            for l_idx in range(len(arch_spec.layer_shapes) - 1):
                perm = torch.randperm(layers[l_idx][0].shape[0])
                layers[l_idx][0] = layers[l_idx][0][perm, :]
                layers[l_idx][1] = layers[l_idx][1][perm]
                layers[l_idx + 1][0] = layers[l_idx + 1][0][:, perm]
            w_perm = arch_spec.pack_weights(layers)
            z_perm = hypernet.encode(extractor.extract(w_perm, arch=arch_spec))
            gauge_max_diffs[arch_name] = float((ho_lat[0] - z_perm).abs().max().item())

            tr_raw_list.append(tr_pad.numpy())
            ho_raw_list.append(ho_pad.numpy())
            tr_leg_list.append(tr_leg.numpy())
            ho_leg_list.append(ho_leg.numpy())
            tr_sig_list.append(tr_sig.numpy())
            ho_sig_list.append(ho_sig.numpy())
            tr_lat_list.append(tr_lat.numpy())
            ho_lat_list.append(ho_lat.numpy())
            tr_y_list.append(train_pools[arch_name]["labels"].numpy())
            ho_y_list.append(holdout_pools[arch_name]["labels"].numpy())
            tr_arch_list.extend([arch_name] * tr_w.shape[0])
            ho_arch_list.extend([arch_name] * ho_w.shape[0])

    x_tr_raw, x_ho_raw = np.concatenate(tr_raw_list), np.concatenate(ho_raw_list)
    x_tr_leg, x_ho_leg = np.concatenate(tr_leg_list), np.concatenate(ho_leg_list)
    x_tr_sig, x_ho_sig = np.concatenate(tr_sig_list), np.concatenate(ho_sig_list)
    x_tr_lat, x_ho_lat = np.concatenate(tr_lat_list), np.concatenate(ho_lat_list)
    y_tr_all, y_ho_all = np.concatenate(tr_y_list), np.concatenate(ho_y_list)

    rng_shuf = np.random.default_rng(20260715)
    y_tr_shuffled = rng_shuf.permutation(y_tr_all)

    multi_arch_org = {
        "raw_weights_padded": evaluate_linear_and_knn(x_tr_raw, y_tr_all, x_ho_raw, y_ho_all),
        "legacy_first_order_input_corr": evaluate_linear_and_knn(
            x_tr_leg, y_tr_all, x_ho_leg, y_ho_all
        ),
        "muat_universal_probe_signature": evaluate_linear_and_knn(
            x_tr_sig, y_tr_all, x_ho_sig, y_ho_all
        ),
        "muat_latent_z": evaluate_linear_and_knn(x_tr_lat, y_tr_all, x_ho_lat, y_ho_all),
        "shuffled_label_control": evaluate_linear_and_knn(
            x_tr_sig, y_tr_shuffled, x_ho_sig, y_ho_all
        ),
    }

    # Leave-One-Architecture-Out (LOAO) zero-shot behavioral transfer!
    # Fit a fresh probes-only representation probe on 2 architectures (using universal
    # probe signatures, which have zero architecture parameters!) and also evaluate latent z!
    loao_results: Dict[str, Any] = {}
    tr_arch_arr = np.array(tr_arch_list)
    ho_arch_arr = np.array(ho_arch_list)
    for heldout_arch in HETEROGENEOUS_ARCHITECTURES:
        tr_mask = tr_arch_arr != heldout_arch
        ho_mask = ho_arch_arr == heldout_arch
        loao_results[heldout_arch] = {
            "raw_weights_padded": evaluate_linear_and_knn(
                x_tr_raw[tr_mask], y_tr_all[tr_mask], x_ho_raw[ho_mask], y_ho_all[ho_mask]
            ),
            "legacy_first_order_input_corr": evaluate_linear_and_knn(
                x_tr_leg[tr_mask], y_tr_all[tr_mask], x_ho_leg[ho_mask], y_ho_all[ho_mask]
            ),
            "muat_universal_probe_signature": evaluate_linear_and_knn(
                x_tr_sig[tr_mask], y_tr_all[tr_mask], x_ho_sig[ho_mask], y_ho_all[ho_mask]
            ),
            "muat_latent_z": evaluate_linear_and_knn(
                x_tr_lat[tr_mask], y_tr_all[tr_mask], x_ho_lat[ho_mask], y_ho_all[ho_mask]
            ),
        }

    loao_mean_sig_acc = float(
        np.mean(
            [
                v["muat_universal_probe_signature"]["linear_probe_accuracy"]
                for v in loao_results.values()
            ]
        )
    )
    loao_mean_raw_acc = float(
        np.mean(
            [
                v["raw_weights_padded"]["linear_probe_accuracy"]
                for v in loao_results.values()
            ]
        )
    )

    pillar1 = {
        "multi_architecture_holdout": multi_arch_org,
        "leave_one_architecture_out_transfer": loao_results,
        "mean_loao_universal_probe_accuracy": loao_mean_sig_acc,
        "mean_loao_raw_weight_accuracy": loao_mean_raw_acc,
        "permutation_gauge_invariance_max_latent_diff": gauge_max_diffs,
    }

    # =========================================================================
    # PILLAR 2: Zero-Shot Multi-Behavior Functional Decoding (6 Behaviors x 3 Archs)
    # =========================================================================
    logger.info("Evaluating Pillar 2: 6-Behavior x 3-Arch Zero-Shot Functional Decoding...")
    decode_by_arch: Dict[str, Any] = {}
    all_dec_accs: List[float] = []
    all_dec_margins: List[float] = []
    all_vs_wrong: List[float] = []
    all_vs_noise: List[float] = []
    subject_spec_prob_wins = 0
    subject_spec_logit_wins = 0
    subject_spec_total = 0

    torch.manual_seed(20260715)
    with torch.no_grad():
        for arch_name, arch_spec in HETEROGENEOUS_ARCHITECTURES.items():
            tr_w = train_pools[arch_name]["weights"]
            tr_y = train_pools[arch_name]["labels"]
            ho_w = holdout_pools[arch_name]["weights"]
            ho_y = holdout_pools[arch_name]["labels"]

            tr_sig = extractor.extract(tr_w, arch=arch_spec)
            ho_sig = extractor.extract(ho_w, arch=arch_spec)
            tr_z = hypernet.encode(tr_sig)
            ho_z = hypernet.encode(ho_sig)
            ho_pred_w = hypernet.decode(ho_z, arch_name=arch_name)

            per_pat_metrics: Dict[str, Any] = {}
            for p_idx, pat in enumerate(patterns):
                mask = ho_y == p_idx
                n_sub = int(mask.sum().item())
                pos_x = torch.tensor(suite["heldout"][pat]["positive"], dtype=torch.float32)
                neg_x = torch.tensor(suite["heldout"][pat]["negative"], dtype=torch.float32)

                orig_ev = evaluate_behavior_batch(ho_w[mask], arch_spec, pos_x, neg_x)
                dec_ev = evaluate_behavior_batch(ho_pred_w[mask], arch_spec, pos_x, neg_x)

                # Controls: wrong behavior, Gaussian noise signature, null zero signature,
                # shuffled signature, and same-label other-subject control
                wrong_idx = (p_idx + 1) % len(patterns)
                w_wrong = hypernet.decode(
                    tr_z[tr_y == wrong_idx][:n_sub], arch_name=arch_name
                )
                wrong_ev = evaluate_behavior_batch(w_wrong, arch_spec, pos_x, neg_x)

                z_noise = hypernet.encode(torch.randn_like(ho_sig[mask]), normalized=True)
                w_noise = hypernet.decode(z_noise, arch_name=arch_name)
                noise_ev = evaluate_behavior_batch(w_noise, arch_spec, pos_x, neg_x)

                z_null = hypernet.encode(torch.zeros_like(ho_sig[mask]), normalized=True)
                w_null = hypernet.decode(z_null, arch_name=arch_name)
                null_ev = evaluate_behavior_batch(w_null, arch_spec, pos_x, neg_x)

                perm_feat = torch.randperm(ho_sig.shape[1])
                z_shuf = hypernet.encode(
                    hypernet.normalize_signature(ho_sig[mask])[:, perm_feat],
                    normalized=True,
                )
                w_shuf = hypernet.decode(z_shuf, arch_name=arch_name)
                shuf_ev = evaluate_behavior_batch(w_shuf, arch_spec, pos_x, neg_x)

                w_same_other = hypernet.decode(
                    tr_z[tr_y == p_idx][:n_sub], arch_name=arch_name
                )
                same_ev = evaluate_behavior_batch(w_same_other, arch_spec, pos_x, neg_x)

                matched_prob_mse = (dec_ev["probs"] - orig_ev["probs"]).pow(2).mean(dim=1)
                same_prob_mse = (same_ev["probs"] - orig_ev["probs"]).pow(2).mean(dim=1)
                matched_logit_mse = (dec_ev["logits"] - orig_ev["logits"]).pow(2).mean(dim=1)
                same_logit_mse = (same_ev["logits"] - orig_ev["logits"]).pow(2).mean(dim=1)

                wins = int((matched_prob_mse <= same_prob_mse).sum().item())
                logit_wins = int((matched_logit_mse <= same_logit_mse).sum().item())
                subject_spec_prob_wins += wins
                subject_spec_logit_wins += logit_wins
                subject_spec_total += n_sub

                acc_val = float(dec_ev["accuracy"].mean().item())
                mar_val = float(dec_ev["margin"].mean().item())
                vs_w = float((dec_ev["margin"] - wrong_ev["margin"]).mean().item())
                vs_n = float((dec_ev["margin"] - noise_ev["margin"]).mean().item())
                all_dec_accs.append(acc_val)
                all_dec_margins.append(mar_val)
                all_vs_wrong.append(vs_w)
                all_vs_noise.append(vs_n)

                per_pat_metrics[pat] = {
                    "original_subject_accuracy": float(orig_ev["accuracy"].mean().item()),
                    "decoded_accuracy": acc_val,
                    "decoded_margin": mar_val,
                    "margin_delta_vs_wrong_behavior": vs_w,
                    "margin_delta_vs_noise": vs_n,
                    "margin_delta_vs_null": float(
                        (dec_ev["margin"] - null_ev["margin"]).mean().item()
                    ),
                    "margin_delta_vs_shuffled_probes": float(
                        (dec_ev["margin"] - shuf_ev["margin"]).mean().item()
                    ),
                    "matched_prob_mse": float(matched_prob_mse.mean().item()),
                    "same_behavior_other_subject_prob_mse": float(
                        same_prob_mse.mean().item()
                    ),
                    "matched_logit_mse": float(matched_logit_mse.mean().item()),
                    "same_behavior_other_subject_logit_mse": float(
                        same_logit_mse.mean().item()
                    ),
                }
            decode_by_arch[arch_name] = per_pat_metrics

    logger.info("Running historical V2 dev apples-to-apples comparison...")
    historical_v2_comparison = run_historical_v2_benchmark()

    pillar2 = {
        "mean_decoded_accuracy": float(np.mean(all_dec_accs)),
        "mean_decoded_margin": float(np.mean(all_dec_margins)),
        "mean_margin_delta_vs_wrong_behavior": float(np.mean(all_vs_wrong)),
        "mean_margin_delta_vs_noise": float(np.mean(all_vs_noise)),
        "subject_specificity_prob_mse_win_rate": float(
            subject_spec_prob_wins / max(1, subject_spec_total)
        ),
        "subject_specificity_logit_mse_win_rate": float(
            subject_spec_logit_wins / max(1, subject_spec_total)
        ),
        "by_architecture": decode_by_arch,
        "historical_four_behavior_v2_dev_comparison": historical_v2_comparison,
    }

    # =========================================================================
    # PILLAR 3: Zero-Shot Cross-Architecture Functional Translation
    # =========================================================================
    logger.info("Evaluating Pillar 3: Zero-Shot Cross-Architecture Translation...")
    cross_arch_pairs: Dict[str, Any] = {}
    cross_accs: List[float] = []
    cross_margins: List[float] = []

    with torch.no_grad():
        for src_arch_name, src_spec in HETEROGENEOUS_ARCHITECTURES.items():
            ho_w = holdout_pools[src_arch_name]["weights"]
            ho_y = holdout_pools[src_arch_name]["labels"]
            src_z = hypernet.encode(extractor.extract(ho_w, arch=src_spec))

            for tgt_arch_name, tgt_spec in HETEROGENEOUS_ARCHITECTURES.items():
                if src_arch_name == tgt_arch_name:
                    continue
                pair_key = f"{src_arch_name}_to_{tgt_arch_name}"
                w_trans = hypernet.decode(src_z, arch_name=tgt_arch_name)
                by_pat: Dict[str, Any] = {}
                pair_acc_list, pair_mar_list = [], []
                for p_idx, pat in enumerate(patterns):
                    mask = ho_y == p_idx
                    pos_x = torch.tensor(suite["heldout"][pat]["positive"], dtype=torch.float32)
                    neg_x = torch.tensor(suite["heldout"][pat]["negative"], dtype=torch.float32)
                    ev = evaluate_behavior_batch(w_trans[mask], tgt_spec, pos_x, neg_x)
                    a_val = float(ev["accuracy"].mean().item())
                    m_val = float(ev["margin"].mean().item())
                    by_pat[pat] = {"accuracy": a_val, "margin": m_val}
                    pair_acc_list.append(a_val)
                    pair_mar_list.append(m_val)
                    cross_accs.append(a_val)
                    cross_margins.append(m_val)
                cross_arch_pairs[pair_key] = {
                    "mean_accuracy": float(np.mean(pair_acc_list)),
                    "mean_margin": float(np.mean(pair_mar_list)),
                    "by_behavior": by_pat,
                }

    pillar3 = {
        "mean_cross_architecture_accuracy": float(np.mean(cross_accs)),
        "mean_cross_architecture_margin": float(np.mean(cross_margins)),
        "by_pair": cross_arch_pairs,
    }

    # =========================================================================
    # PILLAR 4: Theta-Inspired Latent-Space Adam vs. Raw Weight-Space Adam
    # =========================================================================
    logger.info("Evaluating Pillar 4: Latent-Space Adam vs. Raw Weight-Space Adam...")
    arch_5x8 = CANONICAL_5X8_GELU
    with torch.no_grad():
        tr_z_all = torch.cat(
            [
                hypernet.encode(
                    extractor.extract(train_pools[a]["weights"], arch=HETEROGENEOUS_ARCHITECTURES[a])
                )
                for a in HETEROGENEOUS_ARCHITECTURES
            ],
            dim=0,
        )
        tr_y_cat = torch.cat(
            [train_pools[a]["labels"] for a in HETEROGENEOUS_ARCHITECTURES],
            dim=0,
        )
        ho_5x8_w = holdout_pools["5x8_gelu"]["weights"]
        ho_5x8_y = holdout_pools["5x8_gelu"]["labels"]
        ho_5x8_z = hypernet.encode(extractor.extract(ho_5x8_w, arch=arch_5x8))

    steerer = CausalLatentSteerer(tr_z_all, tr_y_cat, shrinkage=0.65)
    latent_adam = LatentSpaceAdamOptimizer(hypernet=hypernet, extractor=extractor)

    # 4A: All 30 directed behavior pairs (6 x 5): Zero-Shot Steering & 15-Step Latent Adam
    unedited_accs, centroid_accs, whitened_accs, latent_adam_15_accs, raw_adam_15_accs = (
        [],
        [],
        [],
        [],
        [],
    )
    whitened_margins, latent_adam_15_margins = [], []
    zero_data_sig_adam_accs: List[float] = []

    for s_idx, _s_pat in enumerate(patterns):
        src_indices = (ho_5x8_y == s_idx).nonzero(as_tuple=True)[0][:3]
        w_src = ho_5x8_w[src_indices]
        z_src = ho_5x8_z[src_indices]

        for t_idx, t_pat in enumerate(patterns):
            if s_idx == t_idx:
                continue
            pos_hx = torch.tensor(suite["heldout"][t_pat]["positive"], dtype=torch.float32)
            neg_hx = torch.tensor(suite["heldout"][t_pat]["negative"], dtype=torch.float32)

            # Few-shot 32 examples (16 pos + 16 neg from support, zero overlap with heldout)
            sup_px = torch.tensor(suite["support"][t_pat]["positive"][:16], dtype=torch.float32)
            sup_nx = torch.tensor(suite["support"][t_pat]["negative"][:16], dtype=torch.float32)
            sup_x = torch.cat([sup_px, sup_nx], dim=0)
            sup_y = torch.cat([torch.ones(16), torch.zeros(16)], dim=0)

            with torch.no_grad():
                ev_no = evaluate_behavior_batch(w_src, arch_5x8, pos_hx, neg_hx)
                unedited_accs.append(float(ev_no["accuracy"].mean().item()))

                z_cent = steerer.steer(z_src, s_idx, t_idx, mode="centroid")
                ev_cent = evaluate_behavior_batch(
                    hypernet.decode(z_cent, "5x8_gelu"), arch_5x8, pos_hx, neg_hx
                )
                centroid_accs.append(float(ev_cent["accuracy"].mean().item()))

                z_whit = steerer.steer(z_src, s_idx, t_idx, mode="whitened")
                ev_whit = evaluate_behavior_batch(
                    hypernet.decode(z_whit, "5x8_gelu"), arch_5x8, pos_hx, neg_hx
                )
                whitened_accs.append(float(ev_whit["accuracy"].mean().item()))
                whitened_margins.append(float(ev_whit["margin"].mean().item()))

            # 15-step Latent-Space Adam refinement from whitened steered latent
            _, w_lat_15, _ = latent_adam.optimize_functional(
                z_whit, sup_x, sup_y, arch_name="5x8_gelu", steps=15, lr=0.05
            )
            with torch.no_grad():
                ev_lat15 = evaluate_behavior_batch(w_lat_15, arch_5x8, pos_hx, neg_hx)
                latent_adam_15_accs.append(float(ev_lat15["accuracy"].mean().item()))
                latent_adam_15_margins.append(float(ev_lat15["margin"].mean().item()))

            # 15-step Raw Weight-Space Adam from w_src on the exact same 32 support examples
            w_raw_p = nn.Parameter(w_src.clone())
            opt_rw = torch.optim.Adam([w_raw_p], lr=0.015)
            sup_y_mat = sup_y.unsqueeze(0).expand(w_src.shape[0], -1)
            for _ in range(15):
                rw_l, _ = arch_5x8.forward_batch(w_raw_p, sup_x)
                loss_rw = F.binary_cross_entropy_with_logits(rw_l, sup_y_mat)
                opt_rw.zero_grad()
                loss_rw.backward()
                opt_rw.step()
            with torch.no_grad():
                ev_rw15 = evaluate_behavior_batch(w_raw_p, arch_5x8, pos_hx, neg_hx)
                raw_adam_15_accs.append(float(ev_rw15["accuracy"].mean().item()))

            # Zero-task-data Signature-Target Latent-Space Adam (only unlabeled probes!)
            if s_idx == (t_idx + 1) % len(patterns):
                with torch.no_grad():
                    ref_tr_w = train_pools["5x8_gelu"]["weights"][
                        train_pools["5x8_gelu"]["labels"] == t_idx
                    ][:4]
                    target_sig_proto = extractor.extract(ref_tr_w, arch=arch_5x8).mean(dim=0)
                _, w_sig_opt, _ = latent_adam.optimize_to_target_signature(
                    torch.zeros_like(z_src),
                    target_sig_proto,
                    arch_name="5x8_gelu",
                    steps=40,
                    lr=0.08,
                )
                with torch.no_grad():
                    ev_sig = evaluate_behavior_batch(w_sig_opt, arch_5x8, pos_hx, neg_hx)
                    zero_data_sig_adam_accs.append(float(ev_sig["accuracy"].mean().item()))

    # 4B: From-scratch 32-shot step-efficiency convergence curve (Neutral z=0 vs Kaiming w0)
    step_grid = [0, 3, 5, 10, 15, 25, 50]
    latent_curve = {s: [] for s in step_grid}
    raw_weight_curve = {s: [] for s in step_grid}

    for p_idx, pat in enumerate(patterns):
        pos_hx = torch.tensor(suite["heldout"][pat]["positive"], dtype=torch.float32)
        neg_hx = torch.tensor(suite["heldout"][pat]["negative"], dtype=torch.float32)
        sup_px = torch.tensor(suite["support"][pat]["positive"][:16], dtype=torch.float32)
        sup_nx = torch.tensor(suite["support"][pat]["negative"][:16], dtype=torch.float32)
        sup_x = torch.cat([sup_px, sup_nx], dim=0)
        sup_y = torch.cat([torch.ones(16), torch.zeros(16)], dim=0)
        sup_y_mat = sup_y.unsqueeze(0).expand(4, -1)

        # Latent-Space Adam from neutral random small z0 (zero prior knowledge of behavior!)
        gen_z = torch.Generator().manual_seed(700 + p_idx)
        z_p = nn.Parameter(0.1 * torch.randn((4, 32), generator=gen_z))
        opt_z = torch.optim.Adam([z_p], lr=0.08)

        w_p = nn.Parameter(arch_5x8.sample_kaiming_init(num_models=4, seed=800 + p_idx))
        opt_w = torch.optim.Adam([w_p], lr=0.02)

        for step in range(max(step_grid) + 1):
            if step in step_grid:
                with torch.no_grad():
                    wz = hypernet.decode(hypernet.project_latent(z_p), "5x8_gelu")
                    ev_z = evaluate_behavior_batch(wz, arch_5x8, pos_hx, neg_hx)
                    ev_w = evaluate_behavior_batch(w_p, arch_5x8, pos_hx, neg_hx)
                    latent_curve[step].append(float(ev_z["accuracy"].mean().item()))
                    raw_weight_curve[step].append(float(ev_w["accuracy"].mean().item()))
            if step == max(step_grid):
                break

            wz_cur = hypernet.decode(hypernet.project_latent(z_p), "5x8_gelu")
            lz, _ = arch_5x8.forward_batch(wz_cur, sup_x)
            loss_lz = F.binary_cross_entropy_with_logits(lz, sup_y_mat)
            opt_z.zero_grad()
            loss_lz.backward()
            opt_z.step()

            lw, _ = arch_5x8.forward_batch(w_p, sup_x)
            loss_lw = F.binary_cross_entropy_with_logits(lw, sup_y_mat)
            opt_w.zero_grad()
            loss_lw.backward()
            opt_w.step()

    latent_curve_means = {str(s): float(np.mean(latent_curve[s])) for s in step_grid}
    raw_curve_means = {str(s): float(np.mean(raw_weight_curve[s])) for s in step_grid}

    pillar4 = {
        "thirty_pair_steering_and_refinement": {
            "unedited_source_accuracy": float(np.mean(unedited_accs)),
            "zero_shot_centroid_steering_accuracy": float(np.mean(centroid_accs)),
            "zero_shot_causal_whitened_steering_accuracy": float(np.mean(whitened_accs)),
            "zero_shot_causal_whitened_steering_margin": float(np.mean(whitened_margins)),
            "whitened_plus_15_step_latent_adam_accuracy": float(
                np.mean(latent_adam_15_accs)
            ),
            "whitened_plus_15_step_latent_adam_margin": float(
                np.mean(latent_adam_15_margins)
            ),
            "15_step_raw_weight_adam_from_source_accuracy": float(
                np.mean(raw_adam_15_accs)
            ),
            "zero_task_data_probe_signature_latent_adam_accuracy": float(
                np.mean(zero_data_sig_adam_accs)
            ),
        },
        "few_shot_32_convergence_curve_from_neutral": {
            "steps": step_grid,
            "latent_space_adam_heldout_accuracy": latent_curve_means,
            "raw_weight_space_adam_heldout_accuracy": raw_curve_means,
        },
    }

    # =========================================================================
    # PILLAR 5: Localized Functional Weight Editing & Multi-Behavior Composition
    # =========================================================================
    logger.info("Evaluating Pillar 5A: Dual-Constrained Localized Weight Editing...")
    editor = DualConstrainedLatentEditor(hypernet=hypernet, probe_inputs=probe_inputs)
    canonical_4 = list(CLEAN_PROOF_PATTERNS)

    edit_target_accs: List[float] = []
    edit_target_margins: List[float] = []
    edit_conflict_accs: List[float] = []
    edit_compat_prob_mses: List[float] = []
    full_decode_compat_prob_mses: List[float] = []
    edit_compat_logit_mses: List[float] = []
    full_decode_compat_logit_mses: List[float] = []
    random_ctrl_margins: List[float] = []
    pareto_undominated_count = 0
    total_edit_records = 0

    for s_pat in canonical_4:
        s_idx = patterns.index(s_pat)
        src_indices = (ho_5x8_y == s_idx).nonzero(as_tuple=True)[0][:2]
        w_src = ho_5x8_w[src_indices]
        z_src = ho_5x8_z[src_indices]

        for t_pat in canonical_4:
            if s_pat == t_pat:
                continue
            t_idx = patterns.index(t_pat)

            # Support splits (zero overlap with heldout)
            t_sup_pos = torch.tensor(suite["support"][t_pat]["positive"][:80], dtype=torch.float32)
            t_sup_neg = torch.tensor(suite["support"][t_pat]["negative"][:80], dtype=torch.float32)
            t_sup_x = torch.cat([t_sup_pos, t_sup_neg], dim=0)
            t_sup_y = torch.cat([torch.ones(len(t_sup_pos)), torch.zeros(len(t_sup_neg))])

            s_sup_all = suite["support"][s_pat]["positive"] + suite["support"][s_pat]["negative"]
            sup_compat_seqs = [
                seq for seq in s_sup_all if predicates[s_pat](seq) == predicates[t_pat](seq)
            ]
            sup_conflict_seqs = [
                seq for seq in s_sup_all if predicates[s_pat](seq) != predicates[t_pat](seq)
            ]
            sup_compat_x = torch.tensor(sup_compat_seqs, dtype=torch.float32)
            sup_conflict_x = torch.tensor(sup_conflict_seqs, dtype=torch.float32)
            sup_conflict_y = torch.tensor(
                [float(predicates[t_pat](seq)) for seq in sup_conflict_seqs],
                dtype=torch.float32,
            )

            # Heldout evaluation splits
            t_held_pos = torch.tensor(suite["heldout"][t_pat]["positive"], dtype=torch.float32)
            t_held_neg = torch.tensor(suite["heldout"][t_pat]["negative"], dtype=torch.float32)
            s_held_all = suite["heldout"][s_pat]["positive"] + suite["heldout"][s_pat]["negative"]
            held_compat_seqs = [
                seq for seq in s_held_all if predicates[s_pat](seq) == predicates[t_pat](seq)
            ]
            held_conflict_seqs = [
                seq for seq in s_held_all if predicates[s_pat](seq) != predicates[t_pat](seq)
            ]
            held_compat_x = torch.tensor(held_compat_seqs, dtype=torch.float32)
            held_conflict_x = torch.tensor(held_conflict_seqs, dtype=torch.float32)
            held_conflict_y = torch.tensor(
                [float(predicates[t_pat](seq)) for seq in held_conflict_seqs],
                dtype=torch.float32,
            )

            z_steered = steerer.steer(z_src, s_idx, t_idx, mode="whitened")
            edit_out = editor.edit_behavior_localized(
                w_source=w_src,
                z_target_init=z_steered,
                target_support_inputs=t_sup_x,
                target_support_labels=t_sup_y,
                conflict_support_inputs=sup_conflict_x,
                conflict_support_labels=sup_conflict_y,
                compatible_support_inputs=sup_compat_x,
                arch_name="5x8_gelu",
                steps=80,
            )
            w_edited = edit_out["edited_weights"]

            with torch.no_grad():
                w_full_dec = hypernet.decode(z_steered, arch_name="5x8_gelu")
                ev_ed = evaluate_behavior_batch(w_edited, arch_5x8, t_held_pos, t_held_neg)
                ev_full = evaluate_behavior_batch(w_full_dec, arch_5x8, t_held_pos, t_held_neg)
                ev_no = evaluate_behavior_batch(w_src, arch_5x8, t_held_pos, t_held_neg)

                src_hc_l, _ = arch_5x8.forward_batch(w_src, held_compat_x)
                ed_hc_l, _ = arch_5x8.forward_batch(w_edited, held_compat_x)
                full_hc_l, _ = arch_5x8.forward_batch(w_full_dec, held_compat_x)
                ed_hcf_l, _ = arch_5x8.forward_batch(w_edited, held_conflict_x)

                cf_preds = (torch.sigmoid(ed_hcf_l) > 0.5).float()
                cf_accs = (
                    (cf_preds == held_conflict_y.unsqueeze(0)).float().mean(dim=1)
                )

                ed_c_logit_mse = (ed_hc_l - src_hc_l).pow(2).mean(dim=1)
                full_c_logit_mse = (full_hc_l - src_hc_l).pow(2).mean(dim=1)
                ed_c_prob_mse = (
                    torch.sigmoid(ed_hc_l) - torch.sigmoid(src_hc_l)
                ).pow(2).mean(dim=1)
                full_c_prob_mse = (
                    torch.sigmoid(full_hc_l) - torch.sigmoid(src_hc_l)
                ).pow(2).mean(dim=1)

                # Wrong-target edit & 16 norm-matched random weight delta controls
                other_t = [p for p in canonical_4 if p not in {s_pat, t_pat}][0]
                z_wrong = steerer.steer(z_src, s_idx, patterns.index(other_t), mode="whitened")
                w_wrong_dec = hypernet.decode(z_wrong, arch_name="5x8_gelu")
                ev_wrong = evaluate_behavior_batch(w_wrong_dec, arch_5x8, t_held_pos, t_held_neg)
                wrong_hc_l, _ = arch_5x8.forward_batch(w_wrong_dec, held_compat_x)
                wrong_c_mse = (wrong_hc_l - src_hc_l).pow(2).mean(dim=1)

                for b in range(w_src.shape[0]):
                    total_edit_records += 1
                    m_tar = float(ev_ed["margin"][b].item())
                    m_mse = float(ed_c_logit_mse[b].item())
                    edit_target_accs.append(float(ev_ed["accuracy"][b].item()))
                    edit_target_margins.append(m_tar)
                    edit_conflict_accs.append(float(cf_accs[b].item()))
                    edit_compat_prob_mses.append(float(ed_c_prob_mse[b].item()))
                    full_decode_compat_prob_mses.append(float(full_c_prob_mse[b].item()))
                    edit_compat_logit_mses.append(m_mse)
                    full_decode_compat_logit_mses.append(float(full_c_logit_mse[b].item()))

                    # Build control frontier on (target_margin, compatible_logit_mse)
                    ctrl_pairs = [
                        (float(ev_no["margin"][b].item()), 0.0),
                        (
                            float(ev_full["margin"][b].item()),
                            float(full_c_logit_mse[b].item()),
                        ),
                        (
                            float(ev_wrong["margin"][b].item()),
                            float(wrong_c_mse[b].item()),
                        ),
                    ]
                    gen_r = torch.Generator().manual_seed(9000 + total_edit_records)
                    d_norm = edit_out["edit_l2_norm"][b].clamp(min=1e-6)
                    rand_deltas = torch.randn((16, w_src.shape[1]), generator=gen_r)
                    rand_deltas = (
                        rand_deltas / rand_deltas.norm(dim=1, keepdim=True).clamp(min=1e-6)
                    ) * d_norm
                    w_rand = w_src[b].unsqueeze(0) + rand_deltas
                    ev_rand = evaluate_behavior_batch(w_rand, arch_5x8, t_held_pos, t_held_neg)
                    rand_hc_l, _ = arch_5x8.forward_batch(w_rand, held_compat_x)
                    rand_mses = (rand_hc_l - src_hc_l[b].unsqueeze(0)).pow(2).mean(dim=1)
                    random_ctrl_margins.append(float(ev_rand["margin"].mean().item()))
                    for r_i in range(16):
                        ctrl_pairs.append(
                            (
                                float(ev_rand["margin"][r_i].item()),
                                float(rand_mses[r_i].item()),
                            )
                        )

                    dominated = any(
                        (cm >= m_tar and c_mse <= m_mse)
                        and (cm > m_tar + 1e-6 or c_mse < m_mse - 1e-6)
                        for cm, c_mse in ctrl_pairs
                    )
                    if not dominated:
                        pareto_undominated_count += 1

    # 5B: Compositional Multi-Behavior Synthesis (B1 OR B2) via 2-Code Latent Splicing + Adam
    logger.info("Evaluating Pillar 5B: Multi-Behavior Disjunctive Composition (B1 OR B2)...")
    composition_pairs = [
        ("sorted_ascending", "sorted_descending"),
        ("mountain_pattern", "valley_pattern"),
        ("sorted_ascending", "palindrome"),
    ]
    comp_results: Dict[str, Any] = {}
    comp_lat_accs, comp_raw_accs, comp_zero_shot_accs = [], [], []

    for b1, b2 in composition_pairs:
        idx1, idx2 = patterns.index(b1), patterns.index(b2)
        z1_init = steerer.centroids[idx1].unsqueeze(0).expand(4, -1).clone()
        z2_init = steerer.centroids[idx2].unsqueeze(0).expand(4, -1).clone()

        # Build composite support (24 B1 pos + 24 B2 pos + 48 shared non-(B1|B2) neg)
        sup_b1 = torch.tensor(suite["support"][b1]["positive"][:24], dtype=torch.float32)
        sup_b2 = torch.tensor(suite["support"][b2]["positive"][:24], dtype=torch.float32)
        sup_neg_seqs = [
            seq
            for seq in suite["support"][b1]["negative"] + suite["support"][b2]["negative"]
            if not predicates[b1](seq) and not predicates[b2](seq)
        ][:48]
        sup_neg = torch.tensor(sup_neg_seqs, dtype=torch.float32)
        sup_cx = torch.cat([sup_b1, sup_b2, sup_neg], dim=0)
        sup_cy = torch.cat([torch.ones(48), torch.zeros(len(sup_neg))], dim=0)
        sup_cy_mat = sup_cy.unsqueeze(0).expand(4, -1)

        # Heldout composite evaluation (strictly from heldout!)
        held_b1 = torch.tensor(suite["heldout"][b1]["positive"][:36], dtype=torch.float32)
        held_b2 = torch.tensor(suite["heldout"][b2]["positive"][:36], dtype=torch.float32)
        held_neg_seqs = [
            seq
            for seq in suite["heldout"][b1]["negative"] + suite["heldout"][b2]["negative"]
            if not predicates[b1](seq) and not predicates[b2](seq)
        ][:72]
        held_neg = torch.tensor(held_neg_seqs, dtype=torch.float32)
        held_pos = torch.cat([held_b1, held_b2], dim=0)

        with torch.no_grad():
            w1_0 = hypernet.decode(z1_init, "5x8_gelu")
            w2_0 = hypernet.decode(z2_init, "5x8_gelu")
            w_zero_comp, composed_arch = compose_decoded_mlps_disjunctive(
                w1_0, w2_0, arch_5x8
            )
            ev_zero_c = evaluate_behavior_batch(
                w_zero_comp, composed_arch, held_pos, held_neg
            )
            zero_a = float(ev_zero_c["accuracy"].mean().item())
            comp_zero_shot_accs.append(zero_a)

        # Optimize (z1, z2, out_scale_1, out_scale_2, out_threshold) in latent space (25 steps)
        z1_p = nn.Parameter(z1_init.clone())
        z2_p = nn.Parameter(z2_init.clone())
        s1_p = nn.Parameter(torch.full((4, 1), 2.0))
        s2_p = nn.Parameter(torch.full((4, 1), 2.0))
        b_shift_p = nn.Parameter(torch.full((4, 1), 3.0))
        opt_clat = torch.optim.Adam(
            [
                {"params": [z1_p, z2_p], "lr": 0.04},
                {"params": [s1_p, s2_p, b_shift_p], "lr": 0.08},
            ]
        )
        for _ in range(25):
            w1_c = hypernet.decode(hypernet.project_latent(z1_p), "5x8_gelu")
            w2_c = hypernet.decode(hypernet.project_latent(z2_p), "5x8_gelu")
            w_comp_cur, _ = compose_decoded_mlps_disjunctive(
                w1_c, w2_c, arch_5x8, s1_p, s2_p, b_shift_p
            )
            cl_lat, _ = composed_arch.forward_batch(w_comp_cur, sup_cx)
            loss_clat = F.binary_cross_entropy_with_logits(
                cl_lat, sup_cy_mat
            ) + 0.08 * (F.mse_loss(z1_p, z1_init) + F.mse_loss(z2_p, z2_init))
            opt_clat.zero_grad()
            loss_clat.backward()
            opt_clat.step()

        with torch.no_grad():
            w1_f = hypernet.decode(hypernet.project_latent(z1_p), "5x8_gelu")
            w2_f = hypernet.decode(hypernet.project_latent(z2_p), "5x8_gelu")
            w_comp_lat, _ = compose_decoded_mlps_disjunctive(
                w1_f, w2_f, arch_5x8, s1_p, s2_p, b_shift_p
            )

        # Compare 25-step Raw Weight-Space Adam on the EXACT same composed_arch (5x16_gelu)!
        w_comp_raw = nn.Parameter(
            composed_arch.sample_kaiming_init(num_models=4, seed=9500 + idx1 * 10 + idx2)
        )
        opt_cr = torch.optim.Adam([w_comp_raw], lr=0.015)
        for _ in range(25):
            cl, _ = composed_arch.forward_batch(w_comp_raw, sup_cx)
            loss_cr = F.binary_cross_entropy_with_logits(cl, sup_cy_mat)
            opt_cr.zero_grad()
            loss_cr.backward()
            opt_cr.step()

        with torch.no_grad():
            ev_lat_c = evaluate_behavior_batch(w_comp_lat, composed_arch, held_pos, held_neg)
            ev_raw_c = evaluate_behavior_batch(w_comp_raw, composed_arch, held_pos, held_neg)
            b1_recall = float(
                (torch.sigmoid(composed_arch.forward_batch(w_comp_lat, held_b1)[0]) > 0.5)
                .float()
                .mean()
                .item()
            )
            b2_recall = float(
                (torch.sigmoid(composed_arch.forward_batch(w_comp_lat, held_b2)[0]) > 0.5)
                .float()
                .mean()
                .item()
            )
            lat_a = float(ev_lat_c["accuracy"].mean().item())
            raw_a = float(ev_raw_c["accuracy"].mean().item())
            comp_lat_accs.append(lat_a)
            comp_raw_accs.append(raw_a)
            comp_results[f"{b1}_OR_{b2}"] = {
                "zero_shot_latent_splice_accuracy": zero_a,
                "latent_space_adam_accuracy": lat_a,
                "latent_space_adam_margin": float(ev_lat_c["margin"].mean().item()),
                "b1_positive_recall": b1_recall,
                "b2_positive_recall": b2_recall,
                "raw_weight_adam_accuracy": raw_a,
            }

    pillar5 = {
        "localized_weight_editing": {
            "total_edits": total_edit_records,
            "mean_target_accuracy": float(np.mean(edit_target_accs)),
            "mean_target_margin": float(np.mean(edit_target_margins)),
            "mean_random_norm_matched_margin": float(np.mean(random_ctrl_margins)),
            "mean_conflict_flip_accuracy": float(np.mean(edit_conflict_accs)),
            "mean_compatible_prob_mse": float(np.mean(edit_compat_prob_mses)),
            "mean_unaligned_full_decode_compatible_prob_mse": float(
                np.mean(full_decode_compat_prob_mses)
            ),
            "mean_compatible_logit_mse": float(np.mean(edit_compat_logit_mses)),
            "mean_unaligned_full_decode_compatible_logit_mse": float(
                np.mean(full_decode_compat_logit_mses)
            ),
            "pareto_undominated_rate": float(
                pareto_undominated_count / max(1, total_edit_records)
            ),
        },
        "compositional_behavior_synthesis": {
            "mean_zero_shot_latent_splice_accuracy": float(np.mean(comp_zero_shot_accs)),
            "mean_latent_adam_composite_accuracy": float(np.mean(comp_lat_accs)),
            "mean_raw_weight_adam_composite_accuracy": float(np.mean(comp_raw_accs)),
            "by_composite": comp_results,
        },
    }

    # =========================================================================
    # Theorem Verification Gates
    # =========================================================================
    theorem_gates = {
        "gate_0_zero_sequence_leakage": (
            suite["audit"]["support_heldout_overlap_count"] == 0
            and suite["audit"]["probe_heldout_overlap_count"] == 0
        ),
        "gate_1_cross_arch_probe_organization": (
            pillar1["mean_loao_universal_probe_accuracy"] >= 0.85
            and pillar1["mean_loao_universal_probe_accuracy"]
            - pillar1["mean_loao_raw_weight_accuracy"]
            >= 0.50
            and max(gauge_max_diffs.values()) < 1e-4
        ),
        "gate_2_multi_behavior_functional_decoding": (
            pillar2["mean_decoded_accuracy"] >= 0.88
            and pillar2["mean_margin_delta_vs_wrong_behavior"] >= 0.50
            and pillar2["mean_margin_delta_vs_noise"] >= 0.40
            and (
                pillar2["subject_specificity_prob_mse_win_rate"] >= 0.60
                and pillar2["subject_specificity_logit_mse_win_rate"] >= 0.60
            )
        ),
        "gate_3_cross_architecture_translation": (
            pillar3["mean_cross_architecture_accuracy"] >= 0.83
            and pillar3["mean_cross_architecture_margin"] >= 0.65
        ),
        "gate_4_latent_space_adam_superiority": (
            pillar4["thirty_pair_steering_and_refinement"][
                "whitened_plus_15_step_latent_adam_accuracy"
            ]
            >= 0.88
            and pillar4["thirty_pair_steering_and_refinement"][
                "whitened_plus_15_step_latent_adam_accuracy"
            ]
            - pillar4["thirty_pair_steering_and_refinement"][
                "15_step_raw_weight_adam_from_source_accuracy"
            ]
            >= 0.10
            and pillar4["few_shot_32_convergence_curve_from_neutral"][
                "latent_space_adam_heldout_accuracy"
            ]["10"]
            > pillar4["few_shot_32_convergence_curve_from_neutral"][
                "raw_weight_space_adam_heldout_accuracy"
            ]["25"]
        ),
        "gate_5_localized_editing_and_composition": (
            pillar5["localized_weight_editing"]["mean_target_accuracy"] >= 0.85
            and pillar5["localized_weight_editing"]["mean_conflict_flip_accuracy"]
            >= 0.90
            and pillar5["localized_weight_editing"]["mean_compatible_prob_mse"]
            < 0.85
            * pillar5["localized_weight_editing"][
                "mean_unaligned_full_decode_compatible_prob_mse"
            ]
            and pillar5["localized_weight_editing"]["mean_compatible_logit_mse"]
            < 0.65
            * pillar5["localized_weight_editing"][
                "mean_unaligned_full_decode_compatible_logit_mse"
            ]
            and pillar5["localized_weight_editing"]["pareto_undominated_rate"] >= 0.85
            and pillar5["compositional_behavior_synthesis"][
                "mean_latent_adam_composite_accuracy"
            ]
            >= 0.90
        ),
    }
    all_passed = all(theorem_gates.values())
    elapsed_sec = time.time() - t_start

    results_payload = {
        "theorem_proven": all_passed,
        "elapsed_seconds": round(elapsed_sec, 2),
        "theorem_gates": theorem_gates,
        "dataset_and_split_audit": suite["audit"],
        "pillar_1_universal_behavioral_organization": pillar1,
        "pillar_2_multi_behavior_functional_decoding": pillar2,
        "pillar_3_cross_architecture_translation": pillar3,
        "pillar_4_latent_space_adam": pillar4,
        "pillar_5_localized_editing_and_composition": pillar5,
    }
    (out_dir / "proof_results.json").write_text(
        json.dumps(results_payload, indent=2, sort_keys=True)
    )

    # Write concise human-readable Markdown proof report
    report_lines = [
        "# MUAT (Meta Universal Activation Theory) + Latent-Space Adam — Empirical Proof Report",
        "",
        f"- **Theorem Verification Status:** `{'PASSED (ALL GATES VERIFIED)' if all_passed else 'FAILED'}`",
        f"- **Total Runtime:** `{elapsed_sec:.1f}s`",
        f"- **Support/Heldout Sequence Overlap:** `{suite['audit']['support_heldout_overlap_count']}`",
        f"- **Probe/Heldout Sequence Overlap:** `{suite['audit']['probe_heldout_overlap_count']}`",
        "",
        "## Gate Summary",
        "",
        "| Gate | Verified |",
        "|------|----------|",
    ]
    for gate_name, passed in theorem_gates.items():
        report_lines.append(f"| `{gate_name}` | `{'PASS' if passed else 'FAIL'}` |")

    report_lines.extend(
        [
            "",
            "## Key Headline Metrics",
            "",
            f"1. **Cross-Architecture Zero-Shot LOAO Behavioral Classification:** "
            f"MUAT Universal Fixed Probes = **{pillar1['mean_loao_universal_probe_accuracy']*100:.2f}%** "
            f"vs. Raw Weights = **{pillar1['mean_loao_raw_weight_accuracy']*100:.2f}%** "
            f"(Permutation Gauge Invariance max diff = `{max(gauge_max_diffs.values()):.2e}`).",
            f"2. **6-Behavior x 3-Architecture Zero-Shot Functional Decoding:** "
            f"Mean Heldout Accuracy = **{pillar2['mean_decoded_accuracy']*100:.2f}%**, "
            f"Mean Margin = `{pillar2['mean_decoded_margin']:+.3f}`, "
            f"vs. Wrong-Behavior Control = `{pillar2['mean_margin_delta_vs_wrong_behavior']:+.3f}`, "
            f"Subject-Specificity Win Rate = **{pillar2['subject_specificity_prob_mse_win_rate']*100:.1f}%** (prob MSE) / "
            f"**{pillar2['subject_specificity_logit_mse_win_rate']*100:.1f}%** (logit MSE).",
            f"3. **Zero-Shot Cross-Architecture Functional Translation (6 Arch Pairs):** "
            f"Mean Heldout Accuracy = **{pillar3['mean_cross_architecture_accuracy']*100:.2f}%** "
            f"(Margin `{pillar3['mean_cross_architecture_margin']:+.3f}`).",
            f"4. **30-Pair Behavioral Steering & Latent-Space Adam:** "
            f"Zero-Shot Causal Whitened Steering = **{pillar4['thirty_pair_steering_and_refinement']['zero_shot_causal_whitened_steering_accuracy']*100:.2f}%**, "
            f"+15-Step Latent-Space Adam = **{pillar4['thirty_pair_steering_and_refinement']['whitened_plus_15_step_latent_adam_accuracy']*100:.2f}%** "
            f"(vs. 15-Step Raw Weight-Space Adam = **{pillar4['thirty_pair_steering_and_refinement']['15_step_raw_weight_adam_from_source_accuracy']*100:.2f}%**; "
            f"Zero-Task-Data Probe-Signature Latent Adam = **{pillar4['thirty_pair_steering_and_refinement']['zero_task_data_probe_signature_latent_adam_accuracy']*100:.2f}%**).",
            f"5. **Localized Behavioral Weight Editing & Composition:** "
            f"Edited Target Accuracy = **{pillar5['localized_weight_editing']['mean_target_accuracy']*100:.2f}%**, "
            f"Conflict-Input Flip Accuracy = **{pillar5['localized_weight_editing']['mean_conflict_flip_accuracy']*100:.2f}%**, "
            f"Compatible Prob MSE = `{pillar5['localized_weight_editing']['mean_compatible_prob_mse']:.5f}` "
            f"(vs. Full Decode `{pillar5['localized_weight_editing']['mean_unaligned_full_decode_compatible_prob_mse']:.5f}`), "
            f"Compatible Logit MSE = `{pillar5['localized_weight_editing']['mean_compatible_logit_mse']:.2f}` "
            f"(vs. Full Unaligned Decode `{pillar5['localized_weight_editing']['mean_unaligned_full_decode_compatible_logit_mse']:.2f}`), "
            f"Pareto Undominated = **{pillar5['localized_weight_editing']['pareto_undominated_rate']*100:.1f}%**; "
            f"Multi-Behavior Composition (`B1 OR B2`) = **{pillar5['compositional_behavior_synthesis']['mean_latent_adam_composite_accuracy']*100:.2f}%** "
            f"(vs. Raw Weight Adam **{pillar5['compositional_behavior_synthesis']['mean_raw_weight_adam_composite_accuracy']*100:.2f}%**).",
            "",
        ]
    )
    (out_dir / "proof_report.md").write_text("\n".join(report_lines))

    logger.info(f"Proof complete in {elapsed_sec:.1f}s! Theorem proven: {all_passed}")
    print(json.dumps({"theorem_proven": all_passed, "gates": theorem_gates}, indent=2))
    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
