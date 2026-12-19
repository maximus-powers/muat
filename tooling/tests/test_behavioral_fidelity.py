"""Numerical contracts and consistency of the recorded checkpoint study."""

import io
import json
import math
import shutil
import sys
import urllib.request
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tooling.prescale_readiness.behavioral_fidelity import (
    disagreement_swap_fidelity,
    profile_transfer_metrics,
    single_pass_behavioral_fidelity,
    teacher_competence_gate,
)


def test_gate():
    assert teacher_competence_gate([1.8, 0.85], [2, 1]).passed
    gate = teacher_competence_gate([1.81, 0.86, 1], [2, 1, 2])
    assert not gate.passed and gate.fraction_passing == 1 / 3
    assert gate.min_abs_gain == pytest.approx(0.14)
    assert gate.mean_relative_gain == pytest.approx((0.095 + 0.14 + 0.5) / 3)
    assert "1/3" in gate.reason
    for bad in ([], [-1], [np.nan], [[1]], [1, 2]):
        with pytest.raises(ValueError):
            teacher_competence_gate(bad, [1])


def test_mask_and_identity():
    logits = torch.arange(42.0).reshape(2, 3, 7)
    mask = torch.tensor([[True, True, False], [True, False, False]])
    logits[~mask] = torch.nan
    labels = torch.where(mask, 6, -100)
    states = [logits] * 6
    result = single_pass_behavioral_fidelity(
        logits, logits, labels, mask, states, states
    )
    assert result.forward_kl == result.reverse_kl == result.js_divergence == 0
    assert (
        result.top1_agreement
        == result.top5_agreement
        == result.top1_in_target_top5
        == 1
    )
    assert result.mean_cosine == pytest.approx(1)
    assert result.mean_cka == pytest.approx(1)
    assert result.mean_relative_l2 == result.mean_token_relative_l2 == 0
    assert result.target_token_nll == pytest.approx(
        np.log(np.exp(np.arange(-6, 1)).sum())
    )
    for bad in (mask.int(), mask[:1], ~torch.ones_like(mask)):
        with pytest.raises(ValueError):
            single_pass_behavioral_fidelity(logits, logits, labels, bad)


def test_gauge_and_degenerate():
    rng = np.random.default_rng(27)
    x = rng.normal(size=(3, 4, 7))
    q = np.linalg.qr(rng.normal(size=(7, 7)))[0]
    y = 3 * (x @ q)[:, :, rng.permutation(7)] + 1
    args = (x, x, np.zeros((3, 4), int), np.ones((3, 4), bool))
    result = single_pass_behavioral_fidelity(*args, [x] * 4, [y] * 4)
    assert result.depth_cka == pytest.approx([1] * 4)
    assert result.mean_cosine < 0.9 and result.mean_relative_l2 > 1
    constant = single_pass_behavioral_fidelity(*args, [x], [np.ones_like(y)])
    assert constant.mean_cka is None
    cross = single_pass_behavioral_fidelity(
        *args, [x], [np.concatenate([y, y], axis=2)] * 2
    )
    assert cross.mean_cka == pytest.approx(1) and cross.mean_cosine is None


def test_disjoint_top_five():
    x = np.array([[[1000, 4, 3, 2, 1, 0, -1, -2, -3, -1000]]])
    result = single_pass_behavioral_fidelity(x, x[..., ::-1].copy(), [[0]], [[True]])
    assert result.forward_kl == pytest.approx(2000)
    assert result.js_divergence == pytest.approx(math.log(2))
    assert result.top5_agreement == result.top1_in_target_top5 == 0


def test_swap():
    x = (
        torch.tensor([[[2.0, 0.0], [0.0, 2.0]], [[0.0, 1.0], [1.0, 2.0]]])
        .double()
        .log_softmax(-1)
    )
    y = x.flip(-1)
    y[1] = x[1]
    mask = torch.tensor([[True, False], [True, True]])
    same = disagreement_swap_fidelity(x, y, x, x, mask)
    assert same.discrete_swap_advantage == same.continuous_kl_swap_all == 0
    result = disagreement_swap_fidelity(x, y, x, y, mask)
    assert result.disagreement_count == 1 and result.total_tokens == 3
    assert result.discrete_swap_advantage == 1
    assert result.continuous_kl_swap_all == pytest.approx(2 * np.tanh(1) / 3)
    assert result.continuous_kl_swap_on_d == pytest.approx(2 * np.tanh(1))
    assert result.continuous_kl_swap_all_ci95 == pytest.approx((0, 2 * np.tanh(1)))
    assert result == disagreement_swap_fidelity(x, y, x, y, mask)
    empty = disagreement_swap_fidelity(x[mask], x[mask], x[mask], y[mask])
    assert not empty.defined and empty.discrete_swap_advantage is None
    assert empty.continuous_kl_swap_on_d_ci95 is None


def test_shape_vs_level():
    y = np.array([[-100, -99, -98], [102, 103, 104], [0, 0, 0]])
    flat = profile_transfer_metrics(y, y.mean(1, keepdims=True) + np.zeros_like(y), 0)
    assert flat.pooled_r2 > 0.99 and flat.valid_target_rows == 2
    assert flat.within_row_centered_r2 == flat.pooled_row_centered_r2 == 0
    assert flat.directional_valid_rows == 0
    assert flat.row_cosine is flat.row_standardized_r2 is None
    scaled = profile_transfer_metrics(y, 3 * y + 7, [0, 1, 2])
    assert scaled.row_standardized_r2 == pytest.approx(1)
    assert scaled.within_row_centered_r2 == pytest.approx(-3)
    assert scaled.pooled_row_centered_r2 == pytest.approx(-3)
    assert profile_transfer_metrics([[1, 1]], [[1, 1]], 1).pooled_r2 is None


def test_profile_denominators():
    empty = profile_transfer_metrics([[1, 1]], [[0, 2]], 0)
    assert empty.valid_target_rows == empty.directional_valid_rows == 0
    assert empty.within_row_centered_r2 is empty.pooled_row_centered_r2 is None
    assert empty.row_cosine is empty.row_standardized_r2 is None
    mixed = profile_transfer_metrics(
        [[0, 2], [0, 2], [3, 3]], [[0, 2], [0, 1], [2, 4]], 0, std_tol=0.5
    )
    assert (mixed.valid_target_rows, mixed.directional_valid_rows) == (2, 1)
    assert mixed.within_row_centered_r2 == mixed.pooled_row_centered_r2 == 0.5
    assert mixed.row_cosine == pytest.approx(1)
    assert mixed.row_standardized_r2 == 1


def test_empty_checkpoint_workspace(tmp_path, monkeypatch):
    from tooling.prescale_readiness import consistent_fidelity_benchmark as bench

    locks = tmp_path / ".local_agent_state/overnight"
    scratch = tmp_path / "scratch"
    monkeypatch.setattr(bench, "LOCKS", locks)
    monkeypatch.setattr(bench, "SUMMARY", tmp_path / "consistent_fidelity_summary.json")
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    monkeypatch.setattr(bench.os, "environ", bench.os.environ.copy())
    monkeypatch.setitem(sys.modules, "models", SimpleNamespace(LM=lambda path: path))
    monkeypatch.setitem(sys.modules, "protocol_v3", SimpleNamespace())
    volumes = []

    def usage(path):
        assert path.is_dir()
        volumes.append(path)
        return SimpleNamespace(free=30 * 2**30)

    monkeypatch.setattr(shutil, "disk_usage", usage)
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(b"bad"))
    with bench.lock("mps"):
        assert (locks / "mps.lock").is_file()
    pilot = tmp_path / "consistent_fidelity_length_pilot.json"
    shutil.copyfile(bench.PILOT, pilot)
    monkeypatch.setattr(bench, "PILOT", pilot)
    assert bench.length_pilot()["heldout_ids"]
    pilot.write_bytes(pilot.read_bytes() + b" ")
    with pytest.raises(ValueError, match="pilot"):
        bench.length_pilot()
    assert not bench.SUMMARY.exists()
    with (
        pytest.raises(ValueError, match="digest"),
        bench.checkpoints(bench.PINS, scratch=scratch),
    ):
        pytest.fail("Corrupt checkpoint passed verification")
    assert volumes and set(volumes) == {scratch}
    assert not list(scratch.iterdir())
    assert (locks / "hf_weight_cache.lock").is_file()

    manifest = tmp_path / "manifest.json"
    prior = json.loads(bench.MANIFEST.read_bytes())
    for spec in prior["models"].values():
        spec["sha256"] = {
            name: sha256(b"fixture").hexdigest() for name in spec["sha256"]
        }
    manifest.write_text(json.dumps(prior))
    monkeypatch.setattr(bench, "MANIFEST", manifest)
    monkeypatch.setattr(
        bench, "MANIFEST_SHA256", sha256(manifest.read_bytes()).hexdigest()
    )
    monkeypatch.setattr(
        urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(b"fixture")
    )
    with bench.checkpoints(bench.PINS, scratch=scratch) as (models, _):
        for repo, folder in models.items():
            assert folder.is_relative_to(scratch)
            assert {p.name for p in folder.iterdir()} == set(
                prior["models"][repo]["sha256"]
            )
    assert not list(scratch.iterdir())


def test_design_is_disjoint():
    from tooling.prescale_readiness.consistent_fidelity_benchmark import (
        SPLITS,
        samples,
        subjects,
        texts,
    )

    for d in range(4):
        sets = [set(texts(key, d)) for key in SPLITS if key != "teacher_train"]
        train = {
            row
            for s in subjects() + subjects(True)
            if s.domain == d
            for row in samples(s, 192 if s.role == "weak" else 160)
        }
        sets.append(train)
        assert len(set.union(*sets)) == sum(map(len, sets))
        assert [len(x) for x in sets[:3]] == [8, 16, 32]


def test_cross_domain_probe_pairing():
    from tooling.prescale_readiness.consistent_fidelity_benchmark import (
        cross_domain_pair,
        subjects,
    )

    held = [s for s in subjects() if s.role == "test"]
    for domain, expected in enumerate(((1, 5), (2, 6), (3, 7), (0, 4))):
        pair = cross_domain_pair(domain)
        assert pair == expected
        assert [held[i].style for i in pair] == [4, 5]


def test_recorded_results():
    from tooling.prescale_readiness.consistent_fidelity_benchmark import (
        ARMS,
        DOMAINS,
        HARD,
        PINS,
        PYTHIA,
        SOFT,
        length_pilot,
        report,
        subjects,
    )

    folder = Path(__file__).resolve().parents[1] / "prescale_readiness"
    data = json.loads((folder / "consistent_fidelity_summary.json").read_text())
    assert data["revisions"] == PINS
    assert length_pilot() == data["length_pilot"]
    assert report(data) == (folder / "consistent_fidelity_report.md").read_text()
    part = data["decoding"]
    assert (
        part["probe_positions"],
        part["bank_size"],
        part["validation_size"],
        part["test_size"],
    ) == (192, 12, 4, 8)
    assert len({s.seed for s in subjects()}) == 24
    assert len(part["plans"]) == 8
    assert [item["seed"] for item in part["strong"]["teachers"]] == [
        s.seed for s in subjects()
    ]
    assert part["weak"]["oracle_fidelity"]["forward_kl"] == 0
    assert not part["weak"]["gate"]["passed"]
    assert part["strong"]["test_gate"]["min_relative_gain"] > 0.35
    assert part["strong"]["gate"]["passed"]
    assert part["selection"] == min(part["grid"], key=lambda row: row["validation_kl"])
    for row in part["plans"]:
        assert row["refined_kl"] <= row["ridge_kl"] <= row["base_kl"]
        assert len(row["ridge"]) == 12 and min(row["ridge"] + row["refined"]) >= 0

    def check_scores(row, depth):
        for name in (
            "forward_kl",
            "reverse_kl",
            "candidate_token_nll",
            "target_token_nll",
            "mean_relative_l2",
        ):
            assert 0 <= row[name] < math.inf
        for name in (
            "top1_agreement",
            "top5_agreement",
            "top1_in_target_top5",
            "mean_cka",
        ):
            assert 0 <= row[name] <= 1
        assert len(row["depth_cka"]) == 4 and 0 <= row["js_divergence"] <= math.log(2)
        for name in ("cosine", "relative_l2", "token_relative_l2"):
            assert len(row["layer_" + name]) == depth
            assert np.mean(row["layer_" + name]) == pytest.approx(row["mean_" + name])

    cross_subjects = []
    for domain, probe_domain in zip(
        DOMAINS, ("SQL", "Python", "Science", "JSON"), strict=True
    ):
        group = part["domains"][domain]
        assert len(group["sequence_lengths"]) == 32
        assert all(24 <= n <= 32 for n in group["sequence_lengths"])
        control = group["CrossDomainProbeControl"]
        assert control["probe_domain"] == probe_domain
        assert len(control["subjects"]) == 2
        for row in control["subjects"]:
            check_scores(row, 6)
            cross_subjects.append(row)
        for arm in ARMS:
            pair = group["arms"][arm]
            swap = pair["swap"]
            assert (
                0
                < swap["disagreement_count"]
                <= swap["total_tokens"]
                == sum(group["sequence_lengths"]) - 32
            )
            for row in pair["subjects"]:
                check_scores(row, 6)
    for arm in ARMS:
        row = part["arms"][arm]
        check_scores(row, 6)
        swap = row["swap"]
        assert len(swap["continuous_kl_swap_on_d_ci95"]) == 2
        if arm in ("Base", "MeanAdapter"):
            assert (
                swap["discrete_swap_advantage"] == swap["continuous_kl_swap_all"] == 0
            )
    cross = part["CrossDomainProbeControl"]
    check_scores(cross, 6)
    for metric, value in cross.items():
        assert value == pytest.approx(
            np.mean([s[metric] for s in cross_subjects], axis=0)
        )
    for name in ("ClosedFormProbeRidge", "ProbeKLRefined"):
        matched = part["arms"][name]
        assert cross["forward_kl"] > 5 * matched["forward_kl"]
        for metric in ("top1_agreement", "mean_cosine", "mean_cka"):
            assert cross[metric] < matched[metric]
    sibling = part["arms"]["SameDomainSiblingProbeControl"]
    ridge = part["arms"]["ClosedFormProbeRidge"]
    for key in (
        "discrete_swap_advantage",
        "continuous_kl_swap_all",
        "continuous_kl_swap_on_d",
    ):
        assert sibling["swap"][key] == pytest.approx(-ridge["swap"][key])
    low, high = part["arms"]["ProbeKLRefined"]["swap"]["continuous_kl_swap_all_ci95"]
    assert low < 0 < high
    for repo in PINS:
        results = data["editing"][repo]
        for arm in (HARD, SOFT):
            row = results[arm]
            check_scores(row, 6 if repo == PYTHIA else 30)
            assert row["anchor_passages"] == 64 and len(row["target_logp_shifts"]) == 32
            assert row["anchor_ppl"] == pytest.approx(
                math.exp(row["candidate_token_nll"])
            )
            assert (
                sum(row["causal"])
                == row["strict_loeo"]
                <= sum(row["flips"])
                == row["exact_flips"]
                <= 32
            )
        assert results[SOFT]["strict_loeo"] == 29
        assert results[SOFT]["covariance_tokens"] == 11520
        assert results[HARD]["cutoff"] == 0


def test_asymmetric_kl_and_prefiltered_drift():
    p = np.array([0.2, 0.8])
    q = np.array([0.6, 0.4])
    x, y = np.array([[1.0, 0], [0, 3]]), np.array([[2.0, 0], [0, 3]])
    result = single_pass_behavioral_fidelity(
        np.broadcast_to(np.log(p), (1, 2, 2)).copy(),
        np.broadcast_to(np.log(q), (1, 2, 2)).copy(),
        [[0, 1]],
        [[True, True]],
        [x],
        [y],
    )
    assert result.forward_kl == pytest.approx(p @ np.log(p / q))
    assert result.reverse_kl == pytest.approx(q @ np.log(q / p))
    assert result.mean_relative_l2 == pytest.approx(1 / math.sqrt(10))
    assert result.mean_token_relative_l2 == pytest.approx(0.5)
    assert result.top1_agreement == 0 and result.top5_agreement == 1


def test_ties_invalid_labels_and_invalid_profile():
    x = torch.zeros(1, 1, 20)
    assert (
        single_pass_behavioral_fidelity(x, x, [[1]], [[True]]).top1_in_target_top5 == 1
    )
    with pytest.raises(ValueError):
        single_pass_behavioral_fidelity(x, x, [[-100]], [[True]])
    with pytest.raises(ValueError):
        profile_transfer_metrics([[1, 2]], [[2, 1]], [0, 1, 2])
    with pytest.raises(ValueError):
        disagreement_swap_fidelity(x, x, x, x)


def test_pooled_and_mean_shape_scores_differ():
    y = np.array([[-1, 1], [-3, 3]])
    p = np.array([[1, -1], [-3, 3]])
    metric = profile_transfer_metrics(y, p, [0, 0])
    assert metric.within_row_centered_r2 == pytest.approx(-1.0)
    assert metric.pooled_row_centered_r2 == pytest.approx(0.6)
    assert metric.row_cosine == pytest.approx(0.0)
