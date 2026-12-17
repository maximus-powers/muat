"""Exercise the replay from a plain tree with no Git or private state."""

import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
from collections.abc import Iterator
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from tooling.prescale_readiness._paired_pins import (
    CONFIRMATIONS,
    CONSENSUS,
    OBSERVABILITY,
    PINNING,
    PRECISION,
    TRUST,
)
from tooling.prescale_readiness.comparisons import (
    ATLAS,
    FLOW,
    HELD_OUT,
    META,
    OBS,
    PILOTS,
    WIRE,
)

ROOT = Path(__file__).resolve().parents[2]
PROBES = Path("02_behavioral_fingerprinting/E_empirical_large_experiments")
TOOL = Path("tooling/prescale_readiness")
LARGE = Path("04_weight_decoding/E_empirical_large_experiments")
BRIDGE = LARGE / "orthogonal_1b_8b_bridge_gate"
RECOVERY = LARGE / "bridge_stage2_function_runner"


LOAD = Path(
    "02_behavioral_fingerprinting/C_controlled_small_experiments/behavioral_superposition_load_meter"
)
TRANSFER = Path(
    "03_behavioral_algebra/E_empirical_large_experiments/cross_architecture_manifold_transfer"
)
SYNTHESIS = LARGE / "clean_slate_dense_transformer_synthesis"
EXPANSION = LARGE / "elastic_dense_expansion_and_repacking_1b_8b"
EXPANSION_RUNNER = LARGE / "elastic_expansion_stage2_recovery_runner"
PAIRED = [
    Path(
        "02_behavioral_fingerprinting/C_controlled_small_experiments/active_boundary_probes_and_gauge_canonicalization"
    ),
    Path(
        "04_weight_decoding/C_controlled_small_experiments/hypernet_prior_plus_analytic_readout_polish"
    ),
    Path(
        "04_weight_decoding/C_controlled_small_experiments/shared_dense_growth_vs_compartmentalized_experts"
    ),
    Path(
        "04_weight_decoding/C_controlled_small_experiments/nonlinear_superposition_vs_linear_nullspace"
    ),
    Path(
        "03_behavioral_algebra/E_empirical_large_experiments/generalist_manifold_denoising_and_fusion"
    ),
    Path(
        "04_weight_decoding/D_reproduced_medium_experiments/unstarved_chunked_hypernetwork_bakeoff"
    ),
    SYNTHESIS,
    EXPANSION,
    LOAD,
    TRANSFER,
    *CONFIRMATIONS,
]


def test_weight_free_fixtures() -> None:
    folder = ROOT / PROBES / "fixtures"
    assert (folder / "SHA256SUMS").is_file()
    with np.load(folder / "b1_responses_and_panel.npz", allow_pickle=False) as data:
        assert data["byte_nll"].shape == (200, 768, 4)
        assert data["byte_nll"].dtype == np.float32
    with np.load(folder / "multichannel_200_bundle.npz", allow_pickle=False) as data:
        assert data["observation"].shape == (200, 96, 3)
        assert data["target"].shape == (200, 32, 3)
        assert data["target_valid"].all(axis=1).sum() == 184


def test_profile_scale_and_offset() -> None:
    from tooling.prescale_readiness.replay import profile

    y = np.array([[0, 1, 2], [2, 4, 6]], dtype=float)
    metrics = profile(y, y * [[2], [1]] + 7)
    assert metrics["row_cosine"] == pytest.approx(1)
    assert metrics["standardized_zscore_r2"] == pytest.approx(1)
    assert metrics["unstandardized_within_row_r2"] == pytest.approx(0.5)
    flat = profile(y, np.ones_like(y))
    assert flat["valid_target_rows"] == 2 and flat["directional_valid_rows"] == 0
    assert flat["unstandardized_within_row_r2"] == 0
    assert flat["standardized_zscore_r2"] is flat["row_cosine"] is None


def test_profile_mixed_and_constant_targets() -> None:
    from tooling.prescale_readiness.replay import profile

    y = np.array([[0, 2], [0, 2], [0, 1]])
    pred = np.array([[0, 2], [0, 1], [0, 2]])
    mixed = profile(y, pred, std_tol=0.5)
    assert mixed["valid_target_rows"] == 2 and mixed["directional_valid_rows"] == 1
    assert mixed["unstandardized_within_row_r2"] == 0.5
    assert mixed["row_cosine"] == pytest.approx(1)
    assert mixed["standardized_zscore_r2"] == 1
    empty = profile(np.ones_like(y), pred)
    assert empty["valid_target_rows"] == empty["directional_valid_rows"] == 0
    assert empty["unstandardized_within_row_r2"] is None
    assert empty["row_cosine"] is empty["standardized_zscore_r2"] is None
    with pytest.raises(ValueError):
        profile(y, pred * np.nan)


@pytest.fixture
def fidelity_tree(tmp_path: Path) -> tuple[Path, dict[str, Any]]:
    from tooling.prescale_readiness.replay import COLLATERAL

    manifest = (
        Path("04_weight_decoding/C_controlled_small_experiments")
        / COLLATERAL
        / "frozen_track4b_manifest.json"
    )
    (tmp_path / manifest).parent.mkdir(parents=True)
    shutil.copyfile(ROOT / manifest, tmp_path / manifest)
    (tmp_path / TOOL).mkdir(parents=True)
    summary = ROOT / TOOL / "consistent_fidelity_summary.json"
    return tmp_path / TOOL / summary.name, json.loads(summary.read_bytes())


@pytest.mark.parametrize(
    "name",
    [
        "Base",
        "MeanAdapter",
        "SameDomainSiblingProbeControl",
        "ClosedFormProbeRidge",
        "ProbeKLRefined",
        "CrossDomainProbeControl",
    ],
)
def test_replay_checks_each_fidelity_arm(
    tmp_path: Path, fidelity_tree: tuple[Path, dict[str, Any]], name: str
) -> None:
    from tooling.prescale_readiness.replay import fidelity

    path, data = fidelity_tree
    group = data["decoding"]["domains"]["JSON"]
    arm = group[name] if name == "CrossDomainProbeControl" else group["arms"][name]
    arm["subjects"][0]["mean_cka"] -= 0.1
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=name):
        fidelity(tmp_path, required=True)


@pytest.mark.parametrize(
    "change", ["missing", "wrong_domain", "renamed", "unbalanced", "missing_metric"]
)
def test_replay_checks_fidelity_design(
    tmp_path: Path, fidelity_tree: tuple[Path, dict[str, Any]], change: str
) -> None:
    from tooling.prescale_readiness.replay import fidelity

    path, data = fidelity_tree
    dec = data["decoding"]
    cross = "CrossDomainProbeControl"
    science = dec["domains"]["Science"][cross]
    if change == "missing":
        del dec[cross]
    elif change == "wrong_domain":
        science["probe_domain"] = "Python"
    elif change == "renamed":
        for panel in [dec, *dec["domains"].values()]:
            panel["arms"]["unknown"] = panel["arms"].pop(
                "SameDomainSiblingProbeControl"
            )
    elif change == "missing_metric":
        del dec[cross]["forward_kl"]
        for group in dec["domains"].values():
            for row in group[cross]["subjects"]:
                del row["forward_kl"]
    else:
        dec["domains"]["SQL"][cross]["subjects"].append(science["subjects"].pop())
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="fidelity|CrossDomainProbeControl"):
        fidelity(tmp_path, required=True)


def copy_replay_tree(tmp_path: Path) -> None:
    # Copy only the study trees, their packages and the CLI. A fresh interpreter
    # cannot reuse a module imported by another study in this pytest session.
    for folder in (
        PROBES,
        ATLAS,
        WIRE,
        FLOW,
        META,
        OBS,
        PAIRED[0],
        PAIRED[5],
        PRECISION,
        CONSENSUS,
        PINNING,
        OBSERVABILITY,
        LOAD,
        PROBES.parent / "behavioral-fingerprinting",
        Path("04_weight_decoding/weight-decoding"),
        Path("04_weight_decoding/C_controlled_small_experiments"),
        LARGE,
        Path("03_behavioral_algebra/behavioral-algebra"),
        Path(
            "04_weight_decoding/D_reproduced_medium_experiments/recurrent_parameter_generation"
        ),
        Path("03_behavioral_algebra/C_controlled_small_experiments"),
        Path("03_behavioral_algebra/E_empirical_large_experiments"),
        Path("tooling/harness"),
        TOOL,
    ):
        shutil.copytree(
            ROOT / folder,
            tmp_path / folder,
            ignore=shutil.ignore_patterns(
                "__pycache__",
                ".pytest_cache",
                ".ruff_cache",
                ".mypy_cache",
                "*.egg-info",
                "consistent_fidelity*",
                "behavioral_fidelity.py",
            ),
        )
    assert (tmp_path / BRIDGE / "results/heldout_paired_vectors.json").is_file()
    assert (tmp_path / RECOVERY / "SHA256SUMS_RECOVERY").is_file()
    assert not any(path.is_symlink() for path in tmp_path.rglob("*"))
    assert not (tmp_path / ".local_agent_state").exists()
    assert not (tmp_path / ".git").exists()
    assert not any(tmp_path.rglob(".mypy_cache"))


def invoke(
    tmp_path: Path, *args: str, isolated: bool = False
) -> subprocess.CompletedProcess[str]:
    cmd = [
        sys.executable,
        "-B",
        "-m",
        "tooling.prescale_readiness",
        "replay",
        "--verify",
    ]
    env = dict(
        os.environ,
        PYTHONPATH=str(tmp_path),
        OMP_NUM_THREADS="3",
        MKL_NUM_THREADS="3",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )

    if isolated:
        # Skip .pth files that activate editable packages in the developer environment.
        roots = set()
        for name in ("numpy", "torch", "scipy"):
            spec = importlib.util.find_spec(name)
            assert spec and spec.origin
            roots.add(str(Path(spec.origin).resolve().parents[1]))
        env["PYTHONPATH"] = os.pathsep.join(sorted(roots))
        cmd.insert(1, "-S")
    return subprocess.run(
        [*cmd, *args],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_absent_study_fails_verification(tmp_path: Path) -> None:
    from tooling.prescale_readiness.replay import behavioral_refinement, check

    copy_replay_tree(tmp_path)
    algebra = {"specialist_pareto_and_secant", "cross_family_llm_synthesis"}
    decoding = {
        "planted_resolution_tree",
        "query_pool_decoupling",
        "schedule_and_chunking_matrix",
        "recurrent_parameter_generation",
    }
    studies = behavioral_refinement(tmp_path)
    assert set(studies) == algebra | decoding
    summary = json.loads((tmp_path / TOOL / "offline_replay_summary.json").read_bytes())
    assert sum(summary["integrity"]["verified_entries"].values()) == 269
    for domain, names in (
        ("03_behavioral_algebra", algebra),
        ("04_weight_decoding", decoding),
    ):
        check(
            {k: studies[k] for k in names},
            {k: summary[domain][k] for k in names},
            domain,
        )
    assert algebra.isdisjoint(summary["04_weight_decoding"])

    for name in sorted(studies):
        (folder,) = tmp_path.glob(f"0[34]_*/*/{name}")
        removed = folder.rename(tmp_path / "removed")
        message = f"Missing required study: {name}"
        with pytest.raises(FileNotFoundError, match=message):
            behavioral_refinement(tmp_path)
        missing = invoke(tmp_path)
        assert missing.returncode != 0
        assert message in missing.stderr
        removed.rename(folder)


def test_replay_requires_complete_records_without_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tooling.prescale_readiness import replay

    studies = dict.fromkeys(replay.REQUIRED_STUDIES)
    monkeypatch.setattr(replay, "behavioral_refinement", lambda root: studies)
    monkeypatch.setattr(
        replay, "verify_files", lambda root: {"verified_entries": {"manifest": 268}}
    )
    with pytest.raises(ValueError, match="historical entries"):
        replay.run(tmp_path, verify=False)

    studies.pop("planted_resolution_tree")
    with pytest.raises(ValueError, match="required studies"):
        replay.run(tmp_path, verify=False)


def test_replay_without_checkout_or_local_state(tmp_path: Path) -> None:
    from tooling.prescale_readiness.replay import check

    copy_replay_tree(tmp_path)
    out = tmp_path / "report.json"
    completed = invoke(tmp_path, "--json-out", str(out), isolated=True)
    assert completed.returncode == 0, completed.stderr
    result = json.loads(out.read_bytes())

    check(result, json.loads(completed.stdout), "CLI output")
    saved = json.loads((tmp_path / TOOL / "offline_replay_summary.json").read_bytes())
    for folder in PAIRED:
        domain = folder.parts[0]
        check(result[domain][folder.name], saved[domain][folder.name], folder.name)
    assert result["fidelity"] == {"present": False}
    assert result["integrity"]["historical_versions"] == 14
    assert sum(result["integrity"]["verified_entries"].values()) == 269
    from tooling.prescale_readiness.replay import REQUIRED_STUDIES

    names = (
        set(REQUIRED_STUDIES) | {p.name for p, _ in FRONTIER} | {p.name for p in PAIRED}
    )
    names.update(path.name for path in HELD_OUT)
    names.update(path.name for path in PILOTS)
    assert len(names) == 41
    for path in PILOTS:
        assert result[path.parts[0]][path.name] == saved[path.parts[0]][path.name]
    assert FLOW.name in names
    assert "open_validation" not in result
    flow = result[FLOW.parts[0]][FLOW.name]["summary"]
    assert {key: row["bounds"]["S2"] for key, row in flow.items()} == {
        "edit/Attention+SwiGLU": 0,
        "edit/SSM": -36,
        "compile/Attention+SwiGLU": -12,
        "compile/SSM": -50,
        "compile/G_heldout_unseen": 0,
    }
    assert [k for k, v in flow.items() if v["tree_wins_counts"]] == [
        "compile/Attention+SwiGLU"
    ]
    assert not any(row["passed"] for row in flow.values())
    assert names <= {
        name
        for domain, data in result.items()
        if domain.startswith("0")
        for name in data
    }
    counts = [
        (17, 5),
        (31, 5),
        (36, 5),
        (15, 5),
        (95, 3),
        (21, 5),
        (16, 5),
        (26, 5),
        (25, 5),
    ]
    for (folder, _), (dev, scorer) in zip(FRONTIER, counts, strict=True):
        row = result[folder.parts[0]][folder.name]
        assert row["integrity"]["SHA256SUMS"]["entries"] == dev
        assert row["integrity"]["SHA256SUMS_STAGE2"]["entries"] == scorer
    probes = result["02_behavioral_fingerprinting"]
    assert probes["probe_saturation"]["full"]["grid"][-1]["mean_numerical_rank"] == 197
    profiles = probes["probe_relative_normalization_v3"]
    for cohort, n, dev in (("full", 35, 149), ("parent_deduplicated", 19, 92)):
        assert profiles[cohort]["reserved"] == n
        assert profiles[cohort]["development"] == dev
        assert len(profiles[cohort]["arms"]) == 9
        for row in profiles[cohort]["arms"].values():
            assert row["valid_target_rows"] == row["directional_valid_rows"] == n
            assert row["standardized_zscore_r2"] == pytest.approx(
                2 * row["row_cosine"] - 1
            )
    assert result["04_weight_decoding"]["scratch_decoder_selection"]["task_rows"] == 320
    assert len(result["04_weight_decoding"]["editing"]) == 5
    missing = invoke(tmp_path, "--require-fidelity-benchmark")
    assert missing.returncode and "Missing required fidelity" in missing.stderr
    bank = tmp_path / PROBES / "fixtures/b1_prompt_bank.json"
    bank.write_bytes(bank.read_bytes() + b" ")
    corrupt = invoke(tmp_path, "--repo-root", str(tmp_path))
    assert corrupt.returncode and bank.name in corrupt.stderr


def test_invalid_omission_flags_are_rejected() -> None:
    from tooling.prescale_readiness.replay import edit_metrics

    with pytest.raises(ValueError, match="strict LOEO"):
        edit_metrics(
            {"flips": [True], "omitted_hits": [True], "causal": [True]}, [True]
        )


def test_refinement_from_plain_records(tmp_path: Path) -> None:
    from tooling.prescale_readiness.replay import (
        CROSS_FAMILY,
        RECURRENT,
        REFINEMENT,
        SPECIALIST,
        behavioral_refinement,
        check,
    )

    for folder in (REFINEMENT, RECURRENT, SPECIALIST, CROSS_FAMILY):
        shutil.copytree(
            ROOT / folder,
            tmp_path / folder,
            ignore=shutil.ignore_patterns(
                "__pycache__", ".pytest_cache", ".ruff_cache", "*.pt"
            ),
        )
    expected = json.loads((ROOT / TOOL / "offline_replay_summary.json").read_bytes())
    result = behavioral_refinement(tmp_path)
    assert len(result) == 6
    expected_studies = {
        name: expected["04_weight_decoding"][name]
        for name in (
            "planted_resolution_tree",
            "query_pool_decoupling",
            "schedule_and_chunking_matrix",
            "recurrent_parameter_generation",
        )
    } | {
        k: expected["03_behavioral_algebra"][k]
        for k in (SPECIALIST.name, CROSS_FAMILY.name)
    }
    check(result, expected_studies, "behavioral refinement")
    synthesis = result["cross_family_llm_synthesis"]
    assert synthesis["integrity"]["SHA256SUMS"]["entries"] == 22
    assert synthesis["integrity"]["SHA256SUMS_STAGE2"]["entries"] == 10
    contrasts = synthesis["contrasts"]
    assert contrasts["A"]["mean"] == -4 / 192
    assert contrasts["B"]["mean"] == 1 / 192
    assert contrasts["B"]["collateral_ppl_ratio"] <= 1.01
    assert contrasts["C"]["paired_95"][0] > 0
    assert contrasts["C"]["family_adjusted"][0] < 0
    assert not any(row["passes"] for row in contrasts.values())
    tree = result["planted_resolution_tree"]
    assert tree["interaction"] == pytest.approx(-0.00333390036)
    assert tree["swap_minus_intact"]["dual_state"] > 0.74
    assert result["query_pool_decoupling"]["primary"]["mean"] == pytest.approx(
        0.00929481164
    )
    specialist = result["specialist_pareto_and_secant"]
    assert (
        sum(row["dual_k8"]["regressions"] for row in specialist["cohorts"].values())
        == 16
    )
    assert specialist["gamma_2"]["compiled"]["raw_minus_temperature"][
        1
    ] == pytest.approx(0.646491, abs=1e-6)
    matrix = result["schedule_and_chunking_matrix"]
    assert matrix["improved"] == 16
    assert matrix["primary"]["difference"] == pytest.approx(-0.0200320, abs=1e-7)
    assert matrix["primary"]["interval"] == pytest.approx(
        [-0.0222693, -0.0178800], abs=1e-7
    )
    assert list(matrix["spectral_mse"]) == [
        "cyclic_backfitting",
        "joint_residual_flow",
        "one_shot_parallel",
    ]
    recurrent = result["recurrent_parameter_generation"]
    assert recurrent["images"] == 10000
    assert recurrent["positive_tasks"] == 8
    assert recurrent["primary"]["mean"] == pytest.approx(0.450758)
    assert recurrent["primary"]["descriptive_95"] == pytest.approx([0.414482, 0.492653])
    for study, size in ((matrix, 21), (recurrent, 28)):
        assert study["integrity"]["SHA256SUMS"]["entries"] == size
        assert study["integrity"]["SHA256SUMS_STAGE2"]["entries"] == 8
    for regime, expected_kl in (
        ("canonical_aligned", 0.177657),
        ("hidden_permuted", 0.177657),
        ("cross_architecture", 0.326593),
    ):
        scores = recurrent["original_kl"][regime]
        assert scores["one_step_ridge_panel"] == pytest.approx(expected_kl, abs=1e-6)
        assert scores["closed_loop_ridge_refiner/2"] < scores["probe_sgd_steps/128"]
        assert scores["closed_loop_ridge_plus_dual/2"] < scores["probe_sgd_steps/128"]


@pytest.mark.parametrize("matrix", [True, False])
def test_replay_rejects_replaced_stage_files(tmp_path: Path, matrix: bool) -> None:
    from tooling.prescale_readiness.replay import MATRIX, RECURRENT, staged_records

    path = MATRIX if matrix else RECURRENT
    shutil.copytree(
        ROOT / path.parents[1],
        tmp_path / path.parents[1],
        ignore=shutil.ignore_patterns(
            "*.pt",
            "__pycache__",
            ".lake",
            "B_theory",
            "human-media",
            "A_related_works",
            "E_empirical_large_experiments",
        ),
    )
    folder = tmp_path / path
    scorer = folder / "stage2_scorer"
    results = (scorer if matrix else folder) / "results"
    for file in (
        folder / "README.md",
        scorer / "evaluate_heldout.py",
        results / "unseal_start_receipt.json",
        results / "heldout_summary.json",
        scorer / "SHA256SUMS_STAGE2",
    ):
        original = file.read_bytes()
        file.write_bytes(original + b" ")
        with pytest.raises(
            ValueError,
            match=file.name if file.name != "evaluate_heldout.py" else "scorer",
        ):
            staged_records(folder)
        file.write_bytes(original)


def test_schedule_rejects_altered_pairs_and_selection() -> None:
    from tooling.prescale_readiness.replay import (
        MATRIX,
        schedule_contrasts,
        staged_records,
    )

    frozen, held, _ = staged_records(ROOT / MATRIX)
    row = next(
        r
        for r in held["rows"]
        if r["regime"] == "A"
        and r["chunking"] == "parallel_width_atoms"
        and r["schedule"] == "cyclic_backfitting"
    )
    original = row["heldout_target_mse"]
    row["heldout_target_mse"] += 0.01
    with pytest.raises(ValueError, match="width contrast"):
        schedule_contrasts(frozen, held)
    row["heldout_target_mse"] = original
    held["e1_candidates"].reverse()
    with pytest.raises(ValueError, match="validation selection"):
        schedule_contrasts(frozen, held)


@pytest.mark.parametrize(
    "arm",
    [
        "rpg_diffusion_behavioral_kl",
        "rpg_diffusion_noise_mse",
        "closed_loop_ridge_refiner/2",
        "one_step_ridge_panel",
        "probe_sgd_steps/128",
    ],
)
def test_recurrent_rejects_altered_draws(arm: str) -> None:
    from tooling.prescale_readiness.replay import (
        RECURRENT,
        recurrent_contrasts,
        staged_records,
    )

    frozen, held, _ = staged_records(ROOT / RECURRENT)
    arms = held["regimes"]["canonical_aligned"]["original"]["arms"]
    arms[arm]["metrics"]["all_10000_kl"]["draw_task"][0][0] += 0.01
    with pytest.raises(ValueError, match=arm):
        recurrent_contrasts(frozen, held)


@pytest.mark.parametrize(
    "study",
    [
        "planted_resolution_tree",
        "query_pool_decoupling",
        "specialist_pareto_and_secant",
    ],
)
def test_refinement_rejects_rebound_receipts(tmp_path: Path, study: str) -> None:
    from tooling.prescale_readiness.replay import (
        REFINEMENT,
        SPECIALIST,
        digest,
        refinement_records,
    )

    folder = tmp_path / study
    shutil.copytree(
        ROOT / (SPECIALIST if study == SPECIALIST.name else REFINEMENT / study), folder
    )
    receipt = folder / "results/unseal_start_receipt.json"
    pin = digest(receipt)
    data = json.loads(receipt.read_bytes())
    key = next(k for k in data if k.endswith("sha256"))
    data[key] = "0" * 64
    receipt.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=receipt.name):
        refinement_records(folder)
    checksums = folder / "SHA256SUMS"
    checksums.write_text(checksums.read_text().replace(pin, digest(receipt)))
    with pytest.raises(ValueError, match="start receipt"):
        refinement_records(folder)


def test_refinement_rejects_inconsistent_observations() -> None:
    from tooling.prescale_readiness.replay import (
        REFINEMENT,
        SPECIALIST,
        planted_interaction,
        query_contrasts,
        refinement_records,
        specialist_contrasts,
    )

    frozen, held = refinement_records(ROOT / REFINEMENT / "planted_resolution_tree")
    held["conditioning"]["mse"]["weight_only"]["teacher_values"][0][1] += 0.01
    with pytest.raises(ValueError, match="interaction"):
        planted_interaction(frozen, held)
    frozen, held = refinement_records(ROOT / REFINEMENT / "query_pool_decoupling")
    held["report"]["part_a"]["panel256_fit256"]["dual_8"]["tasks"][0][3] += 0.01
    with pytest.raises(ValueError, match="panel256_fit256"):
        query_contrasts(frozen, held)
    frozen, held = refinement_records(ROOT / SPECIALIST)
    held["A"]["73"]["rows"]["dual_k8"]["regret"][0] += 0.01
    with pytest.raises(ValueError, match="home regret"):
        specialist_contrasts(frozen, held)


def test_cross_family_receipts(tmp_path: Path) -> None:
    from tooling.prescale_readiness.replay import CROSS_FAMILY, cross_family_records

    folder = tmp_path / CROSS_FAMILY.name
    shutil.copytree(
        ROOT / CROSS_FAMILY, folder, ignore=shutil.ignore_patterns(".*", "__pycache__")
    )
    sources = (
        ("freeze.py", "stage2_scorer/evaluate_heldout.py")
        if folder in (LOAD, TRANSFER)
        else ("SHA256SUMS", "stage2_scorer/SHA256SUMS_STAGE2")
    )
    for name in (
        *sources,
        "stage2_scorer/evaluate_heldout.py",
        "stage2_scorer/scorer_binding.json",
        "results/dev_freeze_manifest.json",
        "results/heldout_summary.json",
        "results/heldout.md",
        "benchmark.py",
    ):
        path = folder / name
        original = path.read_bytes()
        path.write_bytes(original + b" ")
        with pytest.raises(ValueError, match="Mismatch"):
            cross_family_records(folder)
        path.write_bytes(original)
    receipt = folder / "results/unseal_start_receipt.json"
    start = json.loads(receipt.read_bytes())
    for field in ("scorer_sha256", "binding_sha256", "manifest_sha256"):
        receipt.write_text(json.dumps({**start, field: "0" * 64}))
        with pytest.raises(ValueError, match="start receipt"):
            cross_family_records(folder)


@pytest.mark.parametrize("track", ["A", "B", "C"])
def test_cross_family_rejects_changed_pairs_and_intervals(track: str) -> None:
    from tooling.prescale_readiness.replay import (
        CROSS_FAMILY,
        cross_family_contrasts,
        cross_family_records,
    )

    held, _ = cross_family_records(ROOT / CROSS_FAMILY)
    row = held["contrasts"][track]
    for field in (
        "left_per_item",
        "right_per_item",
        "diff_per_item",
        "paired_95",
        "family_adjusted",
    ):
        original = row[field][0]
        row[field][0] += 0.01
        with pytest.raises(ValueError, match=track):
            cross_family_contrasts(held)
        row[field][0] = original
    row["passes"] = True
    with pytest.raises(ValueError, match=track):
        cross_family_contrasts(held)


def test_cross_family_loss_order_and_anchor_gate() -> None:
    from tooling.prescale_readiness.replay import (
        CROSS_FAMILY,
        cross_family_contrasts,
        cross_family_records,
    )

    held, _ = cross_family_records(ROOT / CROSS_FAMILY)
    receiver = held["receivers"]["small_combined_spectral_cyclic_backfitting"]["8"]
    receiver["ppl_ratio"] = 1.02
    with pytest.raises(ValueError, match="anchor gate"):
        cross_family_contrasts(held)
    held, _ = cross_family_records(ROOT / CROSS_FAMILY)
    scale = held["scale_kl"]["large"]
    scale["large"], scale["large_temperature"] = (
        scale["large_temperature"],
        scale["large"],
    )
    with pytest.raises(ValueError, match="C left mean"):
        cross_family_contrasts(held)


def test_historical_release_pins_are_independent_of_installation() -> None:
    from tooling.prescale_readiness.replay import PACKAGE_RELEASES, refinement_modules

    for version, pins in PACKAGE_RELEASES.items():
        frozen = {"config": {"package": "behavioral-refinement==" + version}}
        assert refinement_modules(frozen) == pins
    assert len(PACKAGE_RELEASES["0.2.0"]) == 10
    with pytest.raises(ValueError, match="inconsistent"):
        refinement_modules(
            {"config": {"package": "0.1.1"}, "protocol": {"package": "0.2.0"}}
        )
    with pytest.raises(ValueError, match="Unknown"):
        refinement_modules({"config": {"package": "0.3.0"}})


def test_blas_variants_only_change_pinned_gram_designs() -> None:
    from tooling.prescale_readiness.replay import GRAM_256, X86_DESIGNS, native_designs

    models = {key: {"design_sha256": key} for key in [*X86_DESIGNS, "unknown"]}
    fit = {"models": models}
    for key, row in native_designs(fit, gram_256=True)["models"].items():
        native = X86_DESIGNS.get(key, key)
        assert row["design_sha256"] == GRAM_256.get(native, native)
        assert models[key]["design_sha256"] == key


FRONTIER = [
    (
        Path(
            "04_weight_decoding/C_controlled_small_experiments/coscaling_and_symmetry_stress_matrix"
        ),
        "results/heldout/paired_components.json",
    ),
    (
        Path(
            "03_behavioral_algebra/E_empirical_large_experiments/label_free_lcb_and_post_emergence_flow"
        ),
        "results/heldout_summary.json",
    ),
    (
        Path(
            "02_behavioral_fingerprinting/E_empirical_large_experiments/cross_tokenizer_dense_observables"
        ),
        "results/heldout_receipt.json",
    ),
    (
        Path(
            "04_weight_decoding/E_empirical_large_experiments/zero_base_probe_scaling_law"
        ),
        "results/confirmation.json",
    ),
    (
        Path(
            "04_weight_decoding/E_empirical_large_experiments/coupled_multilayer_gsvd_decoding"
        ),
        "results/heldout.json",
    ),
    (
        Path(
            "04_weight_decoding/E_empirical_large_experiments/routed_block_growth_and_subspace_beam"
        ),
        "results/heldout_paired_vectors.json",
    ),
    (
        Path(
            "04_weight_decoding/E_empirical_large_experiments/cross_paradigm_ssm_transformer_and_recursion"
        ),
        "results/heldout_paired_vectors.json",
    ),
    (
        Path(
            "03_behavioral_algebra/E_empirical_large_experiments/compact_anchor_and_verifier_purification"
        ),
        "results/heldout_paired_orbits.json",
    ),
    (BRIDGE, "results/heldout_paired_vectors.json"),
]


@pytest.fixture(scope="module")
def frontier_tree(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("plain")
    copy_replay_tree(root)
    return root


@pytest.mark.parametrize("folder", [path for path, _ in FRONTIER])
def test_frontier_requires_study(frontier_tree: Path, folder: Path) -> None:
    from tooling.prescale_readiness.frontier import verify_study

    study = frontier_tree / folder
    removed = study.rename(frontier_tree / "removed")
    try:
        with pytest.raises(
            FileNotFoundError, match=f"Missing required study: {folder.name}"
        ):
            verify_study(frontier_tree, folder)
    finally:
        removed.rename(study)


@pytest.mark.parametrize(
    ("folder", "payload"),
    [
        *FRONTIER,
        (BRIDGE, "results/heldout_recovery_receipt.json"),
        (BRIDGE, "results/heldout_summary.json"),
        (BRIDGE, "results/heldout_report.md"),
        (BRIDGE, "results/dev_freeze_manifest.json"),
        (BRIDGE, "../bridge_stage2_function_runner/recovery_binding.json"),
        (BRIDGE, "../bridge_stage2_function_runner/SHA256SUMS_RECOVERY"),
        (BRIDGE, "../bridge_stage2_function_runner/run_recovery.py"),
    ],
)
def test_frontier_rejects_missing_or_changed_payload(
    frontier_tree: Path, folder: Path, payload: str
) -> None:
    from tooling.prescale_readiness.frontier import verify_study

    file = frontier_tree / folder / payload
    original = file.read_bytes()
    try:
        file.unlink()
        with pytest.raises(FileNotFoundError, match=file.name):
            verify_study(frontier_tree, folder)
        file.write_bytes(original + b" ")
        with pytest.raises(ValueError, match=file.name):
            verify_study(frontier_tree, folder)
    finally:
        file.write_bytes(original)


def test_bridge_rejects_rebound_vectors(frontier_tree: Path) -> None:
    from tooling.prescale_readiness.frontier import MANIFEST, bridge_pairs
    from tooling.prescale_readiness.replay import digest, read

    folder = frontier_tree / BRIDGE
    vectors = folder / "results/heldout_paired_vectors.json"
    summary = folder / "results/heldout_summary.json"
    original, published = vectors.read_bytes(), summary.read_bytes()
    try:
        rows = json.loads(original)
        rows[0]["router"] = 1 - rows[0]["router"]
        vectors.write_text(json.dumps(rows))
        summary.write_text(
            json.dumps({**json.loads(published), "vectors": digest(vectors)})
        )
        with pytest.raises(ValueError, match="bridge summary.results.A.gain"):
            bridge_pairs(folder, read(folder / MANIFEST))
    finally:
        vectors.write_bytes(original)
        summary.write_bytes(published)


@pytest.mark.parametrize(
    "field",
    [
        "original_scorer_binding_sha256",
        "recovery_binding_sha256",
        "heldout_paired_vectors.json",
        "heldout_summary.json",
    ],
)
def test_bridge_checks_recovery_links(frontier_tree: Path, field: str) -> None:
    from tooling.prescale_readiness.replay import bridge_recovery

    folder = frontier_tree / BRIDGE
    receipt = folder / "results/heldout_recovery_receipt.json"
    original = receipt.read_bytes()
    try:
        data = json.loads(original)
        links = data["output_sha256"] if field.endswith(".json") else data
        links[field] = "0" * 64
        receipt.write_text(json.dumps(data))
        with pytest.raises(ValueError, match=f"recovery receipt .*{field}"):
            bridge_recovery(folder, frontier_tree / RECOVERY)
    finally:
        receipt.write_bytes(original)


def test_gsvd_requires_original_package_metadata(frontier_tree: Path) -> None:
    from tooling.prescale_readiness._frontier_pins import GSVD
    from tooling.prescale_readiness.frontier import verify_study

    file = frontier_tree / TOOL / "fixtures/weight-decoding-0.7.0/pyproject.toml"
    original = file.read_bytes()
    try:
        file.write_bytes(
            (
                frontier_tree / "04_weight_decoding/weight-decoding/pyproject.toml"
            ).read_bytes()
        )
        with pytest.raises(ValueError, match="pyproject.toml"):
            verify_study(frontier_tree, GSVD)
    finally:
        file.write_bytes(original)


def test_bridge_pair_replay_on_synthetic_families(tmp_path: Path) -> None:
    """Use only the public ordering and synthetic outcomes, without a claim."""
    from tooling.prescale_readiness._frontier_pins import BRIDGE
    from tooling.prescale_readiness.frontier import BINDING, MANIFEST, bridge_pairs
    from tooling.prescale_readiness.replay import digest, read

    frozen = read(ROOT / BRIDGE / MANIFEST)
    (tmp_path / BINDING.parent).mkdir()
    for name in (BINDING, Path("paired.py")):
        shutil.copyfile(ROOT / BRIDGE / name, tmp_path / name)
    results = tmp_path / "results"
    results.mkdir()
    file = results / "heldout_paired_vectors.json"
    rows = [
        {
            "id": key,
            "cluster": cluster,
            "donors": [0] * 11,
            "router": 1,
            "merged": 0,
            "kl": [1, 2, 3],
            "nll": [3, 2, 1],
        }
        for key, cluster in frozen["order"]
    ]
    file.write_text(json.dumps(rows))
    scores: dict[str, Any] = {"draws": 10000, "tail": 0.025 / 3, "seed": 513071}
    for key, value in (("A", 1.0), ("B", 0.0), ("C", 1.0), ("nll_descriptive", -2.0)):
        scores[key] = {"gain": value, "lower": value, "upper": value}
        if key != "nll_descriptive":
            scores[key]["passes"] = value > 0
    summary = {
        "binding": digest(tmp_path / BINDING),
        "vectors": digest(file),
        "count": 375,
        "results": scores,
    }
    (results / "heldout_summary.json").write_text(json.dumps(summary))
    from tooling.prescale_readiness.replay import check

    check(bridge_pairs(tmp_path, frozen), summary, "synthetic bridge")
    file.write_text(json.dumps(rows[::-1]))
    with pytest.raises(ValueError, match="reordered"):
        bridge_pairs(tmp_path, frozen)


def test_frontier_decisions(frontier_tree: Path) -> None:
    from tooling.prescale_readiness._frontier_pins import (
        COSCALING,
        GROWTH,
        GSVD,
        LEXICON,
        PURIFICATION,
        RECURSION,
        ROUTING,
        SCALING,
    )
    from tooling.prescale_readiness.frontier import frontier_studies

    studies = frontier_studies(frontier_tree)
    bridge = studies[BRIDGE]
    assert bridge["integrity"]["SHA256SUMS_RECOVERY"]["entries"] == 5
    assert bridge["count"] == 375
    assert bridge["families"] == 10 and bridge["multiplicity_patterns"] == 243
    scores = bridge["results"]
    assert (scores["draws"], scores["seed"], scores["tail"]) == (
        10000,
        513071,
        0.025 / 3,
    )
    for key, gain, low, high in (
        ("A", 0.01866667, -0.01931342, 0.03783784),
        ("B", -0.05866667, -0.13794595, -0.01887530),
        ("C", -0.035186761, -0.065321634, -0.004646614),
    ):
        row = scores[key]
        assert not row["passes"]
        assert (row["gain"], row["lower"], row["upper"]) == pytest.approx(
            (gain, low, high), abs=5e-9
        )
    allocated = studies[COSCALING]["contrasts"]
    assert allocated["A"]["mean"] == pytest.approx(-0.0155140283)
    assert allocated["A"]["passes"] and not allocated["B"]["passes"]
    assert studies[COSCALING]["integrity"]["heldout"]["entries"] == 7
    assert studies[ROUTING]["correct"] == [213, 197]
    assert studies[ROUTING]["contrasts"]["B"]["effect"] == pytest.approx(-0.00080281397)
    lexical = studies[LEXICON]["primary"]
    assert lexical["interval"] == [-0.0078125, 0.09765625] and not lexical["positive"]
    law = studies[SCALING]
    assert law["cells"] == 60 and law["ordered_resamples"] == 256
    assert law["primary"]["r2"] == pytest.approx(0.707341781)
    assert all(row["r2"] < 0 for row in law["by_mode"].values())
    assert studies[GSVD]["sources"] == 104
    assert studies[GSVD]["contrasts"]["A"]["difference"] == 0.171875
    growth = studies[GROWTH]["contrasts"]
    assert growth["A_routed_minus_merged_accuracy"]["passes"]
    assert growth["B_greedy_minus_beam_kl"]["passes"]
    assert growth["smol_routed_minus_gsvd_accuracy"]["survives_matching"]
    assert not growth["qwen_routed_minus_gsvd_accuracy"]["survives_matching"]
    assert not any(row["passes"] for row in studies[RECURSION]["contrasts"].values())
    orbits = studies[PURIFICATION]["contrasts"]
    assert orbits["C"]["lower"] == 0
    assert not any(orbits[key]["passes"] for key in ("A", "B", "C"))


def test_summary_checks_only_tolerate_float_rounding() -> None:
    from tooling.prescale_readiness.replay import check

    check(-0.02730287162120675, -0.027302871621206752, "upper")
    for actual, expected in (
        (True, 1),
        (0, False),
        (1.0, 1),
        (1, 1.0),
        (math.nan, 0.0),
    ):
        with pytest.raises(ValueError, match="Mismatch"):
            check(actual, expected, "summary")


@pytest.mark.parametrize("folder", PAIRED)
def test_cli_requires_paired_evidence(frontier_tree: Path, folder: Path) -> None:
    results = frontier_tree / folder / "results"
    summary = results / "heldout_summary.json"
    removed = summary.rename(results / "removed")
    try:
        missing = invoke(frontier_tree)
        assert missing.returncode and summary.name in missing.stderr
    finally:
        removed.rename(summary)
    vectors = results / "heldout_paired_vectors.json"
    original = vectors.read_bytes()
    try:
        pairs = json.loads(original)
        if isinstance(pairs, list):
            pairs[0], pairs[1] = pairs[1], pairs[0]
        elif folder in CONFIRMATIONS:
            pairs["altered"] = True
        elif folder == SYNTHESIS:
            pairs["adjusted"]["cost"][0][0] += 0.01
        elif folder == EXPANSION:
            pairs["correct"]["wide"][0] ^= 1
        elif folder == LOAD:
            pairs["pairs"][0]["A"] += 0.01
        elif "kl" in pairs:
            pairs["kl"][0] += 0.01
        else:
            pairs["arms"]["widening"][0][0] ^= 1
        vectors.write_text(json.dumps(pairs))
        altered = invoke(frontier_tree)
        assert altered.returncode and vectors.name in altered.stderr
    finally:
        vectors.write_bytes(original)


@pytest.fixture
def load_scorer(frontier_tree: Path) -> Iterator[ModuleType]:
    from tooling.prescale_readiness.paired import verify_records
    from tooling.prescale_readiness.replay import study_imports

    verify_records(frontier_tree, LOAD)
    with study_imports(frontier_tree / LOAD):
        yield import_module("score_frozen")


def test_load_replays_with_pinned_coefficients(
    load_scorer: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tooling.prescale_readiness.paired import _reconstruct_load
    from tooling.prescale_readiness.replay import read

    saved = read(load_scorer.RESULTS / "development.json")
    development, artifacts = load_scorer.development, load_scorer.artifacts

    def perturbed(data: dict[str, Any]) -> dict[str, Any]:
        result: dict[str, Any] = development(data)
        beta = result["models"]["combined"]["beta"]
        beta[0] += 3.2e-15
        beta[1] += 5e-13
        return result

    def reconstruct(rows: list[Any], meta: dict[str, Any], ref: str) -> dict[str, str]:
        assert meta["models"] == saved["models"]
        outputs: dict[str, str] = artifacts(rows, meta, ref)
        return outputs

    monkeypatch.setattr(load_scorer, "development", perturbed)
    monkeypatch.setattr(load_scorer, "artifacts", reconstruct)
    assert _reconstruct_load(load_scorer.ROOT, load_scorer) == saved["models"]


@pytest.mark.parametrize("delta", [2e-12, math.nan, math.inf, -math.inf])
def test_load_rejects_calibration_drift(
    load_scorer: ModuleType, monkeypatch: pytest.MonkeyPatch, delta: float
) -> None:
    from tooling.prescale_readiness.paired import _reconstruct_load

    development = load_scorer.development

    def perturbed(data: dict[str, Any]) -> dict[str, Any]:
        result: dict[str, Any] = development(data)
        result["models"]["combined"]["beta"][0] += delta
        return result

    monkeypatch.setattr(load_scorer, "development", perturbed)
    with pytest.raises(ValueError, match="selection drift.*combined.beta"):
        _reconstruct_load(load_scorer.ROOT, load_scorer)


@pytest.mark.parametrize("field", ["key", "penalty"])
def test_load_rejects_selection_drift(
    load_scorer: ModuleType, monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    from tooling.prescale_readiness.paired import _reconstruct_load

    development = load_scorer.development

    def perturbed(data: dict[str, Any]) -> dict[str, Any]:
        result: dict[str, Any] = development(data)
        model = result["models"]["sae"].copy()
        model[field] = "topk-4-x8" if field == "key" else model["penalty"] + 5e-13
        result["models"]["sae"] = model
        return result

    monkeypatch.setattr(load_scorer, "development", perturbed)
    with pytest.raises(ValueError, match=f"selection drift.*sae.{field}"):
        _reconstruct_load(load_scorer.ROOT, load_scorer)


def test_load_portable_replay(
    frontier_tree: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tooling.prescale_readiness import paired
    from tooling.prescale_readiness.replay import read

    monkeypatch.setattr("platform.machine", lambda: "arm64")
    pins = paired.verify_records(frontier_tree, LOAD)
    result = paired.replay_pairs(frontier_tree / LOAD, LOAD)
    saved = read(frontier_tree / TOOL / "offline_replay_summary.json")
    assert {"integrity": pins, **result} == saved[LOAD.parts[0]][LOAD.name]
    assert list(result["combined"]) == ["auc", "drift", "all", "overcomplete"]
    extra = frontier_tree / LOAD / "results/heldout_extra.json"
    try:
        extra.touch()
        with pytest.raises(ValueError, match="load output inventory"):
            paired.verify_records(frontier_tree, LOAD)
    finally:
        extra.unlink(missing_ok=True)


def test_paired_decisions() -> None:
    from tooling.prescale_readiness.paired import paired_studies
    from tooling.prescale_readiness.replay import check

    studies = paired_studies(ROOT)
    assert set(studies) == set(PAIRED)
    assert studies[PRECISION]["r2_log2"] == pytest.approx(0.9962, abs=0.0001)
    assert all(studies[CONSENSUS][k]["passed"] for k in "ABC")
    assert studies[CONSENSUS]["C"]["Quotient-HNSW"]["matches"] == 9927
    assert all(
        not v["passes"] and not v["frozen_passes"]
        for v in studies[TRUST]["decisions"].values()
    )
    assert studies[PINNING]["arms"]["A_512"]["strict_row_preferences"] == 21
    assert studies[PINNING]["arms"]["Prior"]["strict_row_preferences"] == 2
    obs = studies[OBSERVABILITY]
    assert not any(obs[f"gate{i}"]["pass"] for i in range(1, 5))
    assert obs["sensitivity"]["pooled"] == {
        "hits": 20,
        "strict": 4,
        "gap_units": 2092123032,
        "tail": 18048,
        "permutations": 24**8,
    }
    assert obs["sensitivity"]["mean"]["strict"] == 3
    boundary, polish, growth, nonlinear, fusion, bakeoff = (
        studies[k] for k in PAIRED[:6]
    )
    sizes = [(11, 5), (14, 5), (15, 5), (15, 5), (21, 4), (25, 3), (28, 3), (24, 4)]
    for path, counts in zip(PAIRED[:8], sizes, strict=True):
        pins = studies[path]["integrity"]
        assert (
            pins["SHA256SUMS"]["entries"],
            pins["SHA256SUMS_STAGE2"]["entries"],
        ) == counts
    assert studies[LOAD]["integrity"]["manifest_entries"] == 17
    assert studies[TRANSFER]["integrity"]["manifest_entries"] == 21
    load, transfer = studies[LOAD], studies[TRANSFER]
    assert (load["teachers"], load["clusters"]) == (40, 8)
    check([load["contrasts"][k]["passes"] for k in "ABC"], [True, True, False], "load")
    check(load["contrasts"]["A"]["bound"], -1.0101530075, "load error")
    check(load["contrasts"]["B"]["bound"], -1.8641726563, "load drift")
    assert load["jac"]["all"]["r2"] > load["combined"]["all"]["r2"]
    assert (transfer["items"], transfer["families"]) == (576, 48)
    assert not any(transfer["positive"].values())
    check(
        transfer["gains"],
        {
            "forecast": -0.000923314442,
            "denoise": -0.000411744628,
            "consensus": -0.029513888889,
        },
        "transfer",
    )
    synthesis = studies[SYNTHESIS]
    assert synthesis["gates"] == [True, False, False, False]
    assert synthesis["row_minima"] == [2] * 5
    check(synthesis["assignment"]["p"], 31 / 120, "assignment")
    assert synthesis["scaling_penalty"] == 10
    expansion = studies[EXPANSION]
    assert expansion["integrity"]["SHA256SUMS_RECOVERY"]["entries"] == 11
    assert (
        expansion["integrity"]["recovery"]["receipt_sha256"]
        == "64e6607fd136a1ae737ab378dc576d63ecb8ee6a4f8696ce713cca7b55d659f6"
    )
    assert expansion["items"] == 1200 and expansion["selected"] == "wide"
    assert expansion["accuracy"]["repack"]["both"] == 108
    assert expansion["rescue"] == 3
    contrasts = expansion["contrasts"]
    assert len(contrasts) == 5 and not any(c["passes"] for c in contrasts.values())
    for key, lower in (("A", -0.060833333333), ("C", -0.0475)):
        assert not contrasts[key]["robust_pass"]
        check(contrasts[key]["paired_supplement"]["lower"], lower, key)
    assert boundary["wins"] == [32, 32, 32]
    assert boundary["contrasts"]["A_met"] and boundary["contrasts"]["B_met"]
    check(polish["contrasts"]["A"]["upper"], -0.027302871621206752, "polish")
    assert polish["wins"] == 32 and polish["update_ms"] < 50
    for row, decisions in (
        (polish, [True, True]),
        (growth, [False, True, False]),
        (fusion, [True, False, True]),
    ):
        check([v["passes"] for v in row["contrasts"].values()], decisions, "decisions")
    assert nonlinear["swaps"] == 65536
    assert nonlinear["contrasts"]["exact_swap_p"] == 1 / 65536
    assert all(nonlinear["contrasts"][key]["supported"] for key in "ABC")
    assert fusion["items"] == 864
    assert bakeoff["same_base"]["wins"] == bakeoff["same_base"]["comparisons"] == 70
    assert bakeoff["same_base"]["minimum_gap"] == pytest.approx(0.00502778, abs=5e-9)
    assert bakeoff["assignment"]["correct"] == 16 and bakeoff["assignment"]["unique"]
    assert bakeoff["p"] == 1 / math.factorial(16)
    check(bakeoff["mean_interval"], [-0.0594486898, -0.0546366051], "mean")


@pytest.mark.parametrize(
    "fixture",
    [
        "behavioral-fingerprinting-0.5.0/pyproject.toml",
        "behavioral-algebra-0.3.0/pyproject.toml",
        "behavioral-algebra-0.3.0/CHANGELOG.md",
    ],
)
def test_release_metadata_is_pinned(frontier_tree: Path, fixture: str) -> None:
    from tooling.prescale_readiness._frontier_pins import LEXICON, ROUTING
    from tooling.prescale_readiness.frontier import verify_study

    file = frontier_tree / TOOL / "fixtures" / fixture
    study = LEXICON if "fingerprinting" in fixture else ROUTING
    original = file.read_bytes()
    try:
        file.write_bytes(original + b" ")
        with pytest.raises(ValueError, match=file.name):
            verify_study(frontier_tree, study)
    finally:
        file.write_bytes(original)


@pytest.mark.parametrize("folder", PAIRED)
def test_paired_rejects_changed_links(frontier_tree: Path, folder: Path) -> None:
    from tooling.prescale_readiness.paired import verify_records

    sources = (
        ("freeze.py", "stage2_scorer/evaluate_heldout.py")
        if folder in (LOAD, TRANSFER)
        else ("SHA256SUMS", "stage2_scorer/SHA256SUMS_STAGE2")
    )
    for name in (
        *sources,
        "results/dev_freeze_manifest.json",
        "stage2_scorer/scorer_binding.json",
        "results/heldout_receipt.json",
        "results/heldout_report.md",
    ):
        file = frontier_tree / folder / name
        original = file.read_bytes()
        try:
            file.write_bytes(original + b" ")
            with pytest.raises(ValueError, match=file.name):
                verify_records(frontier_tree, folder)
        finally:
            file.write_bytes(original)


@pytest.mark.parametrize("folder", PAIRED)
def test_missing_paired_study(frontier_tree: Path, folder: Path) -> None:
    from tooling.prescale_readiness.paired import verify_records

    study = frontier_tree / folder
    removed = study.rename(frontier_tree / "removed")
    try:
        with pytest.raises(FileNotFoundError, match=folder.name):
            verify_records(frontier_tree, folder)
    finally:
        removed.rename(study)


@pytest.mark.parametrize(
    ("folder", "name"),
    [
        *(
            (EXPANSION, "results/heldout_" + name)
            for name in (
                "paired_vectors.json",
                "receipt.json",
                "report.md",
                "summary.json",
            )
        ),
        (EXPANSION_RUNNER, "results/heldout_recovery_receipt.json"),
        (EXPANSION_RUNNER, "recovery_binding.json"),
        (EXPANSION_RUNNER, "SHA256SUMS_RECOVERY"),
        (EXPANSION_RUNNER, "verify_recovery.py"),
    ],
)
def test_expansion_requires_both_records(
    frontier_tree: Path, folder: Path, name: str
) -> None:
    from tooling.prescale_readiness.paired import verify_records

    file = frontier_tree / folder / name
    original = file.read_bytes()
    try:
        file.unlink()
        with pytest.raises(FileNotFoundError, match=file.name):
            verify_records(frontier_tree, EXPANSION)
        file.write_bytes(original + b" ")
        with pytest.raises(ValueError, match=file.name):
            verify_records(frontier_tree, EXPANSION)
    finally:
        file.write_bytes(original)


def test_reconstructed_package_count(tmp_path: Path) -> None:
    from tooling.prescale_readiness.legacy_layout import PACKAGES, materialize

    materialize(ROOT, tmp_path)
    assert (
        sum(
            p.is_file()
            for package in PACKAGES[1:]
            for p in (tmp_path / package).rglob("*")
        )
        == 81
    )


@pytest.mark.parametrize(
    "release",
    [
        "behavioral-fingerprinting-0.6.0",
        "behavioral-algebra-0.4.0",
        "weight-decoding-0.8.0",
    ],
)
def test_release_tree_requires_frozen_metadata(
    frontier_tree: Path, release: str
) -> None:
    from tooling.prescale_readiness.releases import release_tree

    file = frontier_tree / TOOL / "fixtures" / release / "pyproject.toml"
    original = file.read_bytes()
    try:
        file.write_bytes(original + b" ")
        with (
            pytest.raises(ValueError, match="pyproject.toml"),
            release_tree(frontier_tree),
        ):
            pytest.fail("Accepted altered metadata")
    finally:
        file.write_bytes(original)


@pytest.mark.parametrize("path", HELD_OUT, ids=lambda p: p.name)
def test_comparison_rejects_changed_evidence(tmp_path: Path, path: Path) -> None:
    from tooling.prescale_readiness.comparisons import authenticate

    shutil.copytree(ROOT / path, tmp_path / path)
    folder = authenticate(tmp_path, path)
    evidence = next((folder / "results").rglob("*receipt.json"))
    evidence.write_bytes(evidence.read_bytes() + b" ")
    with pytest.raises(ValueError, match=path.name):
        authenticate(tmp_path, path)


@pytest.mark.parametrize(
    "filename",
    [
        "results/dev_freeze_manifest.json",
        "stage2_recovery/attempt1_abort_ledger.json",
        "results/heldout_paired_vectors.json",
        "results/heldout_report.md",
        "results/heldout_audit_supplement.json",
        "results/heldout_audit_supplement.md",
    ],
)
def test_flow_requires_frozen_and_recovered_evidence(
    tmp_path: Path, filename: str
) -> None:
    from tooling.prescale_readiness.comparisons import held_out

    shutil.copytree(ROOT / FLOW, tmp_path / FLOW)
    (tmp_path / FLOW / filename).unlink()
    with pytest.raises(ValueError, match=FLOW.name):
        held_out(tmp_path, FLOW)


@pytest.mark.parametrize(
    "path,filename",
    [
        (path, file.name)
        for path in PILOTS
        for file in (ROOT / path / "results").iterdir()
        if file.name.endswith("_receipt.json")
        or file.name in {"heldout_report.md", "heldout.json"}
    ],
)
def test_pilot_evidence_is_bound(tmp_path: Path, path: Path, filename: str) -> None:
    from tooling.prescale_readiness.comparisons import authenticate

    folder = tmp_path / path
    shutil.copytree(ROOT / path, folder)
    authenticate(tmp_path, path)
    evidence = folder / "results" / filename
    evidence.write_bytes(evidence.read_bytes() + b" ")
    with pytest.raises(ValueError, match=path.name):
        authenticate(tmp_path, path)


def test_release_rejects_initializer_drift() -> None:
    from tooling.prescale_readiness.comparisons import BLUEPRINT
    from tooling.prescale_readiness.confirmations import verify_pilot_packages
    from tooling.prescale_readiness.releases import ALGEBRA, release_tree

    with release_tree(ROOT, studies=(BLUEPRINT,)) as repo:
        verify_pilot_packages(repo, repo / BLUEPRINT, BLUEPRINT)
        init = repo / ALGEBRA / "src/behavioral_algebra/__init__.py"
        init.write_bytes(init.read_bytes() + b"\n")
        with pytest.raises(ValueError, match="behavioral_algebra/__init__.py"):
            verify_pilot_packages(repo, repo / BLUEPRINT, BLUEPRINT)
