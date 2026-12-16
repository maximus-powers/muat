"""Exercise the replay from a plain tree with no Git or private state."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
PROBES = Path("02_behavioral_fingerprinting/E_empirical_large_experiments")
TOOL = Path("tooling/prescale_readiness")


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
    manifest = Path(
        "04_weight_decoding/C_controlled_small_experiments/"
        "multiblock_collateral_hillclimb_v2/frozen_track4b_manifest.json"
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
        PROBES.parent / "behavioral-fingerprinting",
        Path("04_weight_decoding/weight-decoding"),
        Path("04_weight_decoding/C_controlled_small_experiments"),
        Path("04_weight_decoding/E_empirical_large_experiments/from_scratch_bakeoff"),
        Path(
            "04_weight_decoding/E_empirical_large_experiments/from_scratch_hillclimb_v2"
        ),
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
                "consistent_fidelity*",
                "behavioral_fidelity.py",
            ),
        )
    assert not any(path.is_symlink() for path in tmp_path.rglob("*"))
    assert not (tmp_path / ".local_agent_state").exists()
    assert not (tmp_path / ".git").exists()


def invoke(tmp_path: Path, *args: str) -> subprocess.CompletedProcess[str]:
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
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )

    return subprocess.run(
        [*cmd, *args],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_absent_study_fails_verification(tmp_path: Path) -> None:
    from tooling.prescale_readiness.replay import behavioral_refinement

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
    assert summary["03_behavioral_algebra"] == {k: studies[k] for k in algebra}
    assert {k: summary["04_weight_decoding"][k] for k in decoding} == {
        k: studies[k] for k in decoding
    }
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
    copy_replay_tree(tmp_path)
    out = tmp_path / "report.json"
    completed = invoke(tmp_path, "--json-out", str(out))
    assert completed.returncode == 0, completed.stderr
    result = json.loads(out.read_bytes())
    assert result == json.loads(completed.stdout)
    assert result["fidelity"] == {"present": False}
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
    assert result["04_weight_decoding"]["from_scratch_hillclimb_v2"]["task_rows"] == 320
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
    assert (
        result
        == {
            name: expected["04_weight_decoding"][name]
            for name in (
                "planted_resolution_tree",
                "query_pool_decoupling",
                "schedule_and_chunking_matrix",
                "recurrent_parameter_generation",
            )
        }
        | expected["03_behavioral_algebra"]
    )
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
    for name in (
        "SHA256SUMS",
        "stage2_scorer/SHA256SUMS_STAGE2",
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
