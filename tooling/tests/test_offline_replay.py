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

from tooling.prescale_readiness._circuit_pins import (
    ATOMIC,
    CIRCUITS,
    PLACEMENT,
    SHOOTOUT,
)
from tooling.prescale_readiness._decoding_pins import (
    CIRCUIT_SYNTHESIS,
    DECODING_STUDIES,
    HYPERNETWORK,
    PRODUCT_KEYS,
    WHOLE_MODEL,
)
from tooling.prescale_readiness._export_pins import (
    BLUEPRINT,
    BRIDGE,
    CONES,
    CROSS_FAMILY,
    EXPANSION,
    EXPORTS,
    FUSED,
    FUSION,
    GROWTH,
    GSVD,
    HUB,
    OBS,
    PURIFICATION,
    RECURSION,
    ROUTING,
    SYNTHESIS,
    TIKHONOV,
    TRUST,
    VOCABULARY,
    WILD_ATLAS,
)
from tooling.prescale_readiness._omnimodal_pins import FLAGSHIP, HUB_ATLAS, OMNIMODAL
from tooling.prescale_readiness._paired_pins import (
    CONFIRMATIONS,
    CONSENSUS,
    OBSERVABILITY,
    PINNING,
    PRECISION,
)
from tooling.prescale_readiness.comparisons import (
    ATLAS,
    FLOW,
    HELD_OUT,
    META,
    WIRE,
)

ROOT = Path(__file__).resolve().parents[2]
PROBES = Path("02_behavioral_fingerprinting/E_empirical_large_experiments")
TOOL = Path("tooling/prescale_readiness")
LARGE = Path("04_weight_decoding/E_empirical_large_experiments")
LOAD = Path(
    "02_behavioral_fingerprinting/C_controlled_small_experiments/behavioral_superposition_load_meter"
)
TRANSFER = Path(
    "03_behavioral_algebra/E_empirical_large_experiments/cross_architecture_manifold_transfer"
)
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
        "04_weight_decoding/D_reproduced_medium_experiments/unstarved_chunked_hypernetwork_bakeoff"
    ),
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
        ATOMIC,
        PLACEMENT,
        PAIRED[0],
        PAIRED[4],
        OBS,
        TIKHONOV,
        PRECISION,
        CONSENSUS,
        PINNING,
        OBSERVABILITY,
        LOAD,
        PROBES.parent / "behavioral-fingerprinting",
        Path("04_weight_decoding/weight-decoding"),
        Path("04_weight_decoding/C_controlled_small_experiments"),
        LARGE,
        WHOLE_MODEL,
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
    assert (tmp_path / TIKHONOV / EXPORTS[TIKHONOV].payload).is_file()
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
    algebra = {"specialist_pareto_and_secant"}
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
    names.update(path.name for path in EXPORTS)
    names.update(path.name for path in CIRCUITS)
    names.update(path.name for path in OMNIMODAL)
    names.update(path.name for path in DECODING_STUDIES)
    assert len(names) == result["coverage"]["replayed_studies"] == 51
    assert result["coverage"]["held_out_studies"] == 50
    assert result["coverage"]["closed_confirmation_development_falsifications"] == 1
    assert result["coverage"]["historical_checksums"] == 269
    assert result["coverage"] == saved["coverage"]
    atlas = result[HUB_ATLAS.parts[0]][HUB_ATLAS.name]["summary"]
    assert (atlas["repositories"], atlas["live"]) == (160_000, 158)
    assert (atlas["fit_donors"], atlas["fit_lineages"]) == (48, 20)
    charts = atlas["arms"]
    assert charts["stitched"]["mse"] < charts["shuffled"]["mse"]
    assert charts["stitched"]["r2"] < 0
    assert charts["stitched"]["mean_utility"] < charts["shuffled"]["mean_utility"]
    flagship = result[FLAGSHIP.parts[0]][FLAGSHIP.name]["summary"]
    assert flagship["stock_floors"] == 36 and not flagship["stock_failures"]
    assert flagship["rollouts"] == 17 * 128
    assert list(flagship["holm_p"].values()) == [1.0] * 8
    assert flagship["confirmed"] == []
    arms = flagship["arms"]
    assert arms["3B-B1"]["veto"] == ["perplexity"]
    assert sum(not v["veto"] for k, v in arms.items() if "-C-" in k) == 5
    rows = result["04_weight_decoding"]
    atomic = rows[ATOMIC.name]["summary"]
    assert (atomic["finalists"], atomic["outcomes"]) == (26, 8840)
    assert (atomic["primary"]["wins"], atomic["primary"]["losses"]) == (6, 19)
    placement = rows[PLACEMENT.name]["summary"]
    assert placement["conditions"] == 218
    assert placement["outcomes"] == 83712 and placement["natural_stops"] == 13952
    assert not (tmp_path / PLACEMENT / "heldout.json").exists()
    shootout = rows[SHOOTOUT.name]["summary"]
    assert (shootout["checkpoints"], shootout["outcomes"]) == (28, 26376)
    assert shootout["correct"]["3B-B1"] == 491
    assert shootout["correct"]["7B-C1024x256"] == 548
    routing = rows[PRODUCT_KEYS.name]["summary"]
    assert routing["cells"] == 6750 and routing["parity"]
    assert routing["product_key_slots"] == routing["exact_slots"] == 12_344_400
    assert routing["linear_mismatches"] == 52
    assert routing["greedy_tokens"] == 24 and routing["graph_parity"]
    assert routing["vllm"] == "0.16.0"
    for chip, ratio in zip(
        ("L4", "L40S", "A100-80GB"), (2.330, 2.222, 2.774), strict=True
    ):
        hardware = routing["hardware"][chip]
        assert round(hardware["linear_over_product_65536"], 3) == ratio
        assert hardware["ultra_over_14"] > 1.25
        assert hardware["dense70_over_ultra"] < 4
        assert hardware["crossover"] is False

    panel = rows[HYPERNETWORK.name]["summary"]
    assert [panel[name]["n"] for name in ("atlas", "response", "bridge")] == [
        22550,
        24,
        28,
    ]
    assert round(panel["response"]["r2"]["direct_obs_svd_retrieval"], 4) == 0.9584
    assert len(panel["bridge"]["r2"]) == 7 and max(panel["bridge"]["r2"].values()) < 0
    assert len(panel["bridge_holm_p"]) == 3 and panel["bridge_confirmations"] == []
    assert panel["confirmed_transfer"] is False

    development = rows[WHOLE_MODEL.name]
    assert development == saved["04_weight_decoding"][WHOLE_MODEL.name]
    assert development["status"] == "development_falsification"
    evidence = development["summary"]
    assert evidence["eligible"] is False and evidence["stage2"] == "permanently closed"
    assert list(evidence["counts"].values()) == [0] * 5
    assert evidence["previous_prints"] == 44 and len(evidence["teachers"]) == 4
    for teacher in evidence["teachers"].values():
        assert teacher["energy"] > 0.97
        assert teacher["native_ppl"] < 25 < teacher["projected_ppl"]
    assert round(evidence["blank_ppl"], 2) == 207_356.39
    assert evidence["blank_primary"] == {"correct": 6, "n": 74}

    synth = rows[CIRCUIT_SYNTHESIS.name]["summary"]
    assert synth["stage1_exploratory_records"] == 48
    assert synth["evaluated_models"] == 15
    assert synth["primary_preregistered_contrasts"] == 10
    assert synth["amended_exploratory_contrasts"] == 3
    assert synth["reconciled_contrasts"] == 13
    assert synth["strict_primary_binary_tests"] == 61
    assert synth["reconciled_binary_tests"] == 80
    assert synth["vq_bitstream"]["archive_total_bytes"] == 93_690_688
    assert (
        round(
            synth["scoreboard"]["nonlinear_silu_seams"][
                "exchangeable_bigram_induction_256"
            ],
            4,
        )
        == 0.8711
    )
    assert (
        round(
            synth["scoreboard"]["nonlinear_silu_seams"][
                "induction_positional_confounded_256"
            ],
            4,
        )
        == 0.9297
    )
    assert (
        round(synth["scoreboard"]["ssm_to_transformer_zero_sgd"]["fluency_64"], 4)
        == 0.2969
    )

    for path in (
        *EXPORTS,
        *CIRCUITS,
        *OMNIMODAL,
        PRODUCT_KEYS,
        HYPERNETWORK,
        CIRCUIT_SYNTHESIS,
    ):
        row = result[path.parts[0]][path.name]
        assert row["status"] == "scored"
        assert row == saved[path.parts[0]][path.name]
    check_export_decisions(result)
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
    counts = [(17, 5), (36, 5), (15, 5)]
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
        RECURRENT,
        REFINEMENT,
        SPECIALIST,
        behavioral_refinement,
        check,
    )

    for folder in (REFINEMENT, RECURRENT, SPECIALIST):
        shutil.copytree(
            ROOT / folder,
            tmp_path / folder,
            ignore=shutil.ignore_patterns(
                "__pycache__", ".pytest_cache", ".ruff_cache", "*.pt"
            ),
        )
    expected = json.loads((ROOT / TOOL / "offline_replay_summary.json").read_bytes())
    result = behavioral_refinement(tmp_path)
    assert len(result) == 5
    expected_studies = {
        name: expected["04_weight_decoding"][name]
        for name in (
            "planted_resolution_tree",
            "query_pool_decoupling",
            "schedule_and_chunking_matrix",
            "recurrent_parameter_generation",
        )
    } | {k: expected["03_behavioral_algebra"][k] for k in (SPECIALIST.name,)}
    check(result, expected_studies, "behavioral refinement")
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
    FRONTIER,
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


def test_frontier_decisions(frontier_tree: Path) -> None:
    from tooling.prescale_readiness._frontier_pins import COSCALING, LEXICON, SCALING
    from tooling.prescale_readiness.frontier import frontier_studies

    studies = frontier_studies(frontier_tree)
    allocated = studies[COSCALING]["contrasts"]
    assert allocated["A"]["mean"] == pytest.approx(-0.0155140283)
    assert allocated["A"]["passes"] and not allocated["B"]["passes"]
    assert studies[COSCALING]["integrity"]["heldout"]["entries"] == 7
    lexical = studies[LEXICON]["primary"]
    assert lexical["interval"] == [-0.0078125, 0.09765625] and not lexical["positive"]
    law = studies[SCALING]
    assert law["cells"] == 60 and law["ordered_resamples"] == 256
    assert law["primary"]["r2"] == pytest.approx(0.707341781)
    assert all(row["r2"] < 0 for row in law["by_mode"].values())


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
    boundary, polish, growth, nonlinear, bakeoff = (studies[k] for k in PAIRED[:5])
    sizes = [(11, 5), (14, 5), (15, 5), (15, 5), (25, 3)]
    for path, counts in zip(PAIRED[:5], sizes, strict=True):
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
    assert boundary["wins"] == [32, 32, 32]
    assert boundary["contrasts"]["A_met"] and boundary["contrasts"]["B_met"]
    check(polish["contrasts"]["A"]["upper"], -0.027302871621206752, "polish")
    assert polish["wins"] == 32 and polish["update_ms"] < 50
    for row, decisions in (
        (polish, [True, True]),
        (growth, [False, True, False]),
    ):
        check([v["passes"] for v in row["contrasts"].values()], decisions, "decisions")
    assert nonlinear["swaps"] == 65536
    assert nonlinear["contrasts"]["exact_swap_p"] == 1 / 65536
    assert all(nonlinear["contrasts"][key]["supported"] for key in "ABC")
    assert bakeoff["same_base"]["wins"] == bakeoff["same_base"]["comparisons"] == 70
    assert bakeoff["same_base"]["minimum_gap"] == pytest.approx(0.00502778, abs=5e-9)
    assert bakeoff["assignment"]["correct"] == 16 and bakeoff["assignment"]["unique"]
    assert bakeoff["p"] == 1 / math.factorial(16)
    check(bakeoff["mean_interval"], [-0.0594486898, -0.0546366051], "mean")


@pytest.mark.parametrize(
    "fixture",
    [
        "behavioral-fingerprinting-0.5.0/pyproject.toml",
    ],
)
def test_release_metadata_is_pinned(frontier_tree: Path, fixture: str) -> None:
    from tooling.prescale_readiness._frontier_pins import LEXICON
    from tooling.prescale_readiness.frontier import verify_study

    file = frontier_tree / TOOL / "fixtures" / fixture
    study = LEXICON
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


def check_export_decisions(result: dict[str, Any]) -> None:
    def summary(path: Path) -> dict[str, Any]:
        row = result[path.parts[0]][path.name]["summary"]
        assert isinstance(row, dict)
        return row

    for path, correct in (
        (ROUTING, 36),
        (GSVD, 38),
        (GROWTH, 37),
        (RECURSION, 36),
        (PURIFICATION, 36),
        (BRIDGE, 35),
        (CROSS_FAMILY, 38),
    ):
        row = summary(path)
        assert row["items"] == 128
        assert row["correct"] == {"stock": 36, "edit": correct}
        assert row["paired"]["delta"] == (correct - 36) / 128
        low, high = row["paired"]["ci95"]
        assert low <= 0 <= high
    assert summary(FUSION)["linear"]["scores"]["gsm8k"] == 1 / 256
    assert summary(SYNTHESIS)["conditioned"]["scores"]["gsm8k"] == 0
    assert summary(EXPANSION)["repack"]["veto"] is False
    assert summary(TRUST)["Superposition-Net2Wider"]["veto"] is True
    assert summary(OBS)["stream"]["veto"] is True
    for scale, correct in (("2", 25), ("4", 26)):
        cone = scale + "/cone"
        assert summary(CONES)["scores"][cone] == {"gsm8k_cot": correct / 32}
        assert summary(CONES)["decisions"][cone]["math_500"] == "quarantined_by_mink"
    assert summary(HUB)["donors"] == 172
    assert summary(WILD_ATLAS)["measured"] == 559
    assert summary(FUSED) == {"arms": 36, "comparisons": 170, "positive_lower_99": 0}
    assert summary(VOCABULARY)["checkpoints"] == 26
    assert (
        result[VOCABULARY.parts[0]][VOCABULARY.name]["recovery"]["worker_transfers"]
        == 104
    )
    assert {
        arm
        for arm, r in summary(VOCABULARY)["retention"].items()
        if "/" in arm and r["calibration"] and r["guard_pass"]
    } == {"7B/champion", "7B/global_convex", "7B/r1_only"}
    assert summary(BLUEPRINT)["checkpoints"] == 14
    assert {
        arm
        for arm, r in summary(BLUEPRINT)["retention"].items()
        if "/" in arm and r["retention_passed"]
    } == {"1.5B/compiled", "1.5B/global_convex"}
    assert summary(TIKHONOV)["directed"] == 576
    assert summary(TIKHONOV)["hits"]["tikhonov"] == 213


@pytest.mark.parametrize("path", EXPORTS, ids=lambda p: p.name)
def test_export_rejects_changed_evidence(frontier_tree: Path, path: Path) -> None:
    from tooling.prescale_readiness.comparisons import authenticate
    from tooling.prescale_readiness.exports import verify_export

    folder = authenticate(frontier_tree, path)
    pin = EXPORTS[path]
    for name in ("score_frozen.py", pin.payload):
        file = folder / name
        original = file.read_bytes()
        try:
            file.write_bytes(original + b" ")
            with pytest.raises(ValueError, match=path.name):
                authenticate(frontier_tree, path)
            if name == pin.payload:
                with pytest.raises(ValueError, match=name):
                    verify_export(folder, path)
        finally:
            file.write_bytes(original)
    if pin.anchor:
        anchor = folder / pin.anchor[0]
        original = anchor.read_bytes()
        try:
            anchor.write_text("0" * 64 + "\n")
            with pytest.raises(ValueError, match=anchor.name):
                verify_export(folder, path)
        finally:
            anchor.write_bytes(original)


@pytest.mark.parametrize(
    "name",
    [
        "incident_ledger.json",
        "worker_transfer_manifest.json",
        "recovery_binding.json",
        "assembly.py",
    ],
)
def test_recovery_checksums(frontier_tree: Path, name: str) -> None:
    from tooling.prescale_readiness.comparisons import verify_vocabulary_recovery

    folder = frontier_tree / VOCABULARY
    file = folder / "stage2_recovery" / name
    original = file.read_bytes()
    try:
        file.write_bytes(original + b" ")
        with pytest.raises(ValueError, match=name):
            verify_vocabulary_recovery(folder, {})
    finally:
        file.write_bytes(original)


def test_recovery_checks_exported_workers() -> None:
    from tooling.prescale_readiness.comparisons import verify_vocabulary_recovery
    from tooling.prescale_readiness.replay import read

    folder = ROOT / VOCABULARY
    data = read(folder / EXPORTS[VOCABULARY].payload)
    data["calls"]["3B"]["code"] = data["calls"]["7B"]["code"]
    with pytest.raises(ValueError, match="worker call"):
        verify_vocabulary_recovery(folder, data)


def test_tikhonov_helpers_are_private(frontier_tree: Path) -> None:
    from tooling.prescale_readiness.exports import ATLAS_HELPERS, export_tree
    from tooling.prescale_readiness.replay import digest

    before = {name: digest(frontier_tree / WILD_ATLAS / name) for name in ATLAS_HELPERS}
    with export_tree(frontier_tree, tikhonov=True) as repo:
        for name, pin in ATLAS_HELPERS.items():
            assert digest(repo / WILD_ATLAS / name) == pin != before[name]
            assert digest(frontier_tree / WILD_ATLAS / name) == before[name]
    with export_tree(frontier_tree) as repo:
        for name, actual in before.items():
            assert digest(repo / WILD_ATLAS / name) == actual


@pytest.mark.parametrize("name", ["custody.py", "runtime.py"])
def test_tikhonov_rejects_altered_helper(frontier_tree: Path, name: str) -> None:
    from tooling.prescale_readiness.exports import export_tree

    file = frontier_tree / TOOL / "fixtures/wild-hub-10k" / (name + ".txt")
    original = file.read_bytes()
    try:
        file.write_bytes(original + b" ")
        with (
            pytest.raises(ValueError, match=name),
            export_tree(frontier_tree, tikhonov=True),
        ):
            pytest.fail("Accepted altered helper")
    finally:
        file.write_bytes(original)


def test_blueprint_requires_current_packages_and_pilot(frontier_tree: Path) -> None:
    from tooling.prescale_readiness.exports import export_tree, verify_export
    from tooling.prescale_readiness.releases import ALGEBRA

    with export_tree(frontier_tree) as repo:
        pilot = repo / VOCABULARY / "pilot"
        removed = pilot.rename(repo / "removed")
        with pytest.raises(ValueError, match="replay failed"):
            verify_export(repo / BLUEPRINT, BLUEPRINT)
        removed.rename(pilot)
        init = repo / ALGEBRA / "src/behavioral_algebra/__init__.py"
        init.write_bytes(init.read_bytes() + b"\n")
        with pytest.raises(ValueError, match="Workspace package drift"):
            verify_export(repo / BLUEPRINT, BLUEPRINT)


@pytest.mark.parametrize(
    ("study", "name"),
    [(path, name) for path, pins in CIRCUITS.items() for name in pins]
    + [(path, "score_frozen.py") for path in CIRCUITS]
    + [(SHOOTOUT, "stage2_recovery/recovery_binding.json")],
)
def test_circuit_rejects_tampering(
    frontier_tree: Path, tmp_path: Path, study: Path, name: str
) -> None:
    from tooling.prescale_readiness.circuits import stage

    file = frontier_tree / study / name
    saved = file.rename(tmp_path / "saved")
    try:
        with pytest.raises(FileNotFoundError):
            stage(frontier_tree, study, tmp_path / "missing")
        file.write_bytes(b"changed")
        with pytest.raises(ValueError, match=name):
            stage(frontier_tree, study, tmp_path / "changed")
    finally:
        saved.replace(file)


def test_circuit_rejects_repacked_export(
    frontier_tree: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import gzip

    from tooling.prescale_readiness.circuits import stage
    from tooling.prescale_readiness.replay import digest

    # Even an independently updated gzip pin must agree with the original sidecar.
    name = "heldout.json.gz"
    file = frontier_tree / PLACEMENT / name
    original = file.rename(tmp_path / "original")
    try:
        file.write_bytes(gzip.compress(b"{}"))
        monkeypatch.setitem(CIRCUITS[PLACEMENT], name, digest(file))
        with pytest.raises(ValueError, match="heldout.json"):
            stage(frontier_tree, PLACEMENT, tmp_path / "replay")
        assert not (file.parent / "heldout.json").exists()
    finally:
        original.replace(file)


def test_shootout_rejects_extra_export(frontier_tree: Path, tmp_path: Path) -> None:
    from tooling.prescale_readiness.circuits import stage

    extra = frontier_tree / SHOOTOUT / "heldout/extra.json"
    extra.write_text("{}")
    try:
        with pytest.raises(ValueError, match="shootout export"):
            stage(frontier_tree, SHOOTOUT, tmp_path)
    finally:
        extra.unlink()


def test_circuit_package_inventories(frontier_tree: Path) -> None:
    import tomllib

    from tooling.prescale_readiness.releases import (
        ALGEBRA,
        FINGERPRINT,
        WEIGHTS,
        circuit_release_tree,
    )

    with circuit_release_tree(frontier_tree) as restored:
        for package, version in (
            (FINGERPRINT, "0.9.1"),
            (ALGEBRA, "0.8.0"),
            (WEIGHTS, "1.0.0rc4"),
        ):
            current = "1.2.0" if package == WEIGHTS else "1.0.0"
            for root, expected in ((frontier_tree, current), (restored, version)):
                path = root / package
                assert (
                    tomllib.loads((path / "pyproject.toml").read_text())["project"][
                        "version"
                    ]
                    == expected
                )
                init = path / "src" / package.name.replace("-", "_") / "__init__.py"
                assert f'__version__ = "{expected}"' in init.read_text()
                assert (
                    (path / "CHANGELOG.md")
                    .read_text()
                    .startswith(f"# Changelog\n\n## {expected}\n")
                )
        assert len(list(restored.glob("0*/[a-z]*-*/src/**/*.py"))) == 108


def test_circuit_inventory_rejects_drift(frontier_tree: Path) -> None:
    from tooling.prescale_readiness.releases import FINGERPRINT, circuit_release_tree

    path = frontier_tree / FINGERPRINT / "src/behavioral_fingerprinting/__init__.py"
    original = path.read_bytes()
    try:
        path.write_bytes(original + b"\n")
        with (
            pytest.raises(ValueError, match=FINGERPRINT.name),
            circuit_release_tree(frontier_tree),
        ):
            pytest.fail("Accepted a changed initializer")
    finally:
        path.write_bytes(original)


def test_hypernetwork_cross_isa_ulp_guard(frontier_tree: Path, tmp_path: Path) -> None:
    import gzip
    import hashlib

    from tooling.prescale_readiness.circuits import stage_pinned
    from tooling.prescale_readiness.decoding_studies import score_hypernetwork

    staged = tmp_path / "hypernetwork"
    stage_pinned(frontier_tree, HYPERNETWORK, staged, DECODING_STUDIES[HYPERNETWORK])
    (line,) = score_hypernetwork(staged, force_cross_isa=True)
    parsed = json.loads(line)
    assert parsed["heldout"]["inference"]["confirmed_transfer"] is False

    # 1. Verify small 1e-14 cross-ISA worker + report rounding is accepted, while 1e-6 is rejected
    export_path = staged / "heldout.json.gz"
    sum_path = staged / "heldout.sha256"
    orig_export = export_path.read_bytes()
    orig_sum = sum_path.read_bytes()

    def write_export(payload_obj: dict[str, Any]) -> None:
        gz = gzip.compress(
            json.dumps(
                payload_obj, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode(),
            mtime=0,
        )
        export_path.write_bytes(gz)
        sum_path.write_bytes(
            f"{hashlib.sha256(gz).hexdigest()}  heldout.json.gz\n".encode()
        )

    held = json.loads(gzip.decompress(orig_export))
    arm_key = next(iter(held["rows"][0]["panels"]["0"]["arms"]))
    held["rows"][0]["panels"]["0"]["arms"][arm_key]["metrics"]["mse"] += 1e-14
    held["report"]["inference"]["comparisons"]["shuffled_modality_bridge"]["delta"] += (
        1e-14
    )
    write_export(held)
    (line_ulp,) = score_hypernetwork(staged, force_cross_isa=True)
    assert json.loads(line_ulp)["heldout"]["inference"]["confirmed_transfer"] is False

    held_bad_worker = json.loads(gzip.decompress(orig_export))
    held_bad_worker["rows"][0]["panels"]["0"]["arms"][arm_key]["metrics"]["mse"] += 1e-6
    write_export(held_bad_worker)
    with pytest.raises(ValueError, match="worker statistics"):
        score_hypernetwork(staged, force_cross_isa=True)

    held_bad_report = json.loads(gzip.decompress(orig_export))
    held_bad_report["report"]["inference"]["comparisons"]["shuffled_modality_bridge"][
        "delta"
    ] += 1e-6
    write_export(held_bad_report)
    with pytest.raises(ValueError, match="confirmation replay"):
        score_hypernetwork(staged, force_cross_isa=True)

    export_path.write_bytes(orig_export)
    sum_path.write_bytes(orig_sum)

    # 2. Verify 1e-6 development scoreboard tampering is rejected
    board_path = staged / "scoreboard.json"
    board = json.loads(board_path.read_text())
    key = "collectionstudio/siglip2-base-patch16-256"
    board["bridge_sensitivity"]["same_family_text_only"]["omit_component_mse"][key] += (
        1e-6
    )
    raw = (
        json.dumps(board, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()
    board_path.write_bytes(raw)
    sums_path = staged / "SHA256SUMS"
    new_sums = []
    for entry in sums_path.read_text().splitlines():
        digest_hex, rel = entry.split("  ")
        if rel == "scoreboard.json":
            digest_hex = hashlib.sha256(raw).hexdigest()
        new_sums.append(f"{digest_hex}  {rel}")
    sums_path.write_text("\n".join(new_sums) + "\n")
    with pytest.raises(ValueError, match="score replay"):
        score_hypernetwork(staged, force_cross_isa=True)
