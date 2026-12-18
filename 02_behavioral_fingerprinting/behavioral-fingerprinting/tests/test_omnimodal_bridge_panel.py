import json
from pathlib import Path

import numpy as np
import pytest
from behavioral_fingerprinting import (
    CheckpointLineage,
    FifteenSuiteCleanEligibilityMatrix,
    LineageDisjointSplitBuilder,
    OmniModalBridgePanel,
    OmniModalProbeTuple,
    SuiteEvidence,
)
from behavioral_fingerprinting.omnimodal_bridge_panel import FAMILIES, SUITES
from behavioral_fingerprinting.decontamination import OverlapReport


def test_gauge_and_offset_invariance() -> None:
    rng = np.random.default_rng(23)
    x, y = rng.normal(size=(12, 8)), rng.normal(size=(12, 3))
    q, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    for family in FAMILIES:
        panel = OmniModalBridgePanel(family)
        expected = panel.extract_chart_coordinates(x, y)
        actual = panel.extract_chart_coordinates(x @ q, y + rng.normal(size=(12, 1)))
        np.testing.assert_allclose(actual, expected, atol=1e-12)
        assert not np.allclose(panel.extract_chart_coordinates(x, y[:, ::-1]), expected)
        spectrum = panel.compute_superposition_spectrum(x)
        np.testing.assert_allclose(
            spectrum.singular_values,
            panel.compute_superposition_spectrum(x @ q).singular_values,
        )
        assert panel.compute_superposition_spectrum(
            np.ones((8, 4))
        ).effective_rank == pytest.approx(1)
        assert panel.compute_superposition_spectrum(
            np.eye(5)
        ).effective_rank == pytest.approx(5)
        assert panel.compute_superposition_spectrum(np.zeros((3, 2))).load == 0


def test_active_diversity_and_config() -> None:
    config = json.loads(
        (Path(__file__).parents[1] / "configs/omnimodal_bridge_panel.json").read_text()
    )
    assert OmniModalBridgePanel(**config).probes_per_chart == 256
    probes = [
        OmniModalProbeTuple((str(i), "alt"), ("1", "2"), ("one", "two"), ("a", "b"))
        for i in range(4)
    ]
    panel = OmniModalBridgePanel(FAMILIES[0], 2)
    assert panel.select_active_probes(
        probes, [[99, 99, 99], [9, -9, 0], [8, -8, 0], [1, 1, -2]]
    ) == (probes[1], probes[3])
    for key, value in (("family", "invalid"), ("ridge", 0), ("probes_per_chart", -1)):
        with pytest.raises(ValueError):
            OmniModalBridgePanel(**{**config, key: value})
    with pytest.raises(ValueError):
        OmniModalProbeTuple(("x", "x"), ("1", "2"), ("one", "two"), ("a", "b"))
    with pytest.raises(ValueError):
        panel.extract_chart_coordinates([[np.nan]], [[1, 2]])


def lineage() -> list[CheckpointLineage]:
    f = FAMILIES[0]
    return [
        CheckpointLineage("parent", f, lfs_oid="abc"),
        CheckpointLineage("copy", f, lfs_oid="abc"),
        CheckpointLineage("alias", f, clone_alias_of="copy"),
        CheckpointLineage("child", f, base_model="alias"),
        CheckpointLineage("adapter", f, adapter_parents=("child",)),
        CheckpointLineage("merge", FAMILIES[1], merge_parents=("adapter", "other")),
        CheckpointLineage("other", f),
        CheckpointLineage("sibling", f, base_model="parent"),
    ]


def test_lineage_disjoint_and_deterministic() -> None:
    rows = lineage() + [
        CheckpointLineage(f"{family}{i}", family)
        for family in FAMILIES
        for i in range(20)
    ]
    rows.extend(
        [
            CheckpointLineage(name, FAMILIES[0], base_model="unlisted")
            for name in ("a", "b")
        ]
    )
    builder = LineageDisjointSplitBuilder(seed=12)
    splits = builder.build(rows)
    assert splits == builder.build(rows[::-1])
    assert len({splits[r.checkpoint] for r in lineage()}) == 1
    assert splits["a"] == splits["b"]
    for family in FAMILIES:
        assert {splits[r.checkpoint] for r in rows if r.family == family} == {
            "fit",
            "val",
            "heldout",
        }


def test_contamination_is_directed_and_suite_specific() -> None:
    rows = lineage()
    clean = SuiteEvidence(0.0, True, True)
    evidence = {r.checkpoint: dict.fromkeys(SUITES, clean) for r in rows}
    evidence["parent"]["mmmu"] = SuiteEvidence.measure(
        [-1.0], [-4.0], OverlapReport(0, 0, 0, 0, 0, 0.5)
    )
    evidence["child"]["humaneval"] = SuiteEvidence(0, False, True)
    evidence["other"]["docvqa"] = SuiteEvidence(0, True, False)
    evidence["merge"]["mathvista"] = SuiteEvidence(
        0, True, True, "nf4_parent_surrogate"
    )
    del evidence["child"]["chartqa"]
    result = FifteenSuiteCleanEligibilityMatrix(rows[::-1], evidence)
    mask = result.mask
    assert len(SUITES) == len(mask["merge"]) == 15
    assert not any(
        mask[k]["mmmu"] for k in ("alias", "child", "adapter", "merge", "sibling")
    )
    assert mask["other"]["mmmu"] and mask["sibling"]["humaneval"]
    assert not mask["adapter"]["humaneval"] and not mask["merge"]["humaneval"]
    assert not mask["merge"]["docvqa"] and mask["child"]["docvqa"]
    assert not mask["merge"]["chartqa"] and mask["merge"]["mathvista"]
    assert result.evidence["merge"]["mathvista"].provenance == "nf4_parent_surrogate"
    with pytest.raises(ValueError):
        FifteenSuiteCleanEligibilityMatrix(rows, evidence, threshold=-1)
    with pytest.raises(ValueError):
        FifteenSuiteCleanEligibilityMatrix(
            [
                CheckpointLineage("a", FAMILIES[0], base_model="b"),
                CheckpointLineage("b", FAMILIES[0], base_model="a"),
            ],
            {},
        )


def test_greedy_pivots_match_direct_logdet() -> None:
    rng = np.random.default_rng(6)
    x = rng.normal(size=(9, 5))
    probes = [
        OmniModalProbeTuple((str(i), "alt"), ("1", "2"), ("a", "b"), ("x", "y"))
        for i in range(len(x))
    ]
    panel = OmniModalBridgePanel(FAMILIES[1], 7, ridge=0.2)
    selected = panel.select_active_probes(probes, x)
    x -= x.mean(axis=1, keepdims=True)
    chosen: list[int] = []
    for probe in selected:

        def objective(i: int) -> float:
            subset = x[chosen + [i]]
            return float(
                np.linalg.slogdet(np.eye(5) * panel.ridge + subset.T @ subset)[1]
            )

        best = max(set(range(len(x))) - set(chosen), key=objective)
        assert probe == probes[best]
        chosen.append(best)
