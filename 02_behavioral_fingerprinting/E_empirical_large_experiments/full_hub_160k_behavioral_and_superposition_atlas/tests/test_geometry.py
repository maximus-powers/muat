import json
from typing import Any

import numpy as np
import pytest
from behavioral_fingerprinting import (
    CheckpointLineage,
    FifteenSuiteCleanEligibilityMatrix,
    SuiteEvidence,
)

from catalog import FAMILIES, clean
from geometry import align, extend
from headers import geometry
from panel import CANDIDATES, observe, panel
from population import connected, partition


def test_two_views_have_the_same_counterfactual_order() -> None:
    items = panel()
    assert len(set(items)) == CANDIDATES + 1
    assert items[1].ocr_latex_or_code_text == (
        "left = 20; right = 8",
        "left = 8; right = 20",
    )
    assert "Left has 8" in items[1].deductive_reasoning_prompt[1]


def test_jacobian_matches_finite_difference() -> None:
    rng = np.random.default_rng(46)
    x = rng.normal(size=(2 * CANDIDATES + 2, 11))
    v = rng.normal(size=11)
    dx = np.zeros_like(x)
    dx[2:] = v
    delta = 1e-6
    a, b = [observe(x + sign * dx * delta)["logp"] for sign in (1, -1)]
    np.testing.assert_allclose(
        ((a - b)[:, 0] - (a - b)[:, 1]) / (2 * delta), observe(x)["jac"] @ v, atol=1e-8
    )
    with pytest.raises(ValueError):
        observe(np.ones_like(x))


def test_header_and_commit_guards() -> None:
    raw = json.dumps(
        {"w": {"dtype": "F32", "shape": [2, 3], "data_offsets": [0, 24]}}
    ).encode()
    data = len(raw).to_bytes(8, "little") + raw
    result = geometry(data, len(data) + 24)
    assert result["elements"] == 6 and result["matrix_count"] == 1
    with pytest.raises(ValueError):
        geometry(data, len(data) + 23)
    with pytest.raises(ValueError):
        geometry(data[:-1], len(data) + 24)
    sample = {
        "id": "a/b",
        "private": False,
        "sha": "a" * 40,
        "tags": ["base_model:adapter:c/d", "nf4"],
    }
    row = clean(sample, 0)
    assert row and row["parents"] == ["c/d"] and row["quantization"] == ["nf4"]
    assert clean({**sample, "sha": "main"}, 0) is None
    assert clean({**sample, "private": True}, 0) is None


def test_external_ancestors_and_unobserved_merges() -> None:
    c = FAMILIES[0]
    lines = [
        CheckpointLineage("a", c, base_model="external"),
        CheckpointLineage("b", c, adapter_parents=("external",)),
        CheckpointLineage("c", c, lfs_oid="same"),
        CheckpointLineage("d", c, lfs_oid="same"),
        CheckpointLineage("e", c, merge_parents=("d", "b")),
    ]
    assert len(set(connected(lines).values())) == 1
    views = {str(i): list(FAMILIES) for i in range(32)}
    lines.extend(CheckpointLineage(k, c) for k in views)
    split, comp, _ = partition(lines, views)
    assert len({split[k] for k in "abcde"}) == 1
    assert len({split[k] for k in views}) == 3


def test_failures_propagate_only_to_descendants() -> None:
    c = FAMILIES[0]
    rows = [
        CheckpointLineage("a", c),
        CheckpointLineage("b", c, base_model="a"),
        CheckpointLineage("c", c, adapter_parents=("b",)),
        CheckpointLineage("d", c, merge_parents=("a", "c")),
        CheckpointLineage("e", c, base_model="a"),
    ]
    suites = FifteenSuiteCleanEligibilityMatrix.suites
    ev = {
        row.checkpoint: {s: SuiteEvidence(0.0, True, True) for s in suites}
        for row in rows
    }
    ev["b"]["mbpp"] = SuiteEvidence(2.01, True, True)
    del ev["b"]["docvqa"]
    mask = FifteenSuiteCleanEligibilityMatrix(rows, ev).mask
    for s in ("mbpp", "docvqa"):
        assert [mask[k][s] for k in "abcde"] == [True, False, False, False, True]
    assert all(mask[k]["chartqa"] for k in "abcde")


def test_nuisance_axes_and_reserved_independence() -> None:
    rng = np.random.default_rng(46)
    coords: dict[str, Any] = {}
    for i in range(40):
        signal = rng.normal(size=2)
        coords[str(i)] = {
            c: np.r_[rng.normal(size=2) * 100, signal] if j else signal
            for j, c in enumerate(FAMILIES)
        }
    splits = {k: "fit" if int(k) < 36 else "heldout" for k in coords}
    vectors, common, ranks = align(coords, splits)
    assert min(ranks.values()) == 2
    x = vectors["36"][FAMILIES[1]]
    y = vectors["36"][FAMILIES[0]]
    assert np.linalg.norm(np.subtract(x["stitched"], y["stitched"])) < 1e-4
    assert np.linalg.norm(np.subtract(x["truncated"], y["truncated"])) > 1e-2
    coords["36"][FAMILIES[1]] *= 100
    assert align(coords, splits)[1] == common


def test_extension_uses_fit_only() -> None:
    row = {
        "family": FAMILIES[0],
        "header": dict(
            elements=10,
            tensor_count=1,
            max_dim=5,
            bytes=40,
            ndim_max=2,
            matrix_count=1,
            matrix_elements=10,
            dtypes={"F32": 1},
        ),
        "files": ["model.safetensors"],
        "quantization": [],
        "adapter": False,
        "clone_alias_of": None,
    }
    rows = {f"k{i}": dict(row, parameters=i + 10) for i in range(6)}
    rows["k3"]["clone_alias_of"] = "k2"
    rows["k4"].update(quantization=["nf4"], edges=["k0"])
    vectors = {k: {"c": {"stitched": [i, 1]}} for i, k in enumerate(rows) if i < 3}
    split = {k: "fit" if k in ("k0", "k1", "k4") else "val" for k in rows}
    values, tiers, state = extend(rows, vectors, split)
    assert tiers[3:] == [
        "clone_alias_exact",
        "nf4_parent_surrogate",
        "header_spectral_chart",
    ]
    np.testing.assert_array_equal(values[3], values[2])
    vectors["k2"]["c"]["stitched"] = [-999, 200]
    assert extend(rows, vectors, split)[2] == state
