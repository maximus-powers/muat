"""End-to-end CPU replay on synthetic, test-poisoned Gram banks."""

from __future__ import annotations

import hashlib
import json

import pytest
import torch

from llm_weight_decoding import saved_analysis as replay
from llm_weight_decoding.cache import WorkCache
from llm_weight_decoding.pipeline import STOPPED, assert_split_allowed
from llm_weight_decoding.tests.test_saved_artifacts import example_pool


def _write_products(root):
    inputs, pool, splits, train = example_pool()
    cache = WorkCache(root, inputs, False)
    rng = torch.Generator().manual_seed(15)

    def draw(*shape):
        return torch.randn(*shape, generator=rng, dtype=torch.float64)

    coords = draw(30, 192)
    y = draw(1, 30, 24)
    sealed = [i for i, r in enumerate(pool) if splits[r] == "test"]
    coords[sealed] = float("nan")
    y[:, sealed] = float("nan")
    atoms = y[:, train]
    bank = {
        "names": ["toy"], "G": atoms @ atoms.mT,
        "H": atoms @ y.mT, "T": y @ y.mT,
    }
    products = {
        "behavioral_coords": coords, "gram_bank_dense": bank,
        "gram_bank_protected_tau0.5": bank, "gram_bank_protected_tau1.0": bank,
    }
    for name, payload in products.items():
        path = root / f"{name}.pt"
        torch.save(payload, path)
        cache.finish(name, [path])
    return pool, splits, train


def test_saved_replay_is_read_only_cpu_and_never_evaluates_test(tmp_path, monkeypatch):
    root = tmp_path / "runs" / "sample"
    root.mkdir(parents=True)
    pool, splits, train = _write_products(root)

    def snapshot():
        return {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in root.iterdir()}

    original = replay.evaluate_development

    def checked(banks, coords, *args, **kwargs):
        with pytest.raises(PermissionError):
            assert_split_allowed("test")
        assert coords.device.type == "cpu" and torch.isfinite(coords).all()
        for bank in banks.values():
            assert torch.isfinite(bank.T).all() and torch.isfinite(bank.H).all()
        return original(banks, coords, *args, **kwargs)

    def forbidden(*args, **kwargs):
        pytest.fail("mutable cache access")

    monkeypatch.setattr(replay, "evaluate_development", checked)
    monkeypatch.setattr(WorkCache, "ready", forbidden)
    before = snapshot()
    result = replay.analyze_saved_banks("sample", volume=tmp_path)
    assert_split_allowed("test")
    assert snapshot() == before
    assert result["evaluation"]["status"] == STOPPED
    assert result["pool"] == pool and result["splits"] == splits
    assert result["train"] == train and result["b_all_shape"] == [30, 192]
    assert not result["full_grid_tau_selection"]
    assert not result["validates_revised_regularization"]
    assert len(result["gates"]) == 6
    assert len(result["factorial_ablation"]) == 3
    for name, (data, _) in before.items():
        assert result["artifacts"][name]["sha256"] == hashlib.sha256(data).hexdigest()
    for ablation in result["factorial_ablation"].values():
        assert ablation["training_lolo"]["indices"] == train
        assert "single_factor_attribution" in ablation["val"]
    json.dumps(result, allow_nan=False)

    # Recreate the archived layout, including the integer tau spelling,
    # the missing validation gate and manifests without output hashes.
    legacy = root.parent / replay.SOURCE_RUN
    legacy.mkdir()
    for name, (data, _) in before.items():
        if name.endswith(".json"):
            saved = json.loads(data)
            saved.pop("output_sha256")
            saved["inputs"].pop("solver_version")
            data = json.dumps(saved).encode()
        (legacy / name).write_bytes(data)
    baseline = root.parent / "old"
    baseline.mkdir()
    selection = result["raw_inner_cv_selection"].copy()
    selection["protected_tau1"] = selection.pop("protected_tau1.0")
    gates = {}
    for kind in ("dense", "protected_tau0.5"):
        raw = result["factorial_ablation"][kind]["val"]["raw_unscaled"]
        gates["decoded_" + kind] = {"heldout": {
            "m": raw["m"], "action_error": {"decoder": raw["action_error"]["row_mean"]},
        }}
    (baseline / "report.json").write_text(json.dumps({
        "pool": pool, "splits": splits, "inner_cv_selection": selection, "gates": gates,
    }))
    replayed = replay.analyze_saved_banks(replay.SOURCE_RUN, "old", volume=tmp_path)
    assert len(replayed["first_read_content_sha256_pins"]) == 8
    assert replayed["baseline_comparison"]["within_tolerance"]
    assert replayed["source_run_history"]["benchmark_forward_passes"] == 0
    assert replayed["source_run_history"]["judge_calls"] == 0

    path = root / "gram_bank_dense.pt"
    data = path.read_bytes()
    path.write_bytes(bytes([data[0] ^ 1]) + data[1:])
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        replay.analyze_saved_banks("sample", volume=tmp_path)
    assert_split_allowed("test")
