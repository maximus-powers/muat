"""Standard-library checks of saved metadata, replay provenance and comparisons."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from llm_weight_decoding.cache import WorkCache, cache_identity
from llm_weight_decoding.census import ANCHOR_REPO
from llm_weight_decoding.saved_artifacts import (
    CENSUS,
    read_products,
    recover_pool,
    run_directory,
)
from llm_weight_decoding.saved_comparison import compare_baseline
from llm_weight_decoding.splits import assign_lineage_splits


def example_pool():
    records = json.loads(CENSUS.read_text())["admitted"]
    revisions = {r["repo_id"]: r["commit_sha"] for r in records}
    candidates = sorted(
        r["repo_id"] for r in records
        if r["interface_format"] == "chat_instruct_compatible"
        and r["repo_id"] != ANCHOR_REPO
    )
    assigned = assign_lineage_splits(candidates, anchor=ANCHOR_REPO)
    pool = candidates[:30]
    splits = {k: assigned[k] for k in pool}
    train = [i for i, k in enumerate(pool) if splits[k] == "train"]
    ordered = [(k, revisions[k]) for k in (ANCHOR_REPO, *pool)]
    inputs = cache_identity(ordered, train, {}, {}, [1.0, 0.5, 0.1])
    return inputs, pool, splits, train


def test_screened_order_must_match_identity_and_baseline():
    inputs, pool, splits, train = example_pool()
    baseline = {"pool": pool, "splits": splits}
    result = recover_pool(inputs["pool_sha256"], baseline)
    assert result[:3] == (pool, splits, train)
    assert result[3] == [i for i, k in enumerate(pool) if splits[k] == "val"]
    for key, bad in (("pool", pool[::-1]), ("splits", {})):
        with TestCase().assertRaisesRegex(ValueError, "baseline"):
            recover_pool(inputs["pool_sha256"], {**baseline, key: bad})


def test_read_only_legacy_pins_and_manifest_consistency():
    with TemporaryDirectory(dir=Path(__file__).parent) as tmp:
        volume = Path(tmp)
        root = volume / "runs" / "sample"
        root.mkdir(parents=True)
        assert run_directory(volume, "sample") == root
        with TestCase().assertRaises(ValueError):
            run_directory(volume, "../sample")
        inputs = example_pool()[0]
        inputs.pop("solver_version")
        for name in ("behavioral_coords", "gram_bank_dense"):
            path = root / f"{name}.pt"
            path.write_bytes(b"abc")
            doc = {"inputs": inputs, "bytes": {path.name: 3}}
            manifest = root / f"{name}.manifest.json"
            manifest.write_text(json.dumps(doc))
        _, receipt = read_products(root)
        for item in root.iterdir():
            sha = hashlib.sha256(item.read_bytes()).hexdigest()
            assert receipt["first_read_content_sha256_pins"][item.name] == sha
            assert receipt["artifacts"][item.name]["bytes"] == item.stat().st_size
        doc["inputs"]["fit_sha256"] = "0" * 64
        manifest.write_text(json.dumps(doc))
        with TestCase().assertRaisesRegex(ValueError, "inconsistent cache identity"):
            read_products(root)
        assert manifest.is_file()


def test_replay_rejects_same_length_tampering_and_redirects():
    with TemporaryDirectory(dir=Path(__file__).parent) as tmp:
        root = Path(tmp)
        cache = WorkCache(root, example_pool()[0], False)
        path = root / "behavioral_coords.pt"
        path.write_bytes(b"abc")
        cache.finish("behavioral_coords", [path])
        assert read_products(root)[1]["first_read_content_sha256_pins"] == {}
        path.write_bytes(b"xyz")
        with TestCase().assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            read_products(root)
        path.unlink()
        path.symlink_to(root / "behavioral_coords.manifest.json")
        with TestCase().assertRaisesRegex(ValueError, "redirected"):
            read_products(root)


def test_compare_all_raw_trials_and_archived_gates():
    row = {"lambda": 1.0, "mean_m_ii": 0.2, "per_group": {"g": 0.2}}
    fit = {"lambda": 1.0, "inner_cv_mean_m_ii": 0.2, "trials": [row]}
    raw = {"m": [[0.1]], "action_error": {"row_mean": 2.0}}
    kinds = ("dense", "protected_tau0.5", "protected_tau1.0")
    report = {
        "raw_inner_cv_selection": dict.fromkeys(kinds, fit),
        "factorial_ablation": dict.fromkeys(kinds, {"val": {"raw_unscaled": raw}}),
    }
    archived = {"m": [[0.1 + 1e-11]], "action_error": {"decoder": 2.0}}
    baseline = {
        "inner_cv_selection": dict.fromkeys([*kinds[:2], "protected_tau1"], fit),
        "gates": {f"decoded_{k}": {"heldout": archived} for k in kinds[:2]},
    }
    result = compare_baseline(report, baseline)
    assert result["within_tolerance"] and result["max_abs_diff"] > 0
    last = result["dictionaries"][kinds[2]]
    assert last["inner_cv"]["trials"][0]["max_abs_diff"] == 0
    assert last["val"]["status"] == "unavailable_in_baseline_report"
    archived["action_error"]["decoder"] = 3.0
    result = compare_baseline(report, baseline)
    assert not result["within_tolerance"] and result["max_abs_diff"] == 1.0
