"""Scalar objective and input provenance checks using only the standard library."""

from __future__ import annotations

from math import isclose, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory

from llm_weight_decoding.cache import WorkCache, cache_identity
from llm_weight_decoding.calibration import (
    lineage_weights,
    oracle_bounds,
    rms_gain,
    row_losses,
    shared_gain,
    summarize,
)


def test_lineages_contribute_equal_mass_and_rowwise_bounds():
    groups = ["a", "a", "b"]
    assert lineage_weights(groups) == [0.25, 0.25, 0.5]
    bounds = oracle_bounds([2, 1, 0], [0.5, -1, 1])
    assert bounds == [0.75, 1.0, 1.0]
    result = summarize(bounds, groups)
    assert result["lineage_mean"] == 0.9375
    assert result["row_mean"] == 2.75 / 3
    assert result["per_group"] == {"a": 0.875, "b": 1.0}


def test_shared_gain_is_the_nonnegative_minimum():
    groups = ["a", "b", "a"]
    ratios, cosines = [2, 1, 3], [1, 0.5, -0.5]
    gain = shared_gain(ratios, cosines, groups)
    assert isclose(gain, 0.375 / 3.75)

    def objective(s):
        return summarize(row_losses(ratios, cosines, s), groups)["lineage_mean"]

    for offset in [-0.1, -1e-4, 1e-4, 1, 10]:
        assert objective(gain) < objective(gain + offset)
    assert shared_gain([1, 1], [-1, -0.1], ["a", "b"]) == 0
    assert shared_gain([0], [1], ["a"]) == 0
    assert shared_gain([1e-16], [1], ["a"]) == 0


def test_rms_restoration_uses_equal_lineage_mass():
    groups = ["a", "a", "b"]
    assert isclose(rms_gain([1, 1, 2], [2, 2, 3], groups), sqrt(6.5 / 2.5))


def test_cache_invalidates_changed_model_split_prompt_response_and_dictionary():
    inputs = [
        [("anchor", "abc"), ("first", "def"), ("second", "ghi")],
        [0],
        {"code": [{"prompt": "p", "response": "a"}]},
        {"math": [{"prompt": "q", "response": "b"}]},
        [1.0, 0.5, 0.1],
    ]
    key = cache_identity(*inputs)
    assert key["solver_version"]
    assert all(len(v) == 64 for k, v in key.items() if k.endswith("_sha256"))
    replacements = [
        [("anchor", "new"), *inputs[0][1:]],
        [1],
        {"code": [{"prompt": "new", "response": "a"}]},
        {"math": [{"prompt": "q", "response": "new"}]},
        [2.0],
    ]
    for i, replacement in enumerate(replacements):
        changed = inputs.copy()
        changed[i] = replacement
        assert cache_identity(*changed) != key


def test_cache_requires_explicit_reuse_and_complete_matching_files():
    with TemporaryDirectory(dir=Path(__file__).parent) as tmp:
        root = Path(tmp)
        paths = [root / "one", root / "two"]
        key = {"pool_sha256": "abc"}
        cache = WorkCache(root, key, True)
        for p in paths:
            p.write_bytes(b"payload")
        assert not cache.ready("grams", paths)
        cache.finish("grams", paths)
        assert cache.ready("grams", paths)
        assert not WorkCache(root, key, False).ready("grams", paths)
        cache.finish("grams", paths)
        assert not WorkCache(root, {}, True).ready("grams", paths)
        cache.finish("grams", paths)
        paths[1].write_bytes(b"truncated file")
        assert not cache.ready("grams", paths)
        cache.finish("grams", paths)
        paths[0].unlink()
        assert not cache.ready("grams", paths)


def test_cache_checks_bytes_and_directory_members_without_invalidating_on_read():
    import hashlib
    import json

    with TemporaryDirectory(dir=Path(__file__).parent) as tmp:
        root = Path(tmp)
        cache = WorkCache(root, {}, True)
        folder = root / "data"
        folder.mkdir()
        path = folder / "a"
        path.write_bytes(b"abc")
        cache.finish("single", [path])
        manifest = root / "single.manifest.json"
        saved = json.loads(manifest.read_text())
        assert saved["output_sha256"] == hashlib.sha256(b"abc").hexdigest()
        cache.finish("folder", [folder])
        assert cache.has("folder", [folder])
        path.write_bytes(b"def")
        assert not cache.has("single", [path]) and manifest.exists()
        assert not cache.has("folder", [folder])
        path.write_bytes(b"abc")
        path.rename(folder / "b")
        assert not cache.has("folder", [folder])
