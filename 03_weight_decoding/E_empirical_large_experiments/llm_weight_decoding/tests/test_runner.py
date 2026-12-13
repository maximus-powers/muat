"""Exercise the development lock and persisted Gram banks on synthetic data."""

from __future__ import annotations

import json
from unittest.mock import Mock

import torch

from llm_weight_decoding import development, runner
from llm_weight_decoding.cache import WorkCache
from llm_weight_decoding.smoke import synthetic_bank


def test_cached_gram_bank_round_trip(tmp_path, monkeypatch):
    bank, _, _ = synthetic_bank(n=8)
    build = Mock(return_value=bank)
    monkeypatch.setattr(runner, "build_gram_bank", build)
    source = runner.AtomSource(None, [], [])
    source.fallbacks = [{"layer": 5, "ridge": 0.1}]
    cache = WorkCache(tmp_path, {"pool_sha256": "abc"}, False)
    runner.cached_bank(cache, source, [], None)
    reuse = WorkCache(tmp_path, cache.identity, True)
    source.fallbacks = []
    loaded = runner.cached_bank(reuse, source, [], None)
    assert source.fallbacks == [{"layer": 5, "ridge": 0.1}]
    build.assert_called_once()
    assert loaded.names == bank.names
    for key in ("G", "H", "T"):
        assert torch.equal(getattr(loaded, key), getattr(bank, key))


def test_development_lock_stops_even_with_passing_gates(tmp_path, monkeypatch):
    cfg = runner.RunConfig(
        census=tmp_path / "census.json", cache_dir=tmp_path, work_dir=tmp_path,
        n_probe=1, ridge=(0.1,), stop_before_test=True,
    )
    bank, b, _ = synthetic_bank(n=16, p=4)
    pool = [f"group{i}/model" for i in range(16)]
    repos = [runner.ANCHOR_REPO, *pool]
    recs = {r: {"commit_sha": str(i)} for i, r in enumerate(repos)}
    split = dict(zip(pool, ["train"] * 8 + ["val"] * 6 + ["test"] * 2, strict=True))
    screen = {
        "pool": pool, "split_of": split, "dirs": dict.fromkeys(pool, tmp_path),
        "anchor_dir": tmp_path, "anchor": None, "screens": {}, "tokenizer_checks": {},
        "splits_before_screen": split, "group_counts_before_screen": {},
        "group_counts": {},
    }
    sets = {
        "probe": dict.fromkeys(runner.DOMAINS, []), "fit": {},
        "n_exposed_ids": 0, "exposed_stem_digests": [], "n_exposed_stem_digests": 0,
        "sizes": {"test": 640}, "test": {"manifest_sha256": "sealed"},
        "dev": {"manifest_sha256": "dev"},
    }
    for name, value in {
        "load_pool": (recs, pool), "screen_pool": screen, "load_tokenizer": None,
        "build_prompt_sets": sets, "SafetensorsReader": None, "compute_coordinates": b,
        "compute_covariances": object(), "cached_bank": bank,
    }.items():
        monkeypatch.setattr(runner, name, Mock(return_value=value))
    forbidden = Mock(side_effect=AssertionError("opened held-out evaluation"))
    for name in ("capability_study", "ifeval_checker", "score_panel", "study_b"):
        monkeypatch.setattr(runner, name, forbidden)
    monkeypatch.setattr(
        development, "freeze_and_gate",
        Mock(return_value={"gate": {"passed": True}, "output_gain": 1.0}),
    )
    report = runner.run(cfg, forbidden)
    assert report["evaluation"]["status"] == "stopped_before_test"
    assert all(report["gate_passed"].values())
    assert set(report["factorial_ablation"]) == {
        "dense", "protected_tau1.0", "protected_tau0.5", "protected_tau2.0",
    }
    saved = json.loads((tmp_path / "report.json").read_text())
    assert saved["test_manifest_sha256"] == "sealed"
    assert saved["development_split_role"] == "development_reused_after_v0_1_diagnosis"
    forbidden.assert_not_called()
