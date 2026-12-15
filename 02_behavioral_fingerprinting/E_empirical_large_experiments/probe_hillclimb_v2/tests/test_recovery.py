"""Isolated tokenizer metadata and fatal integrity checks."""

import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import extract_multichannel_mps as runner


def test_legacy_assets_only(tmp_path, monkeypatch):
    from transformers import AutoConfig, AutoTokenizer

    payload = b"local"
    item = {"size": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
    row = {
        "index": 1,
        "entry_sha256": "entry",
        "model_type": "local",
        "files": {
            k: item
            for k in (*runner.FILES, "model.safetensors", "generation_config.json")
        },
    }

    def download(subset, folder):
        assert set(subset["files"]) == runner.FILES
        for name in subset["files"]:
            (folder / name).write_bytes(payload)

    def load(folder, **opts):
        assert not opts["trust_remote_code"] and opts["local_files_only"]
        return SimpleNamespace(
            vocab_size=256,
            model_type="local",
            bos_token_id=1,
            unk_token_id=None,
            encode=lambda t, **kw: list(t.encode()),
            decode=lambda ids, **kw: bytes(ids).decode(),
        )

    monkeypatch.setattr(runner, "download", download)
    monkeypatch.setattr(AutoConfig, "from_pretrained", load)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", load)
    assert runner.charge(row, True)["charged_bytes"] == len(payload) * len(runner.FILES)
    result = runner.legacy(row, tmp_path)
    runner.validate_sidecar(result, row)
    assert result["legacy_verified"] and all(result["target_valid"])
    assert not list(tmp_path.iterdir())

    def missing(*args, **kwargs):
        raise ValueError("unavailable")

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", missing)
    result = runner.legacy(row, tmp_path)
    runner.validate_sidecar(result, row)
    assert not result["legacy_verified"] and not any(result["target_valid"])
    assert not list(tmp_path.iterdir())
    monkeypatch.setattr(runner, "download", missing)
    with pytest.raises(ValueError, match="unavailable"):
        runner.legacy(row, tmp_path)
    assert not list(tmp_path.iterdir())


def test_amendment_matches_sources():
    spec = runner.amendment()
    assert spec["epochs"] == {"1": runner.sources(), "2": runner.current_sources()}
    assert spec["prefix_bytes"] == 2_188_908_972
    assert spec["legacy_maps"] == {
        "json": "f00a6829ffcb5908679733694f98e16169d8a377ff53a485417a75de56f129e4",
        "npz": "393445532816223b18d5843c562140c493ae3e0c1411dae682c150471523a46e",
    }
