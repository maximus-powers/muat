"""Exercise the shared custody code without contacting a register."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
from weight_decoding.realistic_harness_contract import MERGE_METHODS

from blueprint import efficiency

sys.path.insert(
    1,
    str(
        Path(__file__).resolve().parent.parent
        / "pareto_pilot_track_a_frozen_vocab_3b_8b_unmodified_harness"
    ),
)
from pilot.custody import A, B


class Register(dict[str, Any]):
    def contains(self, k: str) -> bool:
        return k in self

    def put(self, k: str, value: Any, *, skip_if_exists: bool) -> bool:
        assert skip_if_exists
        if k in self:
            return False
        self[k] = value
        return True


class Volume:
    def __init__(self) -> None:
        self.log: list[str] = []

    def commit(self) -> None:
        self.log.append("commit")

    def reload(self) -> None:
        self.log.append("reload")


@pytest.mark.parametrize("study", [A, B])
def test_single_use(study: str, tmp_path: Path) -> None:
    from pilot.custody import inventory, key, reloaded_worker, reserve, sha

    claims = Register(confirmation={"owner_id": "previous"})
    folder = tmp_path / "stage2"
    checkpoint = tmp_path / "weights"
    checkpoint.mkdir()
    for name in ("tokenizer.json", "model.safetensors", "config.json"):
        (checkpoint / name).write_bytes(b"model")
    files = {p.name: sha(p) for p in checkpoint.iterdir()}
    vol = Volume()
    binding = "b" * 64
    k = key(study)
    assert k == study + ":modern_11suite_v1:stage2"
    record = {
        "key": k,
        "binding_sha256": binding,
        "owner_id": "in-123",
        "call_id": "fc-123",
        "authorization_sha256": "c" * 64,
    }
    assert not any(inventory(study, claims, folder).values())
    approval = {(k, binding): "c" * 64}
    with pytest.raises(PermissionError):
        reserve(study, vol, claims, {}, folder, record, binding, checkpoint, files)
    assert k not in claims
    commitment = reserve(
        study, vol, claims, approval, folder, record, binding, checkpoint, files
    )
    assert vol.log == ["commit", "reload"]
    lock = folder / "lock.json"
    persisted = lock.read_bytes()
    assert json.loads(persisted) == {**record, "claim_sha256": commitment}
    for field in (
        "key",
        "owner_id",
        "authorization_sha256",
        "binding_sha256",
        "claim_sha256",
    ):
        lock.write_text(
            json.dumps(
                {**json.loads(persisted), field: "altered"},
                sort_keys=True,
                separators=(",", ":"),
            )
            + "\n"
        )
        with pytest.raises(PermissionError):
            reloaded_worker(
                study,
                vol,
                claims,
                folder,
                record,
                binding,
                commitment,
                checkpoint,
                files,
            )
        lock.write_bytes(persisted)
    with pytest.raises(FileExistsError):
        reserve(
            study, vol, claims, approval, folder, record, binding, checkpoint, files
        )
    with pytest.raises(PermissionError):
        reloaded_worker(
            study, vol, claims, folder, record, binding, "0" * 64, checkpoint, files
        )
    (checkpoint / "model.safetensors").write_bytes(b"drift")
    with pytest.raises(ValueError, match="Checkpoint drift"):
        reloaded_worker(
            study, vol, claims, folder, record, binding, commitment, checkpoint, files
        )
    (folder / "lock.json").write_text("{}")
    with pytest.raises(PermissionError):
        reloaded_worker(
            study, vol, claims, folder, record, binding, commitment, checkpoint, files
        )


def test_comparisons() -> None:
    assert efficiency(0.5, 2, 4) == {
        "accuracy_per_parameter": 0.25,
        "accuracy_per_flop": 0.125,
    }
    with pytest.raises(ValueError):
        efficiency(0.5, 0, 1)
    HERE = Path(__file__).resolve().parent
    files = list((HERE / "mergekit" / "1.5B").glob("*.yaml"))
    assert {p.stem for p in files} == MERGE_METHODS
    for path in files:
        spec = json.loads(path.read_text())
        assert spec["merge_method"] == path.stem
        assert len(spec["models"]) == 2


def test_native_blueprint(tmp_path: Path) -> None:
    import torch
    from transformers import AutoModelForCausalLM, Qwen2Config, Qwen2ForCausalLM

    from blueprint import allocate

    torch.manual_seed(17)
    model = Qwen2ForCausalLM(
        Qwen2Config(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=100,
        )
    ).eval()
    candidate = allocate(model, [0.2, 0.4, 0.1, 0.8], 1, 16)
    assert candidate.config.active_intermediate_sizes == [72, 72, 68, 80, 80]
    candidate.save_pretrained(tmp_path)
    loaded = AutoModelForCausalLM.from_pretrained(
        tmp_path, trust_remote_code=False
    ).eval()
    ids = torch.arange(16)[None]
    with torch.inference_mode():
        torch.testing.assert_close(loaded(ids).logits, candidate(ids).logits)


def test_inventory_ignores_only_retired_custody(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock

    import modal
    from pilot.custody import RESOURCES, VERSION, key

    import collect
    import develop
    from execution import APPROVALS, KEY

    retired = key(B)
    approvals = {(retired, "manifest", "binding"): "approved"}
    claims = Register({retired: {}, retired + ":execution": {}})
    registers = {APPROVALS: approvals, RESOURCES[B][1]: claims}
    monkeypatch.setattr(modal.Dict, "from_name", lambda name, **_: registers[name])
    folder = f"{VERSION}/stage2"
    volume = Mock()
    volume.listdir.side_effect = lambda path, **_: [
        SimpleNamespace(path=name)
        for name in {
            "/": [VERSION],
            VERSION: [folder],
            folder: [f"{folder}/lock.json", f"{folder}/execution.json"],
        }[path]
    ]
    monkeypatch.setattr(modal.Volume, "from_name", Mock(return_value=volume))
    readback = Mock()
    monkeypatch.setattr(collect, "_readback", readback)
    monkeypatch.setattr(sys, "argv", ["develop.py", "--inventory"])

    develop.main()
    readback.assert_called_once_with(develop.STUDY)
    with pytest.raises(PermissionError, match="Nonempty custody"):
        collect.collect(develop.STUDY)
    approvals[KEY, "manifest", "binding"] = "approved"
    with pytest.raises(PermissionError, match="Nonempty custody"):
        develop.main()
    del approvals[KEY, "manifest", "binding"]
    claims[KEY] = {}
    with pytest.raises(PermissionError, match="Nonempty custody"):
        develop.main()
    readback.assert_called_once()
