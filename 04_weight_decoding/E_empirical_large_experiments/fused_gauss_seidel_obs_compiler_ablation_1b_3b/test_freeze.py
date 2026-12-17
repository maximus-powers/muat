"""Counterexamples for reservation, replay and calibration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn

from qwen import custody
from qwen.custody import HERE, Row, key, layout, reserve
from qwen.retention import admitted
from receiver import expand


class Registry(dict[str, Any]):
    def contains(self, name: str) -> bool:
        return name in self

    def put(self, name: str, value: Any, *, skip_if_exists: bool) -> bool:
        if name in self and skip_if_exists:
            return False
        self[name] = value
        return True


class Disk:
    def __init__(self, lock: Path, tamper: bool) -> None:
        self.lock = lock
        self.tamper = tamper
        self.committed = False

    def commit(self) -> None:
        assert self.lock.is_file()
        self.committed = True

    def reload(self) -> None:
        assert self.committed
        if self.tamper:
            self.lock.write_bytes(b"{}")


@pytest.mark.parametrize("tamper", [False, True])
def test_reservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tamper: bool
) -> None:
    monkeypatch.setattr(custody, "state", lambda study: tmp_path)
    store = Registry()
    vol = Disk(tmp_path / "lock.json", tamper)
    k = key(HERE)
    approved = {
        "binding": "a" * 64,
        "authorization": "human:7609d528-2952-4ff7-900c-12ad9efffa76",
    }
    claim = dict(approved, key=k, call="fc-A", input="in-A", task="ta-A")
    fields(claim)
    with pytest.raises(ValueError):
        reserve(HERE, store, vol, claim, approved["binding"])
    assert k not in store
    store[k + ":approval"] = approved
    if tamper:
        with pytest.raises(ValueError, match="reload"):
            reserve(HERE, store, vol, claim, approved["binding"])
    else:
        reserve(HERE, store, vol, claim, approved["binding"])
    assert store[k] == claim
    with pytest.raises(ValueError):
        reserve(HERE, store, vol, claim, approved["binding"])


def test_complete_matrix_and_splits() -> None:
    assert len(layout(HERE)) == 36
    with pytest.raises(ValueError, match="Incomplete"):
        custody.validate(HERE, {})
    panel = json.loads((HERE / "splits.json").read_bytes())
    assert len(panel["fit"]["indices"]["train"]) == 256
    for task, ids in panel["open"]["indices"].items():
        assert set(ids).isdisjoint(panel["reserved"]["indices"][task])
    for split in ["fit", "selection", "covariance", "calibration", "reserved"]:
        scan = panel[split]["screen"]
        assert scan["max_sim"] < scan["tau_decontam"]
        assert all(v == 0 for k, v in scan.items() if k.endswith("_count"))


def test_dual_veto() -> None:
    base: Row = {"ppl": 1.0, "count": 64, "eos_rate": 0.8, "repetition_rate": 0.1}
    assert admitted(base, dict(base, ppl=1.005, eos_rate=0.79))
    for field, value in [
        ("ppl", 1.0101),
        ("count", 63),
        ("eos_rate", 0.789),
        ("repetition_rate", 0.111),
    ]:
        assert not admitted(base, {**base, field: value})
    incomplete = dict(base, eos_rate=0.49)
    assert not admitted(incomplete, incomplete)


def test_export_preserves_split_read() -> None:
    layer: Any = nn.Module()
    layer.gate_proj = nn.Linear(4, 8, bias=False)
    layer.up_proj = nn.Linear(4, 8, bias=False)
    layer.down_proj = nn.Linear(8, 4, bias=False)
    x = torch.randn(5, 4)
    ix = torch.tensor([1, 3])
    plus = layer.up_proj.weight[ix] + 0.04 * layer.up_proj.weight[ix + 1]
    delta = torch.randn(2, 4)

    def run() -> torch.Tensor:
        y: torch.Tensor = layer.down_proj(
            nn.functional.silu(layer.gate_proj(x)) * layer.up_proj(x)
        )
        return y

    expected = (
        run() + (nn.functional.silu(layer.gate_proj(x)[:, ix]) * (x @ plus.T)) @ delta
    )
    expand(layer, ix, plus, delta)
    torch.testing.assert_close(expected, run(), atol=1e-6, rtol=1e-5)


def test_authenticated_replay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(custody, "verify", lambda study: {})
    monkeypatch.setattr(custody, "layout", lambda study: {"0/base": True})
    (tmp_path / "results").mkdir()
    binding = tmp_path / "scorer_binding.json"
    binding.write_text("{}")
    claim = {
        "key": key(tmp_path),
        "binding": custody.digest(binding),
        "authorization": "human:7609d528-2952-4ff7-900c-12ad9efffa76",
        "call": "fc-ABC",
        "task": "ta-DEF",
        "input": "in-GHI",
    }
    fields(claim)
    data = {"claim": claim, "scores": {"0/base": {}}}
    path = tmp_path / "results/heldout.json"
    path.write_bytes(custody.encode(data))
    authority = custody.commitment(data)
    custody.replay(tmp_path, authority)
    with pytest.raises(ValueError, match="commitment"):
        custody.replay(tmp_path, None)
    claim["call"] = "fc-XYZ"
    path.write_bytes(custody.encode(data))
    with pytest.raises(ValueError, match="commitment"):
        custody.replay(tmp_path, authority)


def test_zero_subtask_blocks_entire_freeze(tmp_path: Path) -> None:
    results = tmp_path / "results"
    results.mkdir()
    stock = results / "stock_0.json"
    stock.write_bytes(
        custody.encode(
            {
                "scores": {
                    "gsm8k_cot": {"score": 0.75},
                    "arc_challenge": {"score": 0.0},
                }
            }
        )
    )
    assert custody.failed_stock(tmp_path) == {"stock_0.json": ["arc_challenge"]}
    with pytest.raises(ValueError, match="Stock floor"):
        custody.manifest(tmp_path)


def fields(claim: Row) -> None:
    import hashlib
    from uuid import uuid4

    claim.update(
        owner_id=str(uuid4()),
        authorization_sha256=hashlib.sha256(
            claim["authorization"].encode()
        ).hexdigest(),
        binding_sha256=claim["binding"],
    )


def test_items() -> None:
    from qwen.harness import paired

    a = paired([1, 3], {3: 1, 1: 0}, 0.5)
    assert custody.paired_stats(a, a)["two_sided_exact_sign_p"] == 1
    with pytest.raises(ValueError):
        paired([1, 3], {3: 1, 1: 0}, 1.0)
    with pytest.raises(ValueError):
        custody.paired_stats(a, {"1": 1})


def test_packages() -> None:
    assert len(custody.package_inventory(HERE)) == 93
    assert len(custody.package_inventory(HERE, nested=True)) == 9
