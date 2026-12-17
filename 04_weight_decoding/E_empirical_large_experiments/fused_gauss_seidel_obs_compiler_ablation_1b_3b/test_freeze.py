"""Counterexamples for reservation, replay and calibration."""

from __future__ import annotations

import json
import math
import shutil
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


def sealed_copy(source: Path, destination: Path) -> Path:
    return shutil.copytree(
        source,
        destination,
        ignore=shutil.ignore_patterns("heldout*", "__pycache__", ".*"),
    )


def test_sealed_copy_excludes_later_receipts(tmp_path: Path) -> None:
    source = tmp_path / "source"
    (source / "results").mkdir(parents=True)
    for name in [
        "heldout_commitment.sha256",
        "results/heldout.json",
        "results/heldout_commitment.sha256",
        "results/heldout_1.json",
        "results/screen.json",
    ]:
        (source / name).write_text("fixture")
    copy = sealed_copy(source, tmp_path / "copy")
    assert not list(copy.rglob("heldout*"))
    assert (copy / "results/screen.json").is_file()
    assert (source / "results/heldout.json").is_file()


@pytest.mark.parametrize("tamper", [False, True])
def test_reservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tamper: bool
) -> None:
    monkeypatch.setattr(custody, "state", lambda study: tmp_path)
    study = sealed_copy(HERE, tmp_path / HERE.name)
    store = Registry()
    vol = Disk(tmp_path / "lock.json", tamper)
    k = key(study)
    approved = {
        "binding": "a" * 64,
        "authorization": "human:7609d528-2952-4ff7-900c-12ad9efffa76",
    }
    claim = dict(approved, key=k, call="fc-A", input="in-A", task="ta-A")
    fields(claim)
    with pytest.raises(ValueError):
        reserve(study, store, vol, claim, approved["binding"])
    assert k not in store
    store[k + ":approval"] = {
        k: claim[k] for k in ("key", "binding_sha256", "authorization_sha256")
    }
    if tamper:
        with pytest.raises(ValueError, match="reload"):
            reserve(study, store, vol, claim, approved["binding"])
    else:
        reserve(study, store, vol, claim, approved["binding"])
    assert store[k] == claim
    with pytest.raises(ValueError):
        reserve(study, store, vol, claim, approved["binding"])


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
    monkeypatch.setattr(
        custody,
        "verify",
        lambda study: {"reserved_stock_floors": {"0/base": {"task": 0.25}}},
    )
    monkeypatch.setattr(custody, "layout", lambda study: {"0/base": True})
    (tmp_path / "results").mkdir()
    from test_reserved import synthetic

    (tmp_path / "reserved_prose.txt").write_text("one\ntwo\n")
    ids = list(range(64))
    (tmp_path / "splits.json").write_bytes(
        custody.encode({"reserved": {"indices": {"task": [5]}, "rollout_indices": ids}})
    )
    binding = tmp_path / "scorer_binding.json"
    binding.write_text("{}")
    claim = {
        "key": key(tmp_path),
        "binding": custody.digest(binding),
        "authorization": "human:7609d528-2952-4ff7-900c-12ad9efffa76",
        "call": "fc-ABC",
        "arm_authorizations": {"0/base": "b" * 64},
        "task": "ta-DEF",
        "input": "in-GHI",
    }
    fields(claim)
    data = {
        "claim": claim,
        "lock": dict(claim, claim_sha256=custody.commitment(claim)),
        "worker_calls": {"0/base": "fc-Worker"},
        "paired": {},
        "retention": {"0/base": synthetic(ids, ["one", "two"])},
        "scores": {"0/base": {"task": {"items": {"5": 1}, "score": 1.0}}},
    }
    path = tmp_path / "results/heldout.json"
    path.write_bytes(custody.encode(data))
    authority = custody.commitment(data)
    custody.replay(tmp_path, authority)
    with pytest.raises(ValueError, match="commitment"):
        custody.replay(tmp_path, None)
    (tmp_path / "results/heldout_commitment.sha256").write_text(authority + "\n")
    custody.replay(tmp_path, None)
    with pytest.raises(ValueError, match="Conflicting"):
        custody.replay(tmp_path, "0" * 64)
    changed = custody.read(path)
    changed["retention"]["0/base"]["eos_count"] -= 1
    path.write_bytes(custody.encode(changed))
    (tmp_path / "results/heldout_commitment.sha256").write_text(
        custody.commitment(changed)
    )
    with pytest.raises(ValueError, match="retention summary"):
        custody.replay(tmp_path, None)
    (tmp_path / "results/heldout_commitment.sha256").write_text(authority)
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
            claim.pop("authorization").encode()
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


@pytest.mark.parametrize(
    "field", ["owner_id", "authorization_sha256", "binding_sha256"]
)
def test_claim_fields(field: str) -> None:
    claim: Row = {
        "key": key(HERE),
        "binding": "a" * 64,
        "authorization": "human:7609d528-2952-4ff7-900c-12ad9efffa76",
        "input": "in-X",
        "call": "fc-Y",
        "task": "ta-Z",
    }
    fields(claim)
    custody.verify_claim(HERE, claim, claim["binding"])
    claim[field] = "0" * 64
    with pytest.raises(ValueError):
        custody.verify_claim(HERE, claim, claim["binding"])


def test_sign_probability_and_bootstrap() -> None:
    a = {str(i): 0 for i in range(8)}
    b = {key: 1 for key in reversed(a)}
    stats = custody.paired_stats(a, b)
    assert stats["two_sided_exact_sign_p"] == 2 / 256
    assert stats["lower_99"] == 1
    assert custody.paired_stats(b, a)["lower_99"] == -1


def test_open_screen() -> None:
    custody.verify_screen(HERE)
    assert list(layout(HERE))[:2] == ["1/base", "2/base"]


def test_language_filters(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from qwen import banks
    from qwen.harness import read_language

    monkeypatch.setattr(
        banks, "records", lambda task: [{"question": "A"}, {"question": "B"}]
    )
    task = "gsm8k_cot"
    metric = "exact_match,flexible-extract"
    (tmp_path / "results.json").write_bytes(
        custody.encode({"results": {task: {metric: 0.5}}})
    )
    samples = [
        {
            "filter": f,
            "doc_id": i,
            "doc": {"question": "AB"[i]},
            "exact_match": int(i == 0 and f == "flexible-extract"),
        }
        for i in [1, 0]
        for f in ["strict-match", "flexible-extract"]
    ]
    path = tmp_path / "samples.jsonl"
    path.write_text("".join(json.dumps(s) + "\n" for s in samples))
    result = read_language(tmp_path, {task: [0, 1]}, task, task, {})
    assert result["items"] == {"0": 1, "1": 0}
    path.write_text(path.read_text() + json.dumps(samples[-1]) + "\n")
    with pytest.raises(ValueError, match="Duplicate"):
        read_language(tmp_path, {task: [0, 1]}, task, task, {})


def test_direct_solve_preserves_protected_span() -> None:
    from experiment import DirectReadout

    rng = torch.Generator().manual_seed(52)
    x = torch.randn(48, 12, generator=rng, dtype=torch.float64)
    g = torch.randn(3, 12, generator=rng, dtype=torch.float64)
    error = torch.randn(48, 3, generator=rng, dtype=torch.float64)
    head = torch.randn(3, 8, generator=rng, dtype=torch.float64)
    result = DirectReadout().polish(x, g, error, head)
    assert float((g @ result).abs().max()) < 1e-8
    assert (error - x @ result @ head.T).norm() < error.norm()


@pytest.mark.parametrize("index", [1, 2])
def test_reserved_sampling_margin(index: int) -> None:
    stock = custody.read(HERE / "results" / f"{index}_base.json")
    limits = custody.reserved_floors(HERE, stock)
    for t, v in stock["scores"].items():
        assert 0 <= limits[t] <= 0.65 * v["score"]
        p = v["score"]
        n = len(custody.read(HERE / "splits.json")["reserved"]["indices"][t])
        margin = p - 3.5 * math.sqrt(p * (1 - p) / n)
        assert limits[t] <= max(0.0, margin)
        if margin > 0 and sum(v["items"].values()) > 2:
            assert limits[t] > 0
        if sum(v["items"].values()) <= 2:
            assert limits[t] == 0
    custody.check_reserved_stock({t: {"score": f} for t, f in limits.items()}, limits)
    with pytest.raises(ValueError, match="collapsed"):
        custody.check_reserved_stock({t: {"score": 0} for t in limits}, limits)


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("token_min", 10),
        ("token_overlap_counts", [0, 0, 0, 1]),
        ("id_overlap_count", 1),
        ("max_dense_benchmark", 0.85),
        ("max_dense_development", 0.50),
        ("max_normalized_development", 0.50),
        ("max_prose_benchmark", 0.50),
        ("max_sim", 0.50),
        ("max_lexical", 0.50),
        ("ast_overlap_count", 1),
        ("banks", {}),
    ],
)
def test_reserved_gates(tmp_path: Path, field: str, bad: object) -> None:
    study = sealed_copy(HERE, tmp_path / HERE.name)
    path = study / "confirmation/overlap.json"
    audit = custody.read(path)
    audit["reserved"][field] = bad
    path.write_bytes(custody.encode(audit))
    with pytest.raises(ValueError):
        custody.verify_screen(study)


def test_reserved_exhaustion_and_archived_ids(tmp_path: Path) -> None:
    study = sealed_copy(HERE, tmp_path / HERE.name)
    panel = custody.read(study / "splits.json")
    assert {k: len(v) for k, v in panel["reserved"]["indices"].items()} == {
        "gsm8k_cot": 16,
        "math_500": 16,
        "arc_challenge": 16,
        "ifeval": 16,
        "mbpp": 1,
    }
    audit_path = study / "confirmation/overlap.json"
    audit = custody.read(audit_path)
    audit["reserved"]["selection"]["mbpp"]["examined"] -= 1
    audit_path.write_bytes(custody.encode(audit))
    with pytest.raises(ValueError, match="incomplete draw"):
        custody.verify_screen(study)
    shutil.copyfile(HERE / "confirmation/overlap.json", audit_path)
    archive = custody.read(study / "historical/prior_confirmation/splits.json")
    panel["reserved"]["indices"]["mbpp"][0] = archive["reserved"]["indices"]["mbpp"][0]
    (study / "splits.json").write_bytes(custody.encode(panel))
    proof = custody.read(study / "confirmation/screen.json")
    proof["splits_sha256"] = custody.digest(study / "splits.json")
    (study / "confirmation/screen.json").write_bytes(custody.encode(proof))
    with pytest.raises(ValueError, match="Duplicate item"):
        custody.verify_screen(study)
