"""Mechanism, matched control, family statistics and fail-closed checks."""

from pathlib import Path
import json
import pytest
import torch
from analysis_plan import interval, AE, POOL, MID, LINE
from bank import BANK, REVISION, OPTIONS, STAGES
from constructors import (
    BehavioralManifoldAutoencoder,
    Router,
    rollout,
    forward,
    consensus,
    seed_mean,
)
from panel import Query, development, _panel, SPLITS
from purification import verified
from stage2_scorer.evaluate_heldout import authorize, reserve
from score_frozen import check_layout, sha, verify_files


def test_roster_and_alphabet() -> None:
    assert len(set(BANK)) == 24 and len(REVISION) == 40
    assert set(len(o.encode()) for o in OPTIONS) == {1}
    assert list(STAGES.values()) == [4, 32, 60, 88]


def test_split_and_verifier_gate() -> None:
    groups = [set(v) for v in SPLITS.values()]
    assert sum(map(len, groups)) == len(set.union(*groups))
    rows = development("probe") + development("fit")
    assert len(verified(rows)) == 384
    val = development("validation")
    assert not {r.query.text for r in rows}.intersection(r.query.text for r in val)
    with pytest.raises(ValueError):
        verified(val)
    with pytest.raises(ValueError):
        development("heldout")
    with pytest.raises(PermissionError):
        _panel("heldout")


class Planted(Router):
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def logits(self, texts: list[str]) -> torch.Tensor:
        self.calls.append(texts)
        return torch.tensor(
            [[int(t.startswith("a")), int(t.startswith("b"))] for t in texts]
        )


def test_prefix_handoff() -> None:
    q = [
        Query("full", "a" if j % 2 else "b", "b{x}" if j % 2 else "a{x}")
        for j in range(16)
    ]
    first = torch.zeros(16, 2, 4)
    second = torch.zeros(16, 4, 2, 4)
    for j in range(16):
        first[j, 1 - j % 2, 2] = 1
        second[j, 2, j % 2, 3] = 1
    r = Planted()
    x, y, _ = rollout(q, first, second, r)
    assert x.eq(2).all() and y.eq(3).all()
    assert all(t.endswith("2") for t in r.calls[1])
    _, control, _ = rollout(q, first, second, r, True)
    assert control.eq(3).sum() < 16 and len(r.calls) == 4
    assert [len(row) for row in r.calls] == [16] * 4


def test_identical_orbit_and_seed_equivariance() -> None:
    x = torch.randn(3, 1, 4).expand(-1, 24, -1)
    fused, _ = consensus(torch.zeros(3, 24), x, x)
    assert torch.allclose(fused, x[:, 0], atol=1e-6)
    assert torch.equal(seed_mean(x), x)
    assert torch.equal(forward(x, x), torch.zeros(3))


def test_no_future_and_planted_kl() -> None:
    model = BehavioralManifoldAutoencoder(8)
    with pytest.raises(ValueError):
        model.forecast(torch.zeros(24, 3, 8), torch.zeros(4, 24, 3, 4))
    rows = [
        dict(family=str(i), composite=False, kl={AE: 0.0, LINE: 0.2, MID: 0.1})
        for i in range(4)
    ]
    assert interval(rows, "C", AE, 50)["lower"] == pytest.approx(0.1)
    for i, r in enumerate(rows):
        r.update(correct={POOL: 1}, donors=[i % 2, 1 - i % 2])
    assert interval(rows, "A", POOL, 1000)["lower"] == 0
    with pytest.raises(ValueError):
        check_layout(rows)


class FakeClaims:
    taken = False

    def put(self, key: str, value: dict[str, str], *, skip_if_exists: bool) -> bool:
        assert skip_if_exists
        if self.taken:
            return False
        self.taken = True
        return True


def test_fail_closed(tmp_path: Path) -> None:
    valid = "a" * 64
    with pytest.raises(ValueError):
        authorize("b" * 64, "human:fixture", valid)
    with pytest.raises(PermissionError):
        authorize(valid, "", valid)
    authorize(valid, "human:fixture", valid)
    claims = FakeClaims()
    lock = tmp_path / "lock"
    reserve(claims, lock, {"nonce": "fixture"})
    assert json.loads(lock.read_bytes()) == {"nonce": "fixture"}
    with pytest.raises(FileExistsError):
        reserve(FakeClaims(), lock, {})
    with pytest.raises(FileExistsError):
        reserve(claims, tmp_path / "second", {})
    before = sha(lock)
    lock.write_text("corrupt")
    with pytest.raises(ValueError):
        verify_files(tmp_path, {"lock": before})
