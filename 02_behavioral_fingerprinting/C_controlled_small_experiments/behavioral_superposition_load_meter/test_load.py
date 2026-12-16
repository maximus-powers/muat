"""Development data and fail-closed checks only. No cloud calls."""

import hashlib
import json
from pathlib import Path

import pytest
import torch

from analysis_load import bootstrap, paired, select
from meters import D, queries, spectrum
from planted import scale_error, support, train
from score_frozen import BINDING, RESULTS, ROOT, authorize, digest, validate, verify


def test_disjoint_queries() -> None:
    x = queries()
    assert len(set(map(tuple, x.tolist()))) == len(x)
    flips = x[:128, None, :] * (1 - 2 * torch.eye(D))
    others = set(map(tuple, x[128:].tolist()))
    assert others.isdisjoint(map(tuple, flips.flatten(0, 1).tolist()))


def test_matched_control() -> None:
    torch.set_num_threads(1)
    low = train(3100, 0.5, True)
    clean = train(3100, 0.5, False)
    high = train(3100, 4.0, False)
    x = queries()[:1024]
    y, h = low.forward(x)
    assert support(low, x) == 8 and support(high, x) == 64
    assert spectrum(h)[1] == spectrum(high.forward(x)[1])[1] == D
    assert h.var() > clean.forward(x)[1].var()
    twin = low.twin()
    for other in (twin, clean):
        assert torch.allclose(other.forward(x)[0], y, rtol=0, atol=1e-10)
    assert scale_error(twin) < 1e-6


def test_grid_and_caps() -> None:
    data = json.loads((RESULTS / "measurements.json").read_text())
    expected = {
        f"{kind}-{level}-x{n}"
        for n in (2, 4, 8, 16)
        for kind, levels in (("relu", (0.001, 0.01, 0.1)), ("topk", (2, 4, 8)))
        for level in levels
    }
    for r in data["fit"] + data["validation"] + data["open"]:
        w = r.get("original", r)["white"]
        assert set(w["grid"]) == expected
        assert w["cv"] >= 0 and w["span"] >= 0
        a = r["slack"]
        assert a["cap"] <= 1.01
        assert a["audit"] <= 1.01 or (a["kl"] == 0 and a["accuracy"] == a["before"])
    assert [
        [r[k] for k in ("repo", "step", "revision")] for r in data["open"]
    ] == json.loads((ROOT / "checkpoints.json").read_text())


def test_claim_preconditions() -> None:
    sha = digest(BINDING)
    for bad in (
        "",
        "human:",
        "human:a",
        "human:-test",
        "human:abc\n",
        "human:" + "x" * 129,
    ):
        with pytest.raises(ValueError):
            authorize(sha, bad)
    with pytest.raises(ValueError):
        authorize("0" * 64, "human:example")
    authorize(sha, "human:example")


def test_driver_import() -> None:
    import modal

    from stage2_scorer import evaluate_heldout as driver

    assert modal.is_local()
    assert driver.app.name == "muat-behavioral-refinement"
    text = Path(driver.__file__).read_text()
    order = [
        text.index(k)
        for k in (
            "authorize(expected, ref)",
            "claims.put(",
            "LOCK.open(",
            "VOL.commit()",
            "measure(cohort(",
            "files.items()",
        )
    ]
    assert order == sorted(order)
    assert text.count("VOL.commit()") == 2


def test_durability() -> None:
    proof = json.loads((RESULTS / "durability.json").read_text())
    events = proof["events"]
    assert len({e["input_id"] for e in events}) == 4
    assert events[1]["sha256"] == hashlib.sha256(proof["nonce"].encode()).hexdigest()
    assert events[-1]["sha256"] == "absent"


def test_selection_and_bootstrap_on_fit() -> None:
    data = json.loads((RESULTS / "measurements.json").read_text())
    assert verify()["models"] == select(data)
    validate(data["fit"], 8)
    vectors = paired(data["fit"], select(data))
    assert all(v["drift"]["combined"] < 1e-7 for v in vectors)
    assert set(bootstrap(vectors)) == set("ABC")
    with pytest.raises(ValueError):
        bootstrap(vectors[:-1])


def test_prior_hash_and_architecture() -> None:
    from behavior import new_net

    meta = verify()
    assert len(meta["panel"]) == len(set(meta["panel"])) == 64
    assert len(meta["prior"]) == 64
    assert tuple(new_net().prior.shape) == (1, 1, 32, 16)


def test_export_reader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from score_frozen import FILES
    from stage2_scorer import evaluate_heldout as driver
    from stage2_scorer.durability import VOL

    exports = {name: name.encode() + b"\r\n" for name in FILES}

    def reload_volume() -> None:
        for name, content in exports.items():
            (tmp_path / name).write_bytes(content)

    monkeypatch.setattr(driver, "OUT", tmp_path)
    monkeypatch.setattr(VOL, "reload", reload_volume)
    with pytest.warns(UserWarning, match="executing locally"):
        assert driver.export_reader.local() == exports
