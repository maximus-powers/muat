"""Synthetic checks only. No local panel or response archives are required."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import dev_inputs as inputs
import relative_models as models


def test_firewall_before_any_io(tmp_path):
    seen = []
    rows = {0: {"model_type": "held"}, 1: {"model_type": "dev"}}
    reader = inputs.DevelopmentReader(rows, [1], ["dev"], seen.append)
    with pytest.raises(ValueError):
        reader.read([1, 0])
    with pytest.raises(ValueError):
        inputs.DevelopmentReader(rows, [0, 1], ["dev"], seen.append).read([0])
    assert seen == []
    reader.read([1])
    assert seen == [1]
    for wrong in [True, None, 0]:
        with pytest.raises(ValueError):
            inputs.check_closed({"reserved_families_opened": wrong})


def test_open_ridge_centering_and_direct_solve():
    rng = np.random.default_rng(47)
    x = rng.normal(size=(20, 7))
    y = rng.normal(size=(20, 8))
    fit, test = np.arange(14), np.arange(14, 20)
    z = (x - x[fit].mean(0)) / x[fit].std(0)
    c = np.eye(8) - np.ones((8, 8)) / 8
    for penalty, h in zip(models.GRID, models.operators(x, fit, test), strict=True):
        w = np.linalg.solve(
            z[fit].T @ z[fit] + penalty * np.eye(7),
            z[fit].T @ (y[fit] - y[fit].mean(0)),
        )
        direct = z[test] @ w + y[fit].mean(0)
        np.testing.assert_allclose(h @ y[fit], direct, atol=1e-9, rtol=0)
        assert np.abs((h @ y[fit]) @ c - h @ (y[fit] @ c)).max() < 1e-11


def test_forensics_conserves_squared_error():
    from dev_forensics import attribute

    x = np.arange(3 * 288, dtype=float).reshape(3, 288)
    p = inputs.prior.Panel(
        [7, 8, 9],
        np.array(["a", "a", "b"]),
        {"open": x},
        {"open_relative": np.zeros((3, 8)), "open_items": x[:, :32]},
    )
    rows = {i: {"parent_lineage_id": str(i // 9), "repo_id": str(i)} for i in p.indices}
    result = attribute(p, rows, np.arange(1, 4)[:, None] * np.ones((3, 8)))
    for level in ["families", "parents", "rows"]:
        assert sum(v["sse"] for v in result[level]) == 112
    assert result["parents"][0]["indices"] == [9]
    assert result["families"][0]["sse"] == 72


def synthetic():
    rng = np.random.default_rng(71)
    n = 15
    x = {k: rng.normal(size=(n, 4)) for k in ("internal", "greedy", "replay")}
    x["open"] = rng.uniform(0.1, 3, (n, 288))
    x["open"][2, :36] = np.nan
    x["internal"][0, 1] = np.nan
    x["availability"] = np.isfinite(x["open"]).astype(float)
    y = rng.uniform(0.1, 5, (n, 8))
    return inputs.prior.Panel(
        list(range(n)),
        np.repeat(list("abcde"), 3),
        x,
        {"open_domain": y, "open_relative": y - y.mean(1, keepdims=True)},
    )


def test_masked_placeholders_empty_and_constant():
    x = np.repeat(np.arange(1.0, 9), 12)[None, :].repeat(4, axis=0)
    valid = np.ones_like(x, dtype=bool)
    valid[0, :12] = False
    valid[1] = False
    valid[2, 1:] = False
    x[3] = 1
    first = models.observations(x, valid)
    x[~valid] = -1e30
    second = models.observations(x, valid)
    for key, value in vars(first).items():
        np.testing.assert_equal(value, vars(second)[key])
    np.testing.assert_allclose(first.direct[0], [0, -3, -2, -1, 0, 1, 2, 3])
    np.testing.assert_array_equal(first.direct[1:], 0.0)
    np.testing.assert_allclose(first.scale, [2, 0.001, 0.001, 0.001])
    assert first.floor.tolist() == [False, True, True, True]


def test_raw_target_shuffle_uses_receiver_scale():
    y = np.arange(24.0).reshape(3, 8) ** 2
    scale = np.array([1.0, 10.0, 100.0])
    draws = np.array([[0, 1, 2], [2, 0, 1]])
    batch = models.Targets(y, draws, scale)
    np.testing.assert_equal(batch.raw[1], y[[2, 0, 1]])
    np.testing.assert_allclose(batch.normalized[1, 1], (y[0] - y[0].mean()) / 10)
    assert not np.allclose(batch.normalized[1, 1], batch.normalized[0, 0])


def test_nonnegative_ridge_matches_direct_nnls():
    from scipy.optimize import nnls

    rng = np.random.default_rng(71)
    bases = rng.normal(size=(20, 10, 8, 3))
    y = rng.normal(size=(20, 10, 8))
    w = models.weights(bases, y)
    for j in range(len(y)):
        x = np.vstack([bases[j].reshape(-1, 3), np.sqrt(models.ALPHA) * np.eye(3)])
        direct = nnls(x, np.r_[y[j].ravel(), np.zeros(3)])[0]
        np.testing.assert_allclose(w[j], direct, atol=1e-12)


def test_nested_separation_and_equivariance():
    import nested_lofo as cv

    p = synthetic()
    draws = np.arange(15)[None]
    first = cv.evaluate(p, draws)
    p.x["open"][:, ::3] *= 100
    p.y["open_domain"] *= 100
    scaled = cv.evaluate(p, draws)
    np.testing.assert_allclose(
        scaled.pred[models.SCALE], 100 * first.pred[models.SCALE], rtol=1e-7, atol=1e-7
    )
    p.y["open_domain"][:3] *= 20
    changed = cv.evaluate(p, draws)
    for arm in models.ARMS:
        np.testing.assert_allclose(changed.pred[arm][0, :3], scaled.pred[arm][0, :3])
    np.testing.assert_equal(changed.folds["a"], scaled.folds["a"])


def test_adaptive_batch_equals_independent_refits():
    import nested_lofo as cv

    p = synthetic()
    y = p.y["open_domain"].copy()
    draws = np.stack([np.arange(15), np.roll(np.arange(15), 3), np.arange(14, -1, -1)])
    batch = cv.evaluate(p, draws)
    for j in (1, 2):
        p.y["open_domain"] = y[draws[j]]
        single = cv.evaluate(p, draws[:1])
        for arm in models.ARMS:
            np.testing.assert_allclose(
                single.pred[arm][0], batch.pred[arm][j], atol=1e-8
            )


def test_permutation_scope_and_count():
    from representative_tests import assignments

    ids = [10, 20, 30, 40, 50, 60]
    draws = assignments(ids, [[60, 30], [10, 40], [50, 20]], 23)
    assert draws.shape == (1001, 6)
    np.testing.assert_equal(draws[0], np.arange(6))
    for cell in ([5, 2], [0, 3], [4, 1]):
        assert np.all(np.sort(draws[:, cell], axis=1) == sorted(cell))


def test_frozen_fit_and_lead_ties():
    from frozen_fit import fit_final, predict, select

    p = synthetic()
    train = np.arange(12)
    part = p.subset(train.tolist())
    penalties = {a: 1.0 for a in models.RIDGES}
    frozen = fit_final(part, penalties, [0.2, 0.3, 0.5])
    got = predict(p, train, frozen)
    for arm in models.RIDGES:
        obs = models.observed(p)
        x = models.design(p, obs, arm, train)
        h = models.operators(x, train, np.arange(12, 15))[4]
        y = p.y["open_relative"][train]
        if arm == models.SCALE:
            y = y / obs.scale[train, None]
        want = h @ y
        if arm == models.SCALE:
            want = models.center(want * obs.scale[12:, None])
        np.testing.assert_allclose(got[arm], want, atol=1e-9)
    tied = {
        a: {"r2": 1.0, "macro_family_r2": 0.0, "mae": 1.0, "parameters": 10}
        for a in models.CANDIDATES
    }
    tied[models.DIRECT]["parameters"] = 0
    assert select(tied) == models.DIRECT
    tied[models.SCALE]["mae"] = 0.9
    assert select(tied) == models.SCALE
    tied[models.RAW]["macro_family_r2"] = 0.01
    assert select(tied) == models.RAW
    tied[models.STACK]["r2"] = 1.1
    assert select(tied) == models.STACK


def test_one_shot_before_reader_even_after_failure(tmp_path):
    import json

    from score_frozen_2c import START, gate

    source = tmp_path / "model.py"
    source.write_text("frozen")
    report = tmp_path / "dev_forensics.json"
    report.write_text("{}")
    record = {
        "reserved_families_opened": False,
        "source_sha256": {"model.py": inputs.sha(source.read_bytes())},
        "dev_forensics_sha256": inputs.sha(report.read_bytes()),
    }
    raw = json.dumps(record).encode()
    pin = inputs.sha(raw)
    path = tmp_path / "dev_2c_freeze_manifest.json"
    path.write_bytes(raw)
    path.with_suffix(".sha256").write_text(f"{pin}  {path.name}\n")
    seen = []

    def read():
        assert (tmp_path / START).exists()
        seen.append(True)
        raise RuntimeError("synthetic crash")

    for confirm, digest in [(False, pin), (True, "0" * 64)]:
        with pytest.raises(ValueError):
            gate(tmp_path, confirm, digest, read)
    source.write_text("changed")
    with pytest.raises(ValueError):
        gate(tmp_path, True, pin, read)
    assert not (tmp_path / START).exists()
    source.write_text("frozen")
    with pytest.raises(RuntimeError):
        gate(tmp_path, True, pin, read)
    with pytest.raises(FileExistsError):
        gate(tmp_path, True, pin, read)
    assert seen == [True]


def test_full_synthetic_score_after_gate(tmp_path):
    import json

    from frozen_fit import fit_final, sources
    from score_frozen_2c import START, gate

    rng = np.random.default_rng(43)
    rows = {i: {"model_type": "dev" if i < 6 else "future"} for i in range(8)}

    def sample():
        return {
            "observation": rng.random((96, 3)),
            "target": rng.random((32, 3)),
            "observation_valid": np.ones(96, bool),
            "relational_valid": False,
            **{k + "_drift_valid": np.zeros(3, bool) for k in ("mean", "last")},
            **{k + "_drift": np.zeros((3, 64)) for k in ("mean", "last")},
            **{k + "_valid": np.ones(32, bool) for k in ("greedy", "fixed", "replay")},
            **{k: rng.random((32, 16, 3)) for k in ("greedy", "fixed", "replay")},
        }

    records = {i: sample() for i in rows}
    ids = list(range(6))
    splits = {"full": {"dev": ids, "reserved": [6, 7]}}
    data = inputs.Inputs(rows, {}, {"protocol": {"development": ["dev"]}}, splits, [])
    seen = []

    def decode(i):
        if i >= 6:
            assert (tmp_path / START).is_file()
        seen.append(i)
        return records[i]

    data._decode = decode
    p = inputs.panel(data.development(), rows, ids)
    assert seen == ids
    fit = fit_final(p, {a: 1.0 for a in models.RIDGES}, [0.3, 0.2, 0.5])
    (tmp_path / "dev_forensics.json").write_bytes(b"{}")
    record = {
        "reserved_families_opened": False,
        "input_sha256": inputs.PINS,
        "splits": splits,
        "source_sha256": sources(tmp_path),
        "dev_forensics_sha256": inputs.sha(b"{}"),
        "cohorts": {"full": {"final_fit": fit, "lead": [models.SCALE]}},
    }
    path = tmp_path / "dev_2c_freeze_manifest.json"
    path.write_text(json.dumps(record))
    pin = inputs.sha(path.read_bytes())
    path.with_suffix(".sha256").write_text(f"{pin}  {path.name}\n")
    result = gate(tmp_path, True, pin, lambda: data)
    assert seen == ids + list(range(8))
    assert set(result["full"]["ladder"]) == set(models.ARMS)
    assert result["full"]["ladder"][models.DIRECT]["n_rows"] == 2


def test_secondary_diagnostics_leave_primary_untrimmed():
    import dev_2c_analyzer as dev
    import nested_lofo as cv

    p = synthetic()
    out = cv.evaluate(p, np.arange(15)[None])
    detail = dev.summarize(p, out, models.SCALE)
    assert detail["n_rows"] == 15
    assert detail["r2"] == pytest.approx(out.scores()[models.SCALE][0])
    assert detail["secondary"]["trim_top_2"]["n_rows"] == 13
    assert len(detail["by_family"]) == 5


def test_spectral_inner_selection_against_direct_ridge():
    import nested_lofo as cv

    p = synthetic()
    out = cv.evaluate(p, np.arange(15)[None])
    obs = models.observed(p)
    y = p.y["open_relative"]
    for outer in np.unique(p.groups):
        train = np.flatnonzero(p.groups != outer)
        risks = np.zeros(8)
        for inner in np.unique(p.groups[train]):
            fit = train[p.groups[train] != inner]
            valid = train[p.groups[train] == inner]
            x = models.design(p, obs, models.SCALE, fit)
            sd = x[fit].std(0)
            z = (x - x[fit].mean(0)) / np.where(sd < 1e-12, 1.0, sd)
            target = y[fit] / obs.scale[fit, None]
            for j, penalty in enumerate(models.GRID):
                coef = np.linalg.solve(
                    z[fit] @ z[fit].T + np.eye(len(fit)) * penalty,
                    target - target.mean(0),
                )
                prediction = target.mean(0) + z[valid] @ z[fit].T @ coef
                residual = models.center(prediction) * obs.scale[valid, None] - y[valid]
                risks[j] += np.square(residual).sum()
        assert (
            out.folds[outer]["penalties"][models.SCALE] == models.GRID[risks.argmin()]
        )


def test_freeze_binds_only_closed_development():
    import json

    from frozen_fit import MANIFEST, START, sources

    path = inputs.HERE / MANIFEST
    pin, name = path.with_suffix(".sha256").read_text().split()
    assert name == MANIFEST
    frozen = json.loads(inputs.checked(path, pin))
    assert frozen["reserved_families_opened"] is False
    assert not (inputs.HERE / START).exists()
    assert frozen["source_sha256"] == sources(inputs.HERE)
    assert frozen["input_sha256"] == inputs.PINS
    inputs.checked(inputs.HERE / "dev_forensics.json", frozen["dev_forensics_sha256"])
    for key, (n, reps, reserved) in inputs.COUNTS.items():
        split = frozen["splits"][key]
        assert len(set(split["dev"])) == n
        assert len(set(split["reserved"])) == reserved
        assert set(split["dev"]).isdisjoint(split["reserved"])
        result = frozen["cohorts"][key]
        assert result["permutations"]["n"] == reps
        assert result["permutations"]["draws"] == 1000
        assert len(result["outer_folds"]) == 11
        assert result["centering_identity_absolute_error"] < 1e-11
        assert result["final_fit"]["train_indices"] == split["dev"]
        assert result["final_fit"]["models"][models.CONTROL]["penalty"] == (
            0.001 if key == "full" else 1.0
        )
        assert result["final_fit"]["models"][models.OPEN]["penalty"] == 1.0
