"""Synthetic data only. No held-out panel imports or model downloads."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from design import COMPARISONS, candidates, select


def row(**changes):
    return dict(
        {
            "route": [14, 18],
            "para_count": 1,
            "both_hit_subjects": 0,
            "loeo": 0.5,
            "sensitivity": 0.5,
            "anchor_ratio": 1.2,
            "preservation": 0.85,
            "control_rate": 0.1,
            "cross_rate": 0.1,
        },
        **changes,
    )


def test_grids():
    assert [len(list(candidates(k))) for k in COMPARISONS] == [48, 6, 48]
    assert COMPARISONS["pythia2"]["early"] == [[round(i * 23 / 5) for i in (3, 4)]]
    assert COMPARISONS["pythia2"]["late"] == [14, 23]
    for spec in COMPARISONS.values():
        for r in spec["early"]:
            assert len(r) == len(spec["late"]) and max(r) < max(spec["late"])


@pytest.mark.parametrize(
    "field,value",
    [
        ("loeo", 0.49),
        ("anchor_ratio", 1.201),
        ("preservation", 0.849),
        ("control_rate", 0.101),
        ("cross_rate", 0.101),
    ],
)
def test_hold(field, value):
    bad = row(**{field: value}, para_count=24)
    assert select([bad]) == {"feasible": False, "decision": "HOLD"}
    assert select([bad, row()])["grid_index"] == 1


def test_order():
    rows = [
        row(),
        row(route=[12, 17]),
        row(anchor_ratio=1.1),
        row(sensitivity=0.6),
        row(loeo=0.6),
        row(both_hit_subjects=1),
        row(para_count=2),
    ]
    for n in range(1, len(rows) + 1):
        assert select(rows[:n] + [rows[n - 1].copy()])["grid_index"] == n - 1


def synthetic_arm(n):
    from inference import SIZES

    labels = [i % 8 for i in range(n)]
    pairs = [
        {"i": i, "j": [j for j, y in enumerate(labels) if y != label]}
        for i, label in enumerate(labels)
    ]
    assert sum(len(p["j"]) for p in pairs) == SIZES[n]
    return {
        "labels": labels,
        "para_top1": [-1] * (2 * n),
        "para_base": [-1] * (2 * n),
        "causal": [False] * n,
        "omitted_hits": [False] * n,
        "loeo": 0.0,
        "tokens": [2] * 64,
        "anchor_ppl": 1.1,
        "relative_steps": [[0.1]] * (n + 1),
        "para_count": 0,
        "cross": {"n": SIZES[n], "count": 0, "rate": 0.0, "pairs": pairs},
        "controls": {
            "n": 32,
            "count": 0,
            "rate": 0.0,
            "preserved": 32,
            "preservation": 1.0,
        },
    }


@pytest.mark.parametrize("n", [8, 16, 32])
def test_paired_scorecard(n):
    from score_frozen_5a import align

    edited, small = synthetic_arm(n), synthetic_arm(n)
    edited["para_top1"][:8] = [0, 0, 1, 1, 2, -1, -1, -1]
    edited["para_base"][0] = 0
    edited["para_count"] = 4
    small["para_top1"][:8] = [0, -1, 1, -1, -1, -1, 3, 3]
    small["para_base"][4] = 2
    small["para_count"] = 4
    loss = {"tokens": [2] * 64, "nll": [0.0] * 64}
    baseline = {"base_loss": loss, "arms": {"early_opt": small, "late_opt": small}}
    out = align({"early": edited, "late": edited}, loss, baseline, n)
    card = out["scorecards"]["large"]["early"]
    assert card["subjects"] == n and card["prompts"] == 2 * n
    assert card["any_hit_subjects"] == 3 and card["both_hit_subjects"] == 2
    assert card["both_new_flip_subjects"] == 1 and card["para_count"] == 4
    assert card["anchor_ratio"] == 1.1 and card["strict_loeo_count"] == 0
    cross = out["cross_scale"]["early"]
    assert cross["common_base_miss_prompts"] == 2 * n - 2
    assert cross["common_both_base_miss_subjects"] == n - 2
    assert cross["left_both_new_on_common"] == cross["right_both_new_on_common"] == 1
    assert cross["all_prompts"] == {
        "denominator": 2 * n,
        "retained": 2,
        "gained": 3,
        "lost": 2,
        "neither": 2 * n - 7,
    }
    assert cross["common_miss_prompts"] == {
        "denominator": 2 * n - 2,
        "retained": 1,
        "gained": 2,
        "lost": 2,
        "neither": 2 * n - 7,
    }
    assert cross["mcnemar"]["any_hit"] == {"wins": 1, "losses": 1, "p_two_sided": 1}
    assert cross["mcnemar"]["both_hit"] == {"wins": 2, "losses": 1, "p_two_sided": 1}
    assert out["within_scale"]["paired_bootstrap"]["new_flip"]["ci95"] == [0, 0]


def test_exact_binary_and_paired_clusters():
    from inference import DRAWS, compare, mcnemar

    assert DRAWS == 10_000
    assert mcnemar([1] * 8, [0] * 8)["p_two_sided"] == 2 / 256
    assert mcnemar([1], [1])["p_two_sided"] == 1
    with pytest.raises(ValueError):
        mcnemar([0.5], [1])
    a, b = synthetic_arm(8), synthetic_arm(8)
    for i in range(8):
        a["para_top1"][2 * i] = i
        b["para_top1"][2 * i + 1] = i
    out = compare(a, b)
    assert out["paired_bootstrap"]["new_flip"]["ci95"] == [0, 0]
    assert out == compare(a, b)
    b["para_base"] = b["para_top1"]
    a["para_base"] = a["para_top1"]
    assert compare(a, b)["common_base_miss_prompts"] == 0


def test_alignment_and_omission_guards():
    from inference import compare, scorecard

    a, b = synthetic_arm(8), synthetic_arm(8)
    b["labels"].reverse()
    with pytest.raises(ValueError, match="order"):
        compare(a, b)
    a["cross"]["pairs"][0]["j"].append(0)
    with pytest.raises(ValueError, match="eligible"):
        scorecard(a, 1, 8)
    a["relative_steps"].pop()
    with pytest.raises(ValueError, match="Incomplete"):
        scorecard(a, 1, 8)


def test_development_inputs_reject_evaluation():
    import dev_inputs

    for fn in (dev_inputs.anchors, dev_inputs.associations):
        with pytest.raises(PermissionError):
            fn(False)


def test_single_use_and_integrity(monkeypatch):
    import json
    from tempfile import TemporaryDirectory

    import freeze_5a as f
    from design import CLOSED, HERE, sha

    with TemporaryDirectory(dir=HERE) as temp:
        root = Path(temp)
        folder = root / "results"
        folder.mkdir()
        path = folder / "synthetic.json"
        monkeypatch.setattr(f, "RECEIPT", folder / "synthetic_receipt.json")
        source = root / "example.py"
        source.write_text("# fixture")
        data = {
            **CLOSED,
            "files": f.inventory(root),
            "environment": f.environment(),
            "prior_checksums_sha256": f.PRIOR_SUMS,
            "sources": {},
            "selected": {"example": {"feasible": True}},
        }
        path.write_text(json.dumps(data))
        expected = sha(path)
        with pytest.raises(PermissionError):
            f.authorize(False, expected, path)
        with pytest.raises(ValueError):
            f.authorize(True, "0" * 64, path)
        source.write_text("# altered")
        with pytest.raises(ValueError):
            f.authorize(True, expected, path)
        source.write_text("# fixture")
        assert not f.RECEIPT.exists()
        assert f.authorize(True, expected, path) == data
        assert json.loads(f.RECEIPT.read_text())["manifest_sha256"] == expected
        with pytest.raises(FileExistsError):
            f.authorize(True, expected, path)


def test_cli_cannot_enter_without_confirmation(monkeypatch):
    import score_frozen_5a as scorer

    monkeypatch.setattr(
        sys, "argv", ["score_frozen_5a.py", "--manifest-sha256", "0" * 64]
    )
    monkeypatch.setattr(
        scorer, "evaluate", lambda *_: pytest.fail("Unexpected evaluation")
    )
    with pytest.raises(SystemExit):
        scorer.main()


def test_conditional_bootstrap():
    from inference import compare

    a, b = synthetic_arm(8), synthetic_arm(8)
    a["para_top1"][:2] = [0, 0]
    for i in range(1, 8):
        a["para_base"][2 * i : 2 * i + 2] = [i, i]
    result = compare(a, b)["paired_bootstrap"]["both_new_on_common_misses"]
    assert result["difference"] == 1 and result["ci95"] == [1, 1]
    assert 0 < result["defined_draws"] < 10000
    b["para_base"][:2] = [0, 0]
    assert compare(a, b)["paired_bootstrap"]["new_flip_on_common_misses"] == {
        "difference": None,
        "ci95": None,
        "defined_draws": 0,
    }


def test_synthetic_scorer_respects_partitions_and_hold(monkeypatch):
    from types import SimpleNamespace

    import replay
    import score_frozen_5a as scorer
    from design import PYTHIA

    seen = []
    results = []
    labels = [i % 8 for i in range(56)]
    loss = {"tokens": [2] * 64, "nll": [0.0] * 64}
    frozen = {
        "models": {PYTHIA: {}},
        "selected": {
            "pythia2": {"feasible": True, "early": [14, 18], "late": [14, 23]},
            "pythia4": {"feasible": False},
            "smol8": {"feasible": False},
        },
    }

    def audit(small, large, rows, anchors, controls, corpus):
        assert len(rows) == 56 and len(anchors) == 64 and len(controls) == 32
        seen.append("audit")
        return {"exact": True}

    def run(callback, repos):
        assert repos == [PYTHIA]
        callback(PYTHIA, SimpleNamespace(observe=lambda texts: ({},)), None, None, {})

    def panel(lm, rows, settings, english, names):
        assert seen[0] == "audit"
        seen.append(len(rows))
        return SimpleNamespace(
            labels=SimpleNamespace(tolist=lambda: rows), base_loss=loss, n=len(rows)
        )

    def baseline(cfg, size, expected):
        return {
            "base_loss": loss,
            "arms": {side: synthetic_arm(size) for side in ("early_opt", "late_opt")},
        }

    monkeypatch.setitem(
        sys.modules, "runtime", SimpleNamespace(run_models=run, token_audit=audit)
    )
    monkeypatch.setitem(sys.modules, "hill_protocol", SimpleNamespace(windows=list))
    monkeypatch.setitem(sys.modules, "routing", SimpleNamespace(SubjectPanel=panel))
    monkeypatch.setitem(
        sys.modules, "dev_inputs", SimpleNamespace(associations=lambda dev: [])
    )
    monkeypatch.setattr(replay, "moments", lambda lm, layers: ({}, 11520))
    monkeypatch.setattr(scorer, "require_receipt", lambda expected: frozen)
    monkeypatch.setattr(
        scorer,
        "approved_inputs",
        lambda expected: (labels, [0] * 64, [0] * 32, [0] * 32),
    )
    monkeypatch.setattr(scorer, "reference", baseline)
    monkeypatch.setattr(scorer, "fit_arm", lambda panel, *args: synthetic_arm(panel.n))
    monkeypatch.setattr(scorer, "save", lambda path, data: results.append(data))
    monkeypatch.setattr(scorer, "CACHE", Path(__file__).with_name("absent_fixture"))
    scorer.evaluate("synthetic")
    assert seen == ["audit", 8, 16, 32]
    assert [r["offset"] for r in results] == [0, 8, 24]
    assert [r["primary"] for r in results] == [False, False, True]
    assert all(r["comparison"] == "pythia2" for r in results)


def test_random_model_replay_equivalence():
    import subprocess

    subprocess.run(
        [sys.executable, "-B", str(Path(__file__).with_name("synthetic_replay.py"))],
        check=True,
    )
