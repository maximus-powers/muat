"""Offline fixtures for confirmatory selection, weight round trips and scoring."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from experiments.probex.muat import confirmatory as study
from experiments.probex.muat import model_j, runner
from experiments.probex.muat.bootstrap import paired_bootstrap
from experiments.probex.muat.quantization import (
    NF4,
    PRECISIONS,
    round_trip,
    set_precision,
)
from experiments.sane.muat import evaluation
from model_zoo.muat_lib.hyper_tangent_flagship1 import is_eval_split_access_forbidden


def rows(family):
    return [
        {
            "hf_model_id": f"ProbeX/Model-J__{family}__model_idx_{i}",
            "subset": family,
            "split": "test",
        }
        for i in range(201)
    ]


@pytest.fixture
def prior(monkeypatch):
    def fold(family, split):
        records = [
            {"id": f"{family}-{split}-{i}", "sha256": evaluation.digest([family, i])}
            for i in range(model_j.COUNTS[split])
        ]
        return SimpleNamespace(manifest=records)

    monkeypatch.setattr(model_j, "parquet_rows", lambda f, s: rows(f)[::-1])
    return {
        f: SimpleNamespace(train=fold(f, "train"), val=fold(f, "val"))
        for f in study.CANDIDATES
    }


@pytest.mark.parametrize("family", study.CANDIDATES)
def test_quarantine_and_fresh_order(prior, family):
    fresh, quarantine, checksum = study.holdout(prior)
    ranked = model_j.select(rows(family), family, "test", 201)
    assert quarantine[family] == [r["hf_model_id"] for r in ranked[:40]]
    assert fresh[family] == ranked[40:120]
    assert len(checksum) == 64


@pytest.mark.parametrize("split", ["train", "val"])
def test_cross_tree_prior_collision(prior, split):
    fresh, _, _ = study.holdout(prior)
    getattr(prior["DINO"], split).manifest[0]["id"] = fresh["ResNet"][0]["hf_model_id"]
    with pytest.raises(ValueError, match="overlapping"):
        study.holdout(prior)


def test_short_parquet_rejected(prior, monkeypatch):
    monkeypatch.setattr(model_j, "parquet_rows", lambda f, s: rows(f)[:-1])
    with pytest.raises(ValueError, match="201"):
        study.holdout(prior)


def test_duplicate_quarantined_row_rejected(prior, monkeypatch):
    ranked = model_j.select(rows("ResNet"), "ResNet", "test", 201)
    ranked[45] = ranked[0]
    monkeypatch.setattr(model_j, "parquet_rows", lambda f, s: ranked)
    with pytest.raises(ValueError, match="Unexpected"):
        study.holdout(prior)


@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_weight_collisions_before_scoring(prior, monkeypatch, split):
    for value in prior.values():
        value.predictors = {study.SELECTED: SimpleNamespace(slot=1)}

    def stream(family, rows, device, slots, seen):
        if split == "test":
            record = {"sha256": evaluation.digest("shared")}
        else:
            record = getattr(prior["DINO"], split).manifest[0]
        study.register_digest(seen, record)
        return {"FP32": None}

    monkeypatch.setattr(study, "stream", stream)
    monkeypatch.setattr(study, "report", lambda *args: pytest.fail("Early scoring"))
    with pytest.raises(ValueError, match="digest"):
        study.score(prior, "cpu")


def test_guard_covers_both_fits(monkeypatch, tmp_path):
    events = []

    def fit(family, device):
        assert is_eval_split_access_forbidden()
        events.append(family)
        return family

    def score(fitted, device):
        assert not is_eval_split_access_forbidden()
        assert list(fitted) == events == list(study.CANDIDATES)
        events.append("score")
        return {}

    monkeypatch.setattr(study, "fit_tree", fit)
    monkeypatch.setattr(study, "score", score)
    runner.run("confirmatory", tmp_path, "cpu")
    assert events[-1] == "score"


def test_arms_and_defaults():
    assert len(set(runner.variants("confirmatory"))) == 12
    args = runner.training_args("ResNet")
    assert (args.n_probes, args.proj_dim, args.rep_dim) == (128, 128, 512)
    assert study.PAPER not in runner.variants("ablations")


def layer_fold():
    layers = {i: torch.full((3, 2, 2), float(i)) for i in range(4)}
    return study.LayerFold(
        layers[0], torch.zeros(3, 96, 2), torch.ones(3, 100), torch.arange(3),
        [], layers=layers,
    )


@pytest.mark.parametrize("family", study.CANDIDATES)
def test_paper_and_layer_validation(monkeypatch, family):
    train, val = layer_fold(), layer_fold()
    calls = []

    def predictor(value):
        def outputs(fold):
            assert fold.categories is val.categories
            return torch.full_like(fold.categories, value), fold.accuracy

        return SimpleNamespace(outputs=outputs)

    def fit(t, v, arm, device, args):
        assert arm == "ProbeX" and t.categories is train.categories
        assert v.categories is val.categories
        assert (args.n_probes, args.proj_dim, args.rep_dim) == (128, 128, 128)
        calls.append(int(t.weights[0, 0, 0]))
        return predictor(calls[-1])

    monkeypatch.setattr(runner, "train_predictor", fit)
    result = study.fit_comparators(family, train, val, {"ProbeX": predictor(0)}, "cpu")
    assert calls == [0, 1, 2, 3]
    assert result.comparator == study.SELECTED
    assert result.predictors[study.SELECTED].slot == 3
    assert result.losses[study.PAPER] == result.layer_losses[59]


def test_int8_channels_and_zero():
    weights = torch.tensor([[127.0, 1.8], [-12.7, 0.31], [0.0, 0.0]])
    expected = torch.tensor([[127.0, 2.0], [-12.7, 0.3], [0.0, 0.0]])
    torch.testing.assert_close(round_trip(weights, "INT8"), expected)


def test_nf4_levels_and_partial_block():
    block = torch.tensor(NF4).repeat(4)
    x = torch.cat([block, block * 10, torch.zeros(64), block[:7]]).view(1, -1)
    torch.testing.assert_close(round_trip(x, "NF4"), x)


def test_bf16_round_trip():
    x = torch.linspace(-1, 1, 100).view(5, 20)
    assert torch.equal(round_trip(x, "BF16"), x.bfloat16().float())


@pytest.mark.parametrize("shape", [(32, 128), (32, 16, 3, 3)])
def test_dense_gaussian_error_order(shape):
    w = torch.randn(shape, generator=torch.Generator().manual_seed(19))
    errors = [(w - round_trip(w, p)).norm() for p in PRECISIONS]
    assert errors[0] == 0 < errors[1] < errors[2] < errors[3]


@pytest.mark.parametrize("precision", PRECISIONS)
def test_round_trips_preserve_buffers_and_bias(precision):
    torch.manual_seed(42)
    model = nn.Sequential(nn.Conv2d(3, 4, 3), nn.BatchNorm2d(4), nn.Linear(4, 3))
    state = {k: v.clone() for k, v in model.state_dict().items()}
    set_precision(model, state, "NF4")
    set_precision(model, state, precision)
    for key, value in model.state_dict().items():
        expected = state[key]
        if key in ("0.weight", "2.weight"):
            expected = round_trip(expected, precision)
        assert torch.equal(value, expected)


def test_single_download_for_all_precisions(monkeypatch):
    model = nn.Linear(8, 4)
    state = {k: v.clone() for k, v in model.state_dict().items()}
    reads = []

    @contextmanager
    def subject(row):
        reads.append(row)
        yield model, state, {"sha256": "a" * 64}

    monkeypatch.setattr(model_j, "verified_subject", subject)
    monkeypatch.setitem(study.NAMES, "DINO", {59: "weight"})
    samples, _ = study.read_subject_confirmatory(
        rows("DINO")[0], torch.ones(4, 8), {}, "cpu", [2], set()
    )
    assert len(reads) == 1
    for precision in PRECISIONS:
        weights, responses, _ = samples[precision]
        expected = round_trip(state["weight"], precision)
        assert torch.equal(weights[2], expected)
        logits = nn.functional.linear(torch.ones(4, 8), expected, state["bias"])
        torch.testing.assert_close(responses, logits.sort(dim=-1).values)


def test_frozen_cross_precision(monkeypatch, prior):
    calls = []
    for value in prior.values():
        value.predictors = {study.SELECTED: SimpleNamespace(slot=2)}

    def report(fitted, test, source, target, precision):
        assert fitted is prior[source]
        assert test == (target, precision)
        calls.append((source, target, precision))
        return {}

    def stream(family, *args):
        return {p: (family, p) for p in PRECISIONS}

    monkeypatch.setattr(study, "report", report)
    monkeypatch.setattr(study, "stream", stream)
    monkeypatch.setattr(runner, "train_predictor", lambda *a: pytest.fail("Refit"))
    assert len(study.score(prior, "cpu")) == len(set(calls)) == 16


def test_bootstrap_paired_deterministic():
    fold = SimpleNamespace(
        categories=torch.tensor([[1, 0], [0, 1]] * 8).float(),
        accuracy=torch.arange(16).float(),
    )
    good = (fold.categories * 2 - 1, fold.accuracy)
    bad = (-good[0], -good[1])
    result = paired_bootstrap(fold, good, bad, n_boot=100)
    assert result == paired_bootstrap(fold, good, bad, n_boot=100)
    assert result["metrics"]["ROC-AUC"]["ci95"] == [1, 1]
    assert result["metrics"]["category accuracy"]["delta"] == 1
    assert result["metrics"]["Spearman ρ"]["delta"] == pytest.approx(2)
    assert result["metrics"]["R²"]["delta"] > 0
    equal = paired_bootstrap(fold, good, good, n_boot=100)
    assert all(v["ci95"] == [0, 0] for v in equal["metrics"].values())


def test_bootstrap_constant_targets():
    fold = SimpleNamespace(categories=torch.zeros(8, 2), accuracy=torch.ones(8))
    outputs = fold.categories, fold.accuracy
    result = paired_bootstrap(fold, outputs, outputs, n_boot=10)
    for name in ("ROC-AUC", "R²", "Spearman ρ"):
        assert result["metrics"][name]["ci95"] is None


def test_frozen_predictor_on_quantized_target():
    evaluation.seed_all(32)

    def fold(split):
        return study.LayerFold(
            weights=torch.randn(8, 6, 8),
            responses=torch.randn(8, 96, 4),
            categories=torch.randint(2, (8, 100)).float(),
            accuracy=torch.rand(8),
            manifest=[{"id": f"{split}-{i}"} for i in range(8)],
        )

    train, val, test = (fold(split) for split in ("train", "val", "test"))
    args = runner.training_args("ResNet")
    args.n_epochs = 1
    args.n_probes = args.proj_dim = args.rep_dim = 8
    fitted = runner.train_predictor(train, val, "ProbeX", "cpu", args)
    frozen = {k: v.clone() for k, v in fitted.model.state_dict().items()}
    selected = study.LayerPredictor(fitted, 1)
    native = torch.randn(8, 9, 7)
    for precision in PRECISIONS:
        test.layers = {1: torch.stack([round_trip(w, precision) for w in native])}
        logits, accuracy = selected.outputs(test)
        assert logits.shape == (8, 100) and accuracy.shape == (8,)
        assert torch.isfinite(logits).all() and torch.isfinite(accuracy).all()
        assert not fitted.model.training
        for key, value in fitted.model.state_dict().items():
            assert torch.equal(value, frozen[key])
