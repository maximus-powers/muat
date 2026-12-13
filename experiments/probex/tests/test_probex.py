"""End-to-end CPU fixtures for streamed subjects and ProbeX input swaps."""

import hashlib
import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from experiments.probex.muat import concept_models, model_j, runner
from experiments.probex.muat_dropin import Descriptor, probe_order
from experiments.probex.probex import ProbeXClassification
from experiments.probex.utils import CIFAR100_ALL_CLASSES
from experiments.sane.muat import evaluation
from model_zoo.muat_lib.hyper_tangent_flagship1 import is_eval_split_access_forbidden
from SANE.models.def_net import CNN3, ResNet18

GENERIC_ARMS = ["Generic-Noise-64", "Generic-Hybrid", "Generic-Shuffled"]


@pytest.fixture(autouse=True)
def deterministic():
    evaluation.seed_all()


def fold(name, n=8, shape=(12, 8)):
    return model_j.Fold(
        torch.randn(n, *shape),
        torch.randn(n, 96, 10),
        torch.randint(2, size=(n, 100)).float(),
        torch.rand(n),
        [{"id": f"{name}-{i}"} for i in range(n)],
        concept_responses=torch.randn(n, 100, 16),
        noise_concept_responses=torch.randn(n, 100, 16),
    )


def settings():
    return SimpleNamespace(
        seed=0,
        n_probes=4,
        proj_dim=8,
        rep_dim=12,
        training_lr=0.001,
        batch_size=4,
        n_epochs=2,
    )


@pytest.mark.parametrize("family", ["ResNet", "DINO"])
def test_official_id_selection(family):
    rows = [
        {
            "subset": family,
            "split": "val",
            "hf_model_id": f"ProbeX/Model-J__{family}__model_idx_{i:04d}",
        }
        for i in range(10)
    ]
    first = model_j.select(rows, family, "val", 4)
    assert len(first) == 4
    assert first == model_j.select(rows[::-1], family, "val", 4)
    with pytest.raises(ValueError):
        model_j.select(rows, family, "train", 4)
    with pytest.raises(ValueError):
        model_j.select(rows + rows, family, "val", 4)


def test_split_overlap():
    with pytest.raises(ValueError, match="overlap"):
        evaluation.validate_partitions({"train": ["a"], "val": ["a"], "test": ["c"]})


def test_category_order():
    names = CIFAR100_ALL_CLASSES[:50]
    y = model_j.categories(str(names[::-1]))
    assert y[:50].sum() == 50 and y[50:].sum() == 0
    with pytest.raises(ValueError):
        model_j.categories(str(names[:-1]))


def test_layer_names():
    assert model_j.LAYERS == {
        "ResNet": "resnet.encoder.stages.2.layers.19.layer.0.convolution.weight",
        "DINO": "vit.encoder.layer.7.attention.output.dense.weight",
    }


@pytest.mark.parametrize("kind", ["cnn", "resnet"])
def test_real_weight_and_response_extraction(kind):
    model = ResNet18() if kind == "resnet" else CNN3(3, init_type="kaiming_normal")
    layer = "conv1.weight" if kind == "resnet" else "module_list.0.weight"
    x = evaluation.panel(count=3)
    state = model.state_dict()
    weight, response = model_j.extract(model, state, layer, "ResNet", x, "cpu")
    torch.testing.assert_close(response, model(x).sort(dim=-1).values)
    torch.testing.assert_close(weight, state[layer].reshape(-1, state[layer].size(0)))
    model = ProbeXClassification(weight.shape, 100, 4, 8, 12)
    assert model(weight[None]).shape == (1, 100)


def test_partial_state_rejected():
    model = nn.Linear(2, 3)
    with pytest.raises(RuntimeError):
        model_j.extract(model, {}, "weight", "DINO", torch.ones(1, 2), "cpu")
    with pytest.raises(ValueError):
        model_j.extract(model, {"adapter": None}, "weight", "DINO", None, "cpu")


def test_scratch_bound_and_digest(tmp_path):
    src, dst = tmp_path / "source", tmp_path / "copy"
    src.write_bytes(b"model")
    sha = hashlib.sha256(b"model").hexdigest()
    model_j.download(src.as_uri(), dst, 5, sha)
    assert dst.read_bytes() == b"model"
    dst.unlink()
    with pytest.raises(ValueError, match="limit"):
        model_j.download(src.as_uri(), dst, 2**34, sha)
    with pytest.raises(ValueError, match="digest"):
        model_j.download(src.as_uri(), dst, 5, "0" * 64)


def test_cleanup_on_corrupt_checkpoint(monkeypatch):
    import io

    paths = []
    info = {
        "sha": "a" * 40,
        "siblings": [
            {"rfilename": "model.safetensors", "lfs": {"size": 5, "sha256": "b" * 64}}
        ],
    }

    def request(url, timeout):
        return io.BytesIO(json.dumps(info if "blobs" in url else {}).encode())

    def fail(url, path, size, expected):
        paths.append(path)
        path.write_bytes(b"model")
        raise ValueError("corrupt")

    monkeypatch.setattr(model_j.urllib.request, "urlopen", request)
    monkeypatch.setattr(model_j, "download", fail)
    with pytest.raises(ValueError, match="corrupt"):
        model_j.read_subject({"hf_model_id": "example", "subset": "DINO"}, None, "cpu")
    assert len(paths) == 1 and not paths[0].parent.exists()


@pytest.mark.parametrize("arm", ["ProbeX", "DSProbe", *GENERIC_ARMS])
def test_train_and_cross_tree_transfer(arm):
    train, val, test = fold("train"), fold("val"), fold("test", shape=(9, 9))
    predictor = runner.train_predictor(train, val, arm, "cpu", settings())
    assert type(predictor.model) is ProbeXClassification
    assert predictor.epoch == 0
    scores = predictor.score(test)
    assert 0 <= scores["ROC-AUC"] <= 1
    assert 0 <= scores["mAP"] <= 1
    assert scores["MAE"] >= 0
    assert predictor.transform.transform(test).shape == train.weights.shape


def test_matched_capacity():
    train = fold("train")
    counts = set()
    for arm in ("ProbeX", "DSProbe", "Generic-Noise-64", "Generic-Hybrid"):
        desc = Descriptor.fit(train, arm)
        model = ProbeXClassification(desc.shape, 100, 4, 8, 12)
        model(desc.transform(train)).sum().backward()
        assert all(p.grad is not None for p in model.parameters())
        counts.add(sum(p.numel() for p in model.parameters()))
    assert len(counts) == 1


def test_displacement_uses_training_reference():
    train, test = fold("train"), fold("test")
    desc = Descriptor.fit(train, "DSProbe")
    u = torch.randn(8, 5)
    torch.testing.assert_close(
        desc.transform(test) @ u, (test.weights - train.weights.mean(0)) @ u
    )


@pytest.mark.parametrize("method", ["qr", "random"])
def test_selection_nested(method):
    train = fold("train")
    order = probe_order(train.responses, method)
    assert len(order.unique()) == 96
    for n in (16, 32, 64):
        desc = Descriptor.fit(train, f"{method}-{n}")
        assert torch.equal(order[:n], desc.indices)
        assert desc.transform(train).shape == train.weights.shape


def test_qr_ignores_constant_columns():
    responses = torch.zeros(3, 8, 2)
    responses[1, 3, 1] = 1
    assert probe_order(responses, "qr")[0] == 3


def test_train_mean_degenerate_scores():
    scores = evaluation.regression([0, 1], [0.5, 0.5])
    assert scores["R²"] == 0
    assert scores["Spearman ρ"] is None
    assert scores["Kendall τ"] is None


def test_undefined_classes_excluded():
    scores = evaluation.classification([[0, 0], [0, 1]], [[1, -1], [0, 1]])
    assert scores["eligible classes"] == 1
    assert scores["ROC-AUC"] == scores["mAP"] == 1


def test_report_columns(tmp_path):
    table = evaluation.table(
        {"score": 0.9},
        {"ProbeX": {"score": 1}, "MUAT": {"score": 2}, "Hybrid": {"score": 3}},
        "ProbeX",
        "MUAT",
    )
    assert tuple(table["score"]) == evaluation.COLUMNS
    assert list(table["score"].values()) == [0.9, 1, 2, {"Hybrid": 3}]
    evaluation.save_report(tmp_path, "results", {"test": {"table": table}})
    assert " | ".join(evaluation.COLUMNS) in (tmp_path / "results.md").read_text()


def test_generic_arms_keep_original_inputs():
    train = fold("train")
    for name, original in (
        ("Generic-Noise-64", "MUAT"),
        ("Generic-Hybrid", "Hybrid"),
        ("Generic-Shuffled", "Shuffled"),
    ):
        renamed, before = Descriptor.fit(train, name), Descriptor.fit(train, original)
        assert renamed.arm == before.arm
        assert torch.equal(renamed.indices, probe_order(train.responses, "random")[:64])
        assert torch.equal(renamed.transform(train), before.transform(train))


def test_variants_keep_generic_baseline():
    assert runner.variants("reproduce") == ["ProbeX", "DSProbe"]
    assert runner.variants("muat")[2:] == ["Concept-Probes", "Concept-Hybrid"]
    arms = runner.variants("ablations")
    assert {*GENERIC_ARMS, *concept_models.CONCEPT_ARMS, "Train-Mean"} <= set(arms)
    assert {f"{m}-{n}" for m in ("qr", "random") for n in (16, 32, 64)} <= set(arms)
    assert not runner.uses_concepts("reproduce") and runner.uses_concepts("muat")


def test_evaluation_freezes_both_trees(monkeypatch, tmp_path):
    calls, sealed = [], []

    def read(family, split, device, concepts=True):
        evaluation.check_split(split)
        assert concepts
        calls.append((family, split))
        size = (8, 8) if family == "DINO" else (12, 8)
        return fold(f"{family}-{split}", shape=size)

    def watch(function):
        def wrapped(*args, **kwargs):
            sealed.append((function.__name__, is_eval_split_access_forbidden()))
            return function(*args, **kwargs)

        return wrapped

    monkeypatch.setattr(runner, "load_fold", read)
    monkeypatch.setattr(runner, "train_predictor", watch(runner.train_predictor))
    for name in ("fit_concept_predictor", "fit_fusion"):
        monkeypatch.setattr(concept_models, name, watch(getattr(concept_models, name)))
    monkeypatch.setattr(
        runner.upstream,
        "default_argument_parser",
        lambda: SimpleNamespace(parse_args=lambda args: settings()),
    )
    reports = runner.run("ablations", tmp_path, device="cpu")
    assert [split for _, split in calls] == [
        "train", "val", "train", "val", "test", "test"
    ]
    assert {name for name, _ in sealed} == {
        "train_predictor", "fit_concept_predictor", "fit_fusion"
    }
    assert all(flag for _, flag in sealed)
    assert sum(name == "fit_fusion" for name, _ in sealed) == 2
    assert set(reports) == {"ResNet", "DINO", "ResNet → DINO", "DINO → ResNet"}
    for section, report in reports.items():
        params = report["parameters"]
        weight_arms = {
            arm: n for arm, n in params.items()
            if arm not in concept_models.CONCEPT_ARMS
        }
        assert len(set(weight_arms.values())) == 1
        assert params["Concept-Probes"] < 15_000
        assert params["Concept-Hybrid"] == params["DSProbe"] + params["Concept-Probes"]
        assert len(report["split_sha256"]) == 64
        assert "Train-Mean" in report["table"]["MAE"][evaluation.COLUMNS[-1]]
        assert report["table"]["ROC-AUC"][evaluation.COLUMNS[2]] is not None
        fusion = report["concept_arms"]["Concept-Hybrid"]
        assert fusion["w_cls"] in concept_models.FUSION_GRID
        assert fusion["w_reg"] in concept_models.FUSION_GRID
        source, _, target = section.partition(" → ")
        assert report["source_tree"] == source
        assert report["target_tree"] == (target or source)


def test_hf_auth_header_and_429_retry(monkeypatch, tmp_path):
    import io
    import urllib.error

    monkeypatch.setenv("HF_TOKEN", "hf_test_token_value")
    monkeypatch.setattr(model_j.time, "sleep", lambda _: None)
    seen_auth = []
    attempts = {"n": 0}
    body = b"safetensor-bytes"
    sha = hashlib.sha256(body).hexdigest()

    def fake_urlopen(req, timeout=60):
        attempts["n"] += 1
        seen_auth.append(req.get_header("Authorization"))
        if attempts["n"] == 1:
            raise urllib.error.HTTPError(
                req.full_url, 429, "Rate limit", {"Retry-After": "0"}, None
            )
        return io.BytesIO(body)

    monkeypatch.setattr(model_j.urllib.request, "urlopen", fake_urlopen)
    dst = tmp_path / "m.safetensors"
    url = f"{model_j.HUB}/ProbeX/m/resolve/main/m.safetensors"
    model_j.download(url, dst, len(body), sha)
    assert dst.read_bytes() == body
    assert attempts["n"] == 2
    assert seen_auth == ["Bearer hf_test_token_value", "Bearer hf_test_token_value"]
