"""Executable contracts for whole-network tokenization, training and generation."""

import io
import json
from zipfile import ZipFile

import pytest
import torch
from torch import nn

from experiments.sane.muat import evaluation, runner, training, zoo
from experiments.sane.muat_dropin import (
    balance_pair,
    canonicalize,
    condition,
    project,
    pullback,
    sense,
    window_loss,
)
from SANE.datasets.dataset_auxiliaries import tokenize_checkpoint, tokens_to_checkpoint
from SANE.models.def_AE import AE
from SANE.models.def_net import CNN3, ResNet18


@pytest.fixture(autouse=True)
def deterministic():
    evaluation.seed_all()


@pytest.fixture
def subjects():
    return [
        zoo.Subject(
            CNN3(3, "relu", init_type="kaiming_normal").state_dict(),
            (0.5 + i / 20, i / 10),
            {"model::nlin": "relu", "optim::lr": i / 10},
            25,
        )
        for i in range(4)
    ]


@pytest.fixture
def config():
    return {
        **training.configuration(False, "cpu"),
        "ae:d_model": 16,
        "ae:lat_dim": 8,
        "ae:nhead": 2,
        "ae:num_layers": 1,
        "training::windowsize": 16,
        "training::epochs_train": 2,
        "trainset::batchsize": 2,
    }


@pytest.mark.parametrize("resnet", [True, False])
def test_token_round_trip(resnet):
    state = (ResNet18(out_dim=100) if resnet else CNN3(3)).state_dict()
    width = 288 if resnet else 289
    tokens, mask, positions = tokenize_checkpoint(state, width)
    assert tokens.shape[1] == width
    assert torch.count_nonzero(tokens[~mask]) == 0
    assert positions.shape[1] == 3
    restored = tokens_to_checkpoint(tokens, positions, state)
    for name in state:
        torch.testing.assert_close(restored[name], state[name])


@pytest.mark.parametrize("arm", ["SANE", "MUAT", "M2", "Pullback"])
def test_real_training_step(subjects, config, arm):
    five = subjects + [subjects[0]]
    data = training.encode_subjects(five, arm, config)
    cfg = {**config, "trainset::batchsize": 4}
    initial = training.AEModule({**cfg, "training::steps_per_epoch": 2})
    module = training.pretrain(data, cfg, arm)
    assert isinstance(module.model, AE)
    assert not torch.equal(
        initial.model.tokenizer.weight, module.model.tokenizer.weight
    )
    assert sum(p.numel() for p in initial.parameters()) == sum(
        p.numel() for p in module.parameters()
    )
    assert module.scheduler.last_epoch == 4
    features, _ = training.summarize(module, data)
    assert features.shape == (5, 8) and features.isfinite().all()


def test_sampling_and_warm_start(subjects, config):
    data = training.encode_subjects(subjects, "MUAT", config)
    module = training.pretrain(data, config, "MUAT")
    _, anchors = training.summarize(module, data, anchors=3)
    states = training.generate(module, data, anchors, subjects[0].state)
    assert len(states) == 2
    key = "module_list.0.weight"
    assert not torch.equal(states[0][key], states[1][key])
    batch = [(evaluation.panel(count=4), torch.arange(4))]
    test = [(evaluation.panel(count=4, key="test"), torch.arange(4))]
    scores = runner.warm_start(subjects[0].network, states, batch, test, "cpu")
    assert all(0 <= value <= 1 for value in scores.values())


@pytest.mark.parametrize(
    "arm",
    ["Task-Shuffled", "Train-Fold Mean", "Constant-Code", "Hyperparameter Metadata"],
)
def test_control_codes(arm, subjects, config):
    train = training.encode_subjects(subjects, arm, config)
    val = training.encode_subjects(subjects[::-1], arm, config, train)
    assert val.code.shape == (4, 8)
    assert val.augmented is None
    if arm in ("Train-Fold Mean", "Constant-Code"):
        torch.testing.assert_close(val.code, train.code[0].expand_as(val.code))
    else:
        assert not torch.equal(val.code, train.code)


@pytest.mark.parametrize("architecture", ["cnn", "resnet"])
def test_balance_preserves_logits(architecture):
    model = (
        CNN3(3, "relu", init_type="kaiming_normal")
        if architecture == "cnn"
        else ResNet18(out_dim=100)
    ).eval()
    images = evaluation.panel(count=2)
    with torch.no_grad():
        before = model(images)
        torch.testing.assert_close(
            canonicalize(model)(images), before, atol=2e-4, rtol=2e-4
        )


def test_balance_equalizes_norms():
    a, b = nn.Linear(5, 3), nn.Linear(3, 2)
    balance_pair(a, b)
    left = torch.cat([a.weight, a.bias[:, None]], 1).norm(dim=1)
    torch.testing.assert_close(left, b.weight.norm(dim=0))


def test_repeated_chunk_cross_terms():
    delta = torch.tensor([[1.0, 0.0, -1.0, 0.0]], requires_grad=True)
    x = torch.ones(2, 4)
    assert pullback(delta, x) == 0
    assert pullback(delta[:, :2], x[:, :2]) == 1
    pos = torch.tensor([[0, 0, 0], [1, 0, 0]])
    loss = window_loss(delta.view(1, 2, 2), pos, [{0: x}], [1], [0])
    loss.backward()
    assert loss.item() == 0 and not delta.grad.any()


def test_pullback_matches_dense_covariance():
    x, delta = torch.randn(5, 17), torch.randn(4, 17)
    expected = torch.trace(delta @ (x.T @ x / 5) @ delta.T)
    torch.testing.assert_close(pullback(delta, x), expected)


def test_skip_partial_rows():
    pos = torch.tensor([[0, 0, 0], [1, 0, 0], [2, 0, 1], [3, 0, 1]])
    factors = [{0: torch.ones(1, 4)}]
    assert window_loss(torch.ones(1, 3, 2), pos, factors, [1], [1]) == 16


def test_condition_is_temporary(config):
    module = training.AEModule({**config, "training::steps_per_epoch": 2})
    x = torch.randn(2, 16, 289)
    pos = torch.zeros(2, 16, 3, dtype=torch.long)
    base = module.forward_encoder(x, pos)
    with condition(module, torch.ones(2, 8)):
        torch.testing.assert_close(module.forward_encoder(x, pos), base + 1)
    torch.testing.assert_close(module.forward_encoder(x, pos), base)


def test_panel_and_projection_keys(subjects):
    model = subjects[0].network()
    panel = evaluation.panel(count=4)
    logits, factors = sense(model, panel, True)
    assert factors[0].size(1) == 28
    assert not torch.equal(panel, evaluation.panel(count=4, key="different"))
    assert not torch.equal(project(logits, 8), project(logits, 8, 1))


def test_complete_trajectory_partition():
    subjects = [f"seed-{n}" for n in range(40)]
    parts = zoo.split_subjects(subjects)
    assert parts == zoo.split_subjects(reversed(subjects))
    assert list(map(len, parts.values())) == [28, 6, 6]


def test_archive_loader(subjects):
    buffer = io.BytesIO()
    torch.save(subjects[0].state, buffer)
    with ZipFile(io.BytesIO(), "w") as data:
        for i in range(20):
            name = f"zoo/{i}"
            records = []
            for epoch in range(21, 26):
                path = f"{name}/checkpoint_{epoch:06d}/checkpoints"
                data.writestr(path, buffer.getvalue())
                records.append(
                    json.dumps(
                        dict(training_iteration=epoch, train_acc=0.75, test_acc=0.5)
                    )
                )
            data.writestr(name + "/params.json", json.dumps(subjects[0].config))
            data.writestr(name + "/result.json", "\n".join(records))
        files, parts = zoo.index(data, "cnn")
        val = zoo.read_subjects(data, files, parts, "val")
    assert len(val) == 15
    assert val[0].target == (0.5, 0.25)


def test_fit_guard():
    with pytest.raises(RuntimeError, match="EVAL_ACCESSED_BEFORE_FREEZE"):
        evaluation.fit_then_score(lambda: evaluation.check_split("test"), str)
    assert evaluation.fit_then_score(lambda: 2, lambda value: value + 1) == 3


def test_permutation_preserves_function(subjects):
    model = subjects[0].network().eval()
    panel = evaluation.panel(count=3)
    expected = model(panel)
    model.load_state_dict(zoo.permuted(model.state_dict(), torch.Generator()))
    torch.testing.assert_close(model(panel), expected, atol=2e-5, rtol=2e-5)


def test_vendored_property_readout(subjects):
    features = torch.eye(4)
    predict = runner.fit_properties(features, subjects, features, subjects)
    predictions = predict(features, torch.tensor([s.target for s in subjects]))
    assert predictions.shape == (4, 2)
    assert abs(predictions[0, 0] - 0.5) < 1e-3


def test_range_reader_zip_and_retry(monkeypatch):
    import random
    import urllib.error
    from zipfile import ZIP_DEFLATED

    rng = random.Random(7)
    blob_a = bytes(rng.randrange(256) for _ in range(6000))
    blob_b = bytes(rng.randrange(256) for _ in range(9000))
    raw = io.BytesIO()
    with ZipFile(raw, "w", compression=ZIP_DEFLATED) as zf:
        zf.writestr("a/params.json", '{"model::nlin": "gelu"}')
        zf.writestr("a/ckpt.bin", blob_a)
        zf.writestr("b/payload.bin", blob_b)
    payload = raw.getvalue()
    calls = []

    class Resp:
        status = 206

        def __init__(self, data):
            self._data = data

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return self._data

    def fake_urlopen(req, timeout=180):
        calls.append(req.headers["Range"])
        if len(calls) == 1:
            raise urllib.error.HTTPError(
                req.full_url, 429, "Too Many Requests", {"Retry-After": "0"}, None
            )
        start, end = map(int, req.headers["Range"].removeprefix("bytes=").split("-"))
        return Resp(payload[start : end + 1])

    monkeypatch.setattr(zoo.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(zoo.time, "sleep", lambda _: None)
    reader = zoo.RangeReader(
        "https://zenodo.org/records/1/files/x.zip", len(payload), 128
    )
    with ZipFile(reader) as zf:
        assert json.loads(zf.read("a/params.json"))["model::nlin"] == "gelu"
        assert zf.read("b/payload.bin") == blob_b
        assert zf.read("a/ckpt.bin") == blob_a
    reader.seek(0)
    assert reader.read(20) == payload[:20]
    reader.seek(10)
    assert reader.read(500) == payload[10:510]
    assert len(calls) >= 6


def test_functional_comparison(tmp_path, config, monkeypatch):
    from torch.utils.data import DataLoader, TensorDataset

    arms = runner.variants("functional")
    parts = {k: [f"{k}-{i}" for i in range(4)] for k in evaluation.SPLITS}
    subjects = {
        split: [
            zoo.Subject(
                CNN3(3, "gelu", init_type="kaiming_normal").state_dict(),
                (0.5 + i / 20, i / 10),
                {"model::nlin": "gelu"},
                25,
            )
            for i in range(4)
        ]
        for split in parts
    }
    spec = runner.settings("cnn")
    model = training.AEModule({**config, "training::steps_per_epoch": 2})
    spec.update(
        parameters=sum(p.numel() for p in model.parameters()),
        split_sha256=evaluation.validate_partitions(parts),
        per_class=1,
    )

    def cifar(folder, resnet, train):
        evaluation.check_split("train" if train else "test")
        dataset = TensorDataset(torch.randn(10, 3, 32, 32), torch.arange(10))
        dataset.train = train
        return DataLoader(dataset, batch_size=10)

    def read(data, files, parts, split):
        evaluation.check_split(split)
        return subjects[split]

    def reject_panel(*args, **kwargs):
        raise AssertionError("Unexpected procedural probes")

    monkeypatch.setattr(runner, "index", lambda *args: ({}, parts))
    monkeypatch.setattr(runner, "settings", lambda name: spec)
    monkeypatch.setattr(runner, "configuration", lambda *args: config.copy())
    monkeypatch.setattr(runner, "read_subjects", read)
    monkeypatch.setattr(runner, "align", lambda *args: None)
    monkeypatch.setattr(runner, "cifar", cifar)
    monkeypatch.setattr(training, "panel", reject_panel)
    monkeypatch.setattr(training, "project", reject_panel)
    commits = []

    def committed():
        path = tmp_path / "sane-functional-cnn.partial.json"
        commits.append(list(json.loads(path.read_text())["cnn"]["parameters"]))

    result = runner.run_zoo(None, "cnn", "functional", tmp_path, "cpu", committed)
    assert commits == [arms[:i] for i in range(1, 8)]
    assert len(result["table"]) == 12
    for metric in ("reconstructed accuracy", "teacher agreement"):
        row = result["table"][metric]
        assert row[evaluation.COLUMNS[0]] is None
        assert 0 <= row[evaluation.COLUMNS[1]] <= 1
        assert 0 <= row[evaluation.COLUMNS[2]] <= 1
        assert set(row[evaluation.COLUMNS[3]]) == set(arms[2:])


def test_functional_resnet_penalty(config):
    from experiments.sane.muat.functional import Observations, functional_penalty

    config.update(
        {
            "ae:i_dim": 288,
            "ae:max_positions": [300, 10, 120],
            "functional": runner.settings("resnet"),
        }
    )
    module = training.AEModule({**config, "training::steps_per_epoch": 2})
    observations = Observations(
        images=torch.randn(3, 3, 32, 32),
        logits=torch.randn(2, 3, 100),
        penultimate=torch.randn(2, 3, 512),
    )
    positions = [[i, 0, i] for i in range(16)]
    positions.extend([16 + i, 1, i // 2] for i in range(200))
    tokens = training.Tokens(
        x=torch.randn(2, 216, 288),
        mask=torch.ones(216, 288, dtype=torch.bool),
        pos=torch.tensor(positions),
        code=None,
        factors=[{0: torch.randn(4, 27)} for _ in range(2)],
        stats=(torch.zeros(2), torch.ones(2)),
        observations=observations,
    )
    error = torch.randn(2, 16, 288, requires_grad=True)
    loss = functional_penalty(
        module, tokens, torch.arange(2), torch.tensor([0, 0]), error
    )
    loss.backward()
    assert error.grad.abs().sum() > 0
    assert module.model.detokenizer.weight.grad.abs().sum() > 0
