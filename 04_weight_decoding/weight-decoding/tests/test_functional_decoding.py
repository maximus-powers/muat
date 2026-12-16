"""Contracts for train-only calibration and full-weight behavioral losses."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from weight_decoding import (
    TrainOnlyBehavioralCodeProjector,
    build_stratified_cifar_probe_bank,
    classifier_head_functional_kl_loss,
    conditioned_sample_models,
    differentiable_tokens_to_params,
    functional_kl_distillation_loss,
    reconstruct_subject_weights,
)
from weight_decoding.conditioning import condition, sense


class Images:
    train = True
    targets = [2, 0, 1] * 10

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, i):
        assert self.train
        return torch.full((3, 2, 2), float(i)), self.targets[i]


def test_stratified_training_only():
    data = Images()
    images, labels, digest = build_stratified_cifar_probe_bank(data, 3, 3)
    assert labels.bincount().tolist() == [3, 3, 3]
    assert (images[:, 0, 0, 0].diff() > 0).all()
    assert len(digest) == 64
    assert digest == build_stratified_cifar_probe_bank(data, 3, 3)[2]
    assert digest != build_stratified_cifar_probe_bank(data, 3, 3, seed=7)[2]
    with pytest.raises(ValueError):
        build_stratified_cifar_probe_bank(data, 11, 3)
    data.train = False
    with pytest.raises(ValueError, match="training split"):
        build_stratified_cifar_probe_bank(data, 3, 3)


def test_projector_has_no_untrained_axes_or_held_out_fit():
    torch.manual_seed(7)
    logits = torch.randn(5, 10, 3)
    projector = TrainOnlyBehavioralCodeProjector(128, 0.25)
    codes = projector.fit_transform(logits)
    assert codes.shape == (5, 128)
    assert torch.count_nonzero(codes[:, 4:]) == 0
    torch.testing.assert_close(codes.square().mean(1).sqrt(), torch.full((5,), 0.25))
    held = torch.randn_like(logits)
    separate = projector.transform(held[:1])
    joint = projector.transform(held)
    torch.testing.assert_close(separate, joint[:1])
    assert torch.count_nonzero(joint[:, 4:]) == 0
    torch.testing.assert_close(projector.transform(logits), codes)
    with pytest.raises(RuntimeError):
        projector.fit(held)
    constant = TrainOnlyBehavioralCodeProjector().fit(logits[:1].expand_as(logits))
    assert torch.count_nonzero(constant.transform(held)) == 0


def test_cnn_round_trip_and_distillation():
    # This integration uses the pinned experiment in the shared preflight image.
    pytest.importorskip("SANE")
    from SANE.datasets.dataset_auxiliaries import tokenize_checkpoint
    from SANE.models.def_net import CNN3

    from experiments.sane.muat.training import normalize

    torch.manual_seed(32)
    model = CNN3(3, "gelu", dropout=0.8, init_type="kaiming_normal")
    reference = model.state_dict()
    tokens, mask, pos = tokenize_checkpoint(reference, 289)
    assert tokens.shape == (93, 289)
    assert mask.sum() == sum(p.numel() for p in model.parameters()) == 10853
    normalized, stats = normalize(tokens[None], mask, pos.long())
    restored = differentiable_tokens_to_params(
        normalized[0], reference, pos, *stats, 289
    )
    assert restored.keys() == dict(model.named_parameters()).keys()
    for name, param in model.named_parameters():
        torch.testing.assert_close(restored[name], param, atol=1e-6, rtol=0)

    images = torch.randn(5, 3, 32, 32)
    teacher = model.eval()(images).detach()[None]
    prediction = (normalized + 0.1 * torch.randn_like(normalized)).requires_grad_()
    loss = functional_kl_distillation_loss(
        prediction, model.train(), images, teacher, pos, *stats
    )
    assert not model.training and loss.isfinite() and loss > 0
    loss.backward()
    gradient = prediction.grad[0]
    assert torch.isfinite(gradient).all()
    assert not gradient[~mask].any()
    for layer in range(5):
        assert gradient[pos[:, 1] == layer].abs().sum() > 0
    assert all(param.grad is None for param in model.parameters())


def test_real_feature_capture_and_chunked_classifier_loss():
    class Classifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(512, 100)

        def forward(self, x):
            return self.fc(x)

    model = Classifier()
    features = torch.randn(100, 512)
    pooled = []
    teacher, factors = sense(model, features, True, penultimate=pooled)
    torch.testing.assert_close(pooled[0], features)
    assert factors[0].shape == (32, 513)
    rows = torch.cat([model.fc.weight, model.fc.bias[:, None]], dim=1).detach()
    mean, std = rows.mean(), rows.std()
    tokens = F.pad((rows - mean) / std, (0, 63)).reshape(1, 200, 288)
    tokens = (tokens + 0.05 * torch.randn_like(tokens)).requires_grad_()
    loss = classifier_head_functional_kl_loss(
        tokens, features[None], teacher[None], mean, std
    )
    decoded = tokens.view(100, -1) * std + mean
    predicted = F.linear(features, decoded[:, :512], decoded[:, 512])
    expected = F.kl_div(
        (predicted / 2).log_softmax(1), (teacher / 2).softmax(1), reduction="batchmean"
    )
    torch.testing.assert_close(loss, 4 * expected)
    loss.backward()
    grad = tokens.grad.view(100, -1)
    assert grad[:, :512].abs().sum() > 0 and grad[:, 512].abs().sum() > 0
    assert not grad[:, 513:].any()


class IdentityCodec(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.encoder_comp = nn.Identity()
        self.config = {"training::windowsize": 4, "ae:max_positions": [100]}
        self.device = torch.device("cpu")

    def forward_encoder(self, x, pos):
        return self.model.encoder_comp(x)

    def forward_decoder(self, z, pos):
        return z


def test_anchor_codes_survive_mixed_halo_batches_once():
    module = IdentityCodec()
    raw = torch.zeros(2, 9, 4)
    codes = torch.arange(8).reshape(2, 4).float()

    def sample(ae_model, anchor_z):
        # Split across the boundary between two draws.
        windows = anchor_z.flip(0).reshape(6, 3, 4)
        return torch.cat([ae_model.forward_decoder(x, None) for x in windows.split(4)])

    result = conditioned_sample_models(module, codes, anchor_z=raw, sampler=sample)
    torch.testing.assert_close(result.view_as(raw), (raw + codes[:, None]).flip(0))
    with condition(module, codes[:1]):
        for n in (1, 3, 7):
            x = torch.zeros(n, 3, 4)
            torch.testing.assert_close(module.forward_encoder(x, None), x + codes[0])
    torch.testing.assert_close(module.forward_encoder(raw, None), raw)


def test_odd_length_halo_reconstruction_uses_subject_code():
    module = IdentityCodec()
    data = SimpleNamespace(
        x=torch.randn(2, 11, 4),
        pos=torch.tensor([[i, 0, i] for i in range(11)]),
        stats=(torch.tensor([0.5]), torch.tensor([2.0])),
        code=torch.tensor([[0.0] * 4, [0.25] * 4]),
    )
    reference = {"fc.weight": torch.empty(11, 4)}
    state = reconstruct_subject_weights(module, data, 1, reference)
    torch.testing.assert_close(state["fc.weight"], 2 * (data.x[1] + 0.25) + 0.5)


def test_functional_call_matches_batched_linear_classifiers():
    torch.manual_seed(17)
    template = nn.Sequential(nn.Dropout(0.9), nn.Linear(3, 2))
    tokens = torch.randn(2, 2, 5, requires_grad=True)
    pos = torch.tensor([[0, 0, 0], [1, 0, 1]])
    probes = torch.randn(4, 3)
    teacher = torch.randn(2, 4, 2, requires_grad=True)
    loss = functional_kl_distillation_loss(
        tokens, template, probes, teacher, pos, torch.zeros(1), torch.ones(1), 3
    )
    expected = []
    for rows, logits in zip(tokens, teacher, strict=True):
        y = F.linear(probes, rows[:, :3], rows[:, 3])
        expected.append(
            F.kl_div(
                (y / 3).log_softmax(-1),
                (logits / 3).softmax(-1),
                reduction="batchmean",
            )
        )
    torch.testing.assert_close(loss, 9 * torch.stack(expected).mean())
    loss.backward()
    assert not template.training
    assert teacher.grad is None
    assert tokens.grad[..., :4].abs().sum() > 0
    assert not tokens.grad[..., 4].any()
