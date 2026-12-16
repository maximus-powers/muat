import pytest
import torch
from recurrent_parameter_generation.data import moment, validate
from recurrent_parameter_generation.rpg_arms import (
    BEHAVIOR,
    Codec,
    create,
    objective,
    sample,
)
from recurrent_parameter_generation.teachers import logits, permute, receiver


def test_gradient_and_sampling() -> None:
    torch.manual_seed(3)
    bank = {k: torch.stack([v, v * 1.2]) for k, v in receiver().state_dict().items()}
    codec = Codec(bank)
    x = torch.randn(20, 64)
    y = logits(bank, x)
    z = moment(x, y)
    net = create(x.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0)
    loss = objective(net, codec, codec.encode(bank), z, BEHAVIOR, receiver(), x, y)
    torch.autograd.backward(loss)
    before = []
    for group in (net.criteria.net, net.model):
        parameters = list(group.parameters())
        assert all(p.grad is not None and p.grad.isfinite().all() for p in parameters)
        assert sum(float(p.grad.abs().sum()) for p in parameters) > 0
        before.append((parameters, [p.detach().clone() for p in parameters]))
    opt.step()
    for parameters, saved in before:
        assert any(
            not torch.equal(p, q) for p, q in zip(parameters, saved, strict=True)
        )
    net.eval()
    assert torch.equal(sample(net, z, 5), sample(net, z, 5))
    assert not torch.equal(sample(net, z, 5), sample(net, z, 6))
    other, stats = permute(bank, x)
    assert stats["max_logit"] < 1e-5 and not torch.equal(
        bank["0.bias"], other["0.bias"]
    )


def test_development_rejects_sealed_and_duplicate_slots() -> None:
    validate(torch.arange(60, 70), 60, 80)
    for task in (torch.arange(71, 81), torch.zeros(10, dtype=torch.long)):
        with pytest.raises(ValueError):
            validate(task, 0, 80)


def test_profile_and_paired_statistic() -> None:
    from recurrent_parameter_generation.experiments import profile
    from recurrent_parameter_generation.score_frozen import paired_difference

    y = torch.randn(8, 32, 10)
    torch.testing.assert_close(profile(y, y), torch.ones(8))
    assert profile(y * 0, y).isnan().all()
    delta = paired_difference(torch.zeros(2, 8), torch.ones(2, 8))
    assert delta["mean"] == -1 and delta["descriptive_95"] == [-1, -1]
    with pytest.raises(ValueError):
        paired_difference(torch.zeros(1, 8), torch.ones(1, 8))


def test_seal_and_provenance() -> None:
    import json

    from recurrent_parameter_generation.data import ROOT, digest
    from recurrent_parameter_generation.dev_freeze import guard

    with pytest.raises(PermissionError):
        guard("open", ("/example/test",))
    source = json.loads((ROOT / "UPSTREAM_PROVENANCE.json").read_text())
    for k, v in source["sha256"].items():
        assert digest(ROOT / k) == v


def test_moment_has_null_directions() -> None:
    torch.manual_seed(41)
    x = torch.randn(256, 64, dtype=torch.float64)
    null = torch.linalg.qr(x, mode="complete").Q[:, 64]
    target = torch.full((256, 10), 0.1, dtype=x.dtype)
    perturbed = target.clone()
    perturbed[:, 0] += 0.1 * null
    perturbed[:, 1] -= 0.1 * null
    assert not torch.equal(target, perturbed)
    torch.testing.assert_close(
        moment(x, target.log()), moment(x, perturbed.log()), atol=1e-14, rtol=0
    )
