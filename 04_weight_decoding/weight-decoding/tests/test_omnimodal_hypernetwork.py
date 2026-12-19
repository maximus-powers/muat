import hashlib
import json
from pathlib import Path

import pytest
import torch
from torch import Tensor
from weight_decoding.omnimodal_hypernetwork import (
    CHARTS,
    MODES,
    STRATA,
    AtomProvenance,
    DomainScopedCleanDonorRouter,
    OmniModalUniversalHypernetwork,
    StreamingProbeSketchAccumulator,
)


def test_streaming() -> None:
    torch.manual_seed(3)
    x = torch.randn(281, 13, dtype=torch.double)
    y = torch.randn(281, 3, 7, dtype=torch.double)
    fit = StreamingProbeSketchAccumulator(13, 3, 7)
    with pytest.raises(ValueError):
        fit.solve_layer_atoms()
    for i, (a, b) in enumerate(
        zip(torch.split(x, 17), torch.split(y, 17), strict=True)
    ):
        fit.update(STRATA[i % 3], a, b)
    full = torch.linalg.solve(
        x.T @ x + torch.eye(13, dtype=torch.double) * 0.125, x.T @ y.flatten(1)
    )
    diff = (fit.solve_layer_atoms(0.125).flatten(0, 1).T - full).abs().max()
    assert diff < 1e-10
    assert fit.summary().shape == (128,)
    obs = fit.solve_layer_atoms(0.125, prune=[0, 1])
    assert not obs[:, :, :2].any()
    reduced = torch.linalg.lstsq(
        torch.cat((x[:, 2:], torch.eye(11, dtype=torch.double) * (0.125**0.5))),
        torch.cat((y.flatten(1), torch.zeros(11, 21, dtype=torch.double))),
    ).solution
    torch.testing.assert_close(
        obs[:, :, 2:].flatten(0, 1).T, reduced, atol=1e-10, rtol=0
    )
    with pytest.raises(ValueError):
        StreamingProbeSketchAccumulator(3584, 4096, 32)


def test_domain_scoping() -> None:
    suites = tuple(f"s{i}" for i in range(15))
    donors = [hashlib.sha256(str(i).encode()).hexdigest() for i in range(4)]
    panel = {
        key: {s: (i != j % 4) for j, s in enumerate(suites)}
        for i, key in enumerate(donors)
    }
    blocks = [
        AtomProvenance(
            i * 4, i * 4 + 4, (key,), tuple(s for s in suites if panel[key][s])
        )
        for i, key in enumerate(donors)
    ]
    router = DomainScopedCleanDonorRouter(4, blocks, panel)
    assert not any(all(row.values()) for row in panel.values())
    ids = torch.arange(16)
    for j, s in enumerate(suites):
        assert len(router.donors(s)) == 3
        w = router.mask(s, ids, torch.ones(16))
        assert w.sum() == 12 and not w.reshape(4, 4)[j % 4].any()
        router.verify(s, ids, w)
        with pytest.raises(ValueError):
            router.verify(s, ids, torch.ones(16))
    with pytest.raises(ValueError):
        AtomProvenance.deserialize(blocks[0].serialize().replace("s1", "s0"))
    with pytest.raises(ValueError):
        DomainScopedCleanDonorRouter(4, blocks, {})


def test_tagged_nonlinear_bridge() -> None:
    cfg = json.loads(
        (Path(__file__).parents[1] / "configs/omnimodal_hypernetwork.json").read_text()
    )
    assert (
        tuple(cfg["charts"]) == CHARTS
        and tuple(cfg["modes"]) == MODES
        and tuple(cfg["strata"]) == STRATA
    )
    torch.manual_seed(813)
    net = OmniModalUniversalHypernetwork(8, 3, 3, d_latent=cfg["d_latent"])
    z = torch.zeros(128)
    ops = torch.eye(4).expand(6, 4, 4)
    tags = torch.arange(6)
    # Swapping the two source waveforms flips the signed quadratic target.
    # Mean pooling has identical inputs. Swapping the tags on just the
    # reversed examples also gives identical multisets for opposing targets.
    swap = torch.tensor([1, 0, 2, 3, 4, 5])

    def predict(value: float, mode: str = MODES[0]) -> Tensor:
        x = torch.zeros(6, 128)
        x[0, 0], x[1, 0] = value, -value
        return net.condition(
            z, ops, tags, x, mode=mode, permutation=swap if value < 0 else tags
        )[:1]

    for mode in MODES[1:3]:
        torch.testing.assert_close(
            predict(-1, mode), predict(1, mode), atol=1e-6, rtol=0
        )
    opt = torch.optim.Adam(net.parameters(), lr=0.001)
    values = (-1.0, -0.5, 0.5, 1.0)
    for _ in range(500):
        loss = torch.stack([(predict(v) - v * abs(v)).square() for v in values]).mean()
        opt.zero_grad()
        torch.autograd.backward(loss)
        opt.step()
    assert max(abs(float(predict(v).detach()) - v * abs(v)) for v in values) < 0.07
    assert float(predict(0.75).detach()) > 0.2 and float(predict(-0.75).detach()) < -0.2
    sketches = torch.randn(6, 128)
    latent = net.condition(z, ops, tags, sketches)
    q = torch.linalg.qr(torch.randn_like(ops)).Q
    torch.testing.assert_close(latent, net.condition(z, q @ ops, tags, sketches))
    assert net.condition(z, ops, tags, sketches, mode=MODES[3]).isfinite().all()
    bank = net(latent)
    assert bank.left.shape == bank.right.shape == (3, 8)
    torch.testing.assert_close(net(latent, start=2, stop=6).down, bank.down[2:6])


def test_gradient_active_budget() -> None:
    from weight_decoding import count_gradient_active_parameters

    torch.manual_seed(19)
    net = OmniModalUniversalHypernetwork(8, 3, 3)
    z, ops, tags = torch.randn(128), torch.randn(6, 4, 4), torch.arange(6)
    sketches = torch.randn(6, 128)
    for mode in MODES[:3]:
        net.zero_grad(set_to_none=True)
        assert count_gradient_active_parameters(net) == 0
        latent = net.condition(
            z, ops, tags, sketches, mode=mode, permutation=tags.roll(1)
        )
        loss = torch.stack([t.square().mean() for t in net(latent)]).sum()
        torch.autograd.backward(loss)
        assert count_gradient_active_parameters(net) == sum(
            p.numel() for p in net.parameters()
        )
