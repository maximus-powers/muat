import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from behavioral_algebra import BridgeAnchorObservation, UniversalOmniLatentAtlas
from behavioral_algebra.pareto import NaturalStopMetrics
from torch import Tensor
from weight_decoding import (
    DonorResponse,
    HarvestedMixture,
    OmniModalAtlasDonorHarvester,
)
from weight_decoding.atomic_micro_expert_factorizer import SpecialistDelta, SwiGLU
from weight_decoding.omnimodal_donor_bridge import CircuitFit, RetentionPanel
from weight_decoding.zero_sgd_routers import PEERProductKeyRouter


def planted() -> tuple[
    UniversalOmniLatentAtlas, dict[str, DonorResponse], dict[str, dict[str, bool]]
]:
    atlas = UniversalOmniLatentAtlas(
        [
            BridgeAnchorObservation(str(i), {"text": [i], "audio": [-i]})
            for i in range(6)
        ],
        d_z=1,
        reference_chart="text",
    )
    donors = {}
    mask = {}
    for i, (family, size) in enumerate(
        (("SSM", 0.5), ("VLM", 7), ("Audio", 72), ("Llama", 671))
    ):
        atlas.register_donor(family, "audio", [-i], {"chartqa": float(i)})
        x = torch.zeros(4, 3)
        x[i] = torch.tensor([1.0, -2.0, 0.0])
        donors[family] = DonorResponse(family, size, x, (torch.eye(3), torch.eye(3, 2)))
        mask[family] = {"chartqa": True}
    return atlas, donors, mask


def harvest(goal: Tensor, blocked: tuple[str, ...] = ()) -> HarvestedMixture:
    atlas, donors, mask = planted()
    for name in blocked:
        mask[name]["chartqa"] = False
    return OmniModalAtlasDonorHarvester().harvest(
        atlas,
        [0],
        "chartqa",
        mask,
        donors,
        receiver=torch.zeros(4, 2),
        target_delta=goal,
        rays=torch.eye(2),
    )


def test_receiver_residuals_and_ridge() -> None:
    target = torch.tensor([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]])
    mix = harvest(target)
    assert mix.checkpoints == ("SSM", "VLM", "Audio", "Llama")
    for i, donor in enumerate(mix.specialists):
        assert (
            isinstance(donor, SpecialistDelta)
            and donor.mink_clean
            and donor.cone_projected
        )
        assert donor.response_delta is not None and donor.delta is None
        assert donor.response_delta.shape == (4, 2)
        assert (
            donor.response_delta[i, 0] > 0.99
            and not donor.response_delta[:, 1].count_nonzero()
        )
    torch.testing.assert_close(
        mix.response_delta, target.double(), rtol=0.002, atol=1e-8
    )
    clean = harvest(target, ("Audio",))
    assert "Audio" not in clean.checkpoints and clean.response_delta[2, 0] == 0
    with pytest.raises(ValueError, match="eligible"):
        harvest(target, mix.checkpoints)


def test_identity_and_dense_widths() -> None:
    torch.manual_seed(11)
    fit = torch.randn(4, 2)
    base = SwiGLU(torch.randn(10, 2), torch.randn(10, 2), torch.randn(2, 10))
    editor = OmniModalAtlasDonorHarvester()
    zero = harvest(torch.zeros_like(fit))
    assert not zero.weights.numel() and not zero.response_delta.count_nonzero()
    assert editor.dense(base, fit, zero, extra_width=3) is base
    mix = harvest(torch.ones_like(fit))
    for extra in (0, 3):
        candidate = editor.dense(base, fit, mix, extra_width=extra)
        assert len(candidate.gate) == 10 + extra
        features = candidate.features(fit).double()
        gram = features @ features.T
        expected = gram @ torch.linalg.solve(
            gram + editor.ridge * torch.eye(len(fit), dtype=gram.dtype),
            mix.response_delta,
        )
        actual = (candidate(fit) - base(fit)).double()
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
        assert (actual - mix.response_delta).norm() < mix.response_delta.norm()


def test_myopic_placement_and_exact_native_product_keys() -> None:
    editor = OmniModalAtlasDonorHarvester()
    load = torch.tensor([0.1, 0.5, 0.4, 0.9])
    leverage = torch.ones(4)
    assert editor.placement(load, leverage).mlp_only_layers == (0, 2)
    torch.manual_seed(19)
    x = torch.randn(64, 4)
    labels = torch.arange(64)
    gate = editor.native_gate(x, labels)
    peer = PEERProductKeyRouter.fit(x, labels)
    torch.testing.assert_close(
        (x @ gate.T).softmax(-1).topk(8).values, peer.route(x, 8).probabilities
    )
    assert replace(editor, router="shrinkage").native_gate(x, labels).shape == (64, 4)
    calls = []

    def panel(i: int) -> CircuitFit:
        calls.append(i)
        base = SwiGLU(
            torch.randn(8192, 4) * 0.1,
            torch.randn(8192, 4) * 0.1,
            torch.randn(4, 8192) * 0.1,
        )
        fit = x.clone()
        fit[:, 0] = 1
        residual = torch.rand_like(x)
        donor = SpecialistDelta(
            source="frontier",
            mink_clean=True,
            cone_projected=True,
            response_delta=residual,
        )
        mixture = HarvestedMixture(("sample",), (donor,), torch.ones(1), residual)
        return CircuitFit(base, fit, mixture, labels, -fit)

    layers = editor.compile_myopic(load, leverage, panel)
    assert calls == [1, 3] and set(layers) == {1, 3}
    assert all(
        len(layer.atoms) == 64 and layer.gate.shape == (72, 4)
        for layer in layers.values()
    )


def test_retention_and_config() -> None:
    values = json.loads(
        (Path(__file__).parents[1] / "configs/omnimodal_donor_bridge.json").read_text()
    )
    editor = OmniModalAtlasDonorHarvester(**values)
    assert editor.sweep_controller().low_baseline_max_repetition_delta == 0.0015
    metrics = NaturalStopMetrics(128, 1.0, 0.01)
    panel = RetentionPanel(metrics, metrics, 1.0)
    editor.require_retention(panel, panel)
    with pytest.raises(ValueError, match="veto"):
        editor.require_retention(panel, replace(panel, perplexity_ratio=1.02))
    with pytest.raises(ValueError, match="veto"):
        editor.require_retention(
            replace(panel, edited=replace(metrics, repetition_rate=0.02)), panel
        )
    for key, value in (
        ("ridge", 0),
        ("top_k", 0),
        ("sparse_fraction", 1),
        ("router", "bad"),
    ):
        with pytest.raises(ValueError):
            OmniModalAtlasDonorHarvester(**{**values, key: value})
    with pytest.raises(ValueError):
        DonorResponse("ssm", 672, torch.zeros(4, 2))
    with pytest.raises(ValueError):
        harvest(torch.zeros(4, 3))
    with pytest.raises(ValueError):
        harvest(torch.full((4, 2), float("nan")))


@pytest.mark.parametrize(
    ("d_model", "d_ff", "seed", "weight_dtype", "act_dtype", "router_kind"),
    [
        (1536, 8960, 2026, torch.bfloat16, torch.float32, "peer"),
        (1536, 8960, 2026, torch.bfloat16, torch.float32, "shrinkage"),
        (1536, 8960, 2026, torch.float16, torch.float32, "shrinkage"),
        (1536, 8960, 1831, torch.float16, torch.float64, "shrinkage"),
        (3584, 18944, 2026, torch.bfloat16, torch.float32, "shrinkage"),
        (3584, 18944, 2026, torch.float16, torch.float64, "shrinkage"),
        (3584, 18944, 2026, torch.bfloat16, torch.float64, "peer"),
    ],
)
def test_mixed_precision_compilation_and_native_routing(
    d_model: int,
    d_ff: int,
    seed: int,
    weight_dtype: torch.dtype,
    act_dtype: torch.dtype,
    router_kind: str,
) -> None:
    from weight_decoding.atomic_micro_expert_factorizer import (
        AtomicMicroExpertFactorizer,
    )

    torch.manual_seed(seed)
    editor = OmniModalAtlasDonorHarvester(
        router=router_kind,  # type: ignore[arg-type]
        k_max=8,
    )
    load = torch.tensor([0.2, 0.9], dtype=torch.float32)
    leverage = torch.ones(2, dtype=torch.float32)

    x = torch.randn(64, d_model, dtype=act_dtype)
    x[:, 0] = 1.5
    boiler = -x.clone()
    labels = torch.arange(64)
    residual = 0.05 * torch.randn(64, d_model, dtype=act_dtype)

    base = SwiGLU(
        (torch.randn(d_ff, d_model) * 0.02).to(weight_dtype),
        (torch.randn(d_ff, d_model) * 0.02).to(weight_dtype),
        (torch.randn(d_model, d_ff) * 0.02).to(weight_dtype),
    )
    donor = SpecialistDelta(
        source="frontier",
        mink_clean=True,
        cone_projected=True,
        response_delta=residual,
    )
    mixture = HarvestedMixture(("clean_donor",), (donor,), torch.ones(1), residual)

    if d_model == 1536 and seed == 2026 and router_kind == "peer":
        dense_a = editor.dense(base, x, mixture, extra_width=0)
        dense_b1 = editor.dense(base, x, mixture, extra_width=128)
        assert dense_a.gate.dtype == weight_dtype and dense_a.down.dtype == weight_dtype
        assert (
            dense_b1.gate.shape == (d_ff + 128, d_model)
            and dense_b1.down.dtype == weight_dtype
        )

    layers = editor.compile_myopic(
        load,
        leverage,
        lambda _idx: CircuitFit(base, x, mixture, labels, boiler),
        factorizer=AtomicMicroExpertFactorizer(),
    )
    assert set(layers) == {1}
    compiled = layers[1]
    assert len(compiled.atoms) == 64
    assert compiled.gate.dtype == weight_dtype
    assert all(
        a.gate.dtype == weight_dtype and a.down.dtype == weight_dtype
        for a in compiled.atoms
    )

    # Verify exact native Qwen2MoeTopKRouter semantics in receiver precision
    xb = boiler.to(weight_dtype)
    xs = x.to(weight_dtype)
    logits_b = xb @ compiled.gate.T
    logits_s = xs @ compiled.gate.T
    assert torch.isfinite(logits_b).all() and torch.isfinite(logits_s).all()
    top_b = logits_b.float().softmax(-1).topk(8, dim=-1)
    top_s = logits_s.float().softmax(-1).topk(8, dim=-1)
    assert torch.isfinite(top_b.values).all() and torch.isfinite(top_s.values).all()
    wins_b = logits_b[:, -1] > logits_b[:, :64].amax(dim=1)
    skip = float(((top_b.indices >= 64).all(dim=1) & wins_b).double().mean())
    capture = float((top_s.indices >= 64).any(dim=1).double().mean())
    assert skip >= 0.65
    assert capture <= 0.25


def test_anchored_weight_delta_donor_preserved_across_mixed_precision() -> None:
    torch.manual_seed(77)
    d_model, d_ff = 64, 8192
    editor = OmniModalAtlasDonorHarvester(router="shrinkage", k_max=8)
    load = torch.tensor([0.1, 0.8])
    leverage = torch.ones(2)
    x = torch.randn(64, d_model, dtype=torch.float32)
    x[:, 0] = 1.5
    boiler = -x.clone()
    labels = torch.arange(64)

    base_bf16 = SwiGLU(
        (torch.randn(d_ff, d_model) * 0.05).to(torch.bfloat16),
        (torch.randn(d_ff, d_model) * 0.05).to(torch.bfloat16),
        (torch.randn(d_model, d_ff) * 0.05).to(torch.bfloat16),
    )
    weight_delta = SwiGLU(
        torch.randn(d_ff, d_model) * 0.01,
        torch.randn(d_ff, d_model) * 0.01,
        torch.randn(d_model, d_ff) * 0.01,
    )
    anchored_donor = SpecialistDelta(
        delta=weight_delta,
        anchor=torch.eye(d_model, dtype=torch.float32),
        source="wild",
        mink_clean=True,
        cone_projected=False,
    )
    residual = 0.02 * torch.randn(64, d_model, dtype=torch.float32)
    mixture = HarvestedMixture(
        ("anchored_wild_donor",), (anchored_donor,), torch.ones(1), residual
    )
    layers = editor.compile_myopic(
        load,
        leverage,
        lambda _idx: CircuitFit(base_bf16, x, mixture, labels, boiler),
    )
    assert set(layers) == {1}
    assert len(layers[1].atoms) == 64
    assert layers[1].gate.dtype == torch.bfloat16
