import json
from pathlib import Path

import pytest
import torch
from torch import Tensor, nn
from weight_decoding.atomic_micro_expert_factorizer import SwiGLU
from weight_decoding.circuit_of_experts import (
    CircuitLayer,
    LiveRoutedCircuitCompiler,
    NullSinkDynamicKCalibrator,
    PersistentCircuitMomentumBus,
    SuperpositionMoEDepthAllocator,
    export_qwen2_moe_circuit_checkpoint,
    mutual_information,
    switch_churn,
)
from weight_decoding.zero_sgd_routers import CosinePromptGate, RidgeMixtureTargetRouter


def constant_atom(width: int) -> SwiGLU:
    return SwiGLU(
        torch.ones(128, width), torch.ones(128, width), torch.ones(width, 128) / 128
    )


@pytest.mark.parametrize("sinks_only", [False, True])
@torch.no_grad()
def test_native_checkpoint(tmp_path: Path, sinks_only: bool) -> None:
    transformers = pytest.importorskip("transformers", minversion="4.57.6")
    config = transformers.Qwen2Config(
        vocab_size=43,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=sinks_only,
    )
    source = transformers.Qwen2ForCausalLM(config).float().eval()
    ids = torch.tensor([[2, 3, 5, 7], [9, 11, 13, 17]])
    seen: list[Tensor] = []

    def capture(module: nn.Module, args: tuple[Tensor, ...]) -> None:
        seen.append(args[0].flatten(0, 1))

    trunk = source.model.layers[1].mlp
    hook = trunk.register_forward_pre_hook(capture)
    reference = source(ids).logits
    hook.remove()
    real = torch.zeros(2, 16)
    atom = constant_atom(16)
    if sinks_only:
        real[:, 0] = torch.tensor([2.0, -2.0])
        gate = NullSinkDynamicKCalibrator(2).fit(real, seen[0])
    else:
        atom = atom._replace(down=torch.zeros_like(atom.down))
        gate = torch.cat((real, -torch.ones_like(real)))
    export_qwen2_moe_circuit_checkpoint(
        source, {1: CircuitLayer((atom, atom), gate)}, tmp_path
    )
    model = transformers.AutoModelForCausalLM.from_pretrained(
        tmp_path, trust_remote_code=False
    ).eval()
    assert isinstance(model, transformers.Qwen2MoeForCausalLM)
    assert (
        model.config.mlp_only_layers,
        model.config.num_experts,
        model.config.num_experts_per_tok,
    ) == ([0, 2], 4, 2)
    assert model.config.moe_intermediate_size == 128
    assert model.config.shared_expert_intermediate_size == 32
    assert model.config.norm_topk_prob is False
    assert [type(layer.mlp).__name__ for layer in model.model.layers] == [
        "Qwen2MoeMLP",
        "Qwen2MoeSparseMoeBlock",
        "Qwen2MoeMLP",
    ]
    sparse = model.model.layers[1].mlp
    assert torch.equal(
        sparse.shared_expert.down_proj.weight, 2 * trunk.down_proj.weight
    )
    assert not sparse.shared_expert_gate.weight.count_nonzero()
    if sinks_only:
        assert ((seen[0] @ sparse.gate.weight.T).topk(2).indices >= 2).all()
    if isinstance(sparse.experts, nn.ModuleList):
        for sink in sparse.experts[2:]:
            assert not sink.get_parameter("down_proj.weight").count_nonzero()
    else:
        assert not sparse.experts.down_proj[2:].count_nonzero()
    error = (model(ids).logits - reference).abs().max().item()
    assert error < 1e-6
    assert error == 0.0
    if sinks_only:
        # A held-aside direction orthogonal to the saved sink row admits one atom.
        sink_row = sparse.gate.weight[-1]
        direction = torch.eye(16)[0] - sink_row[0] * sink_row / sink_row.square().sum()
        token = (direction / direction[0]).reshape(1, 1, 16)
        p = (token @ sparse.gate.weight.T).softmax(-1)
        winners = p.topk(2).indices.flatten()
        assert winners[0] == 0 and winners[1] >= 2
        output = sparse(token)
        correction = (output[0] if isinstance(output, tuple) else output) - trunk(token)
        exact = p[..., 0:1] * atom(token)
        torch.testing.assert_close(correction, exact, atol=1e-6, rtol=0)
        assert not torch.allclose(
            correction, exact / p.topk(2).values.sum(-1, keepdim=True)
        )


@pytest.mark.parametrize("variant", ["standard", "linear", "directory"])
@torch.no_grad()
def test_qwen2_checkpoint_config(tmp_path: Path, variant: str) -> None:
    transformers = pytest.importorskip("transformers", minversion="4.57.6")
    theta = 1_000_000.0
    scaling = {"rope_type": "linear", "factor": 2.0} if variant == "linear" else None
    settings = {
        "vocab_size": 256,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-5,
        "sliding_window": None,
        "use_sliding_window": False,
        "max_window_layers": 2,
        "attention_dropout": 0.1,
        "initializer_range": 0.01,
        "tie_word_embeddings": True,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
    }
    config = transformers.Qwen2Config(
        **settings,
        hidden_size=128,
        intermediate_size=384,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=2,
        rope_theta=theta,
        rope_scaling=scaling,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(8632)
        source = transformers.Qwen2ForCausalLM(config).float().eval()
        gate = torch.randn(4, 128)
    source.generation_config.eos_token_id = [2, 3]
    if variant == "directory":
        receiver = tmp_path / "receiver"
        source.save_pretrained(receiver)
        path = receiver / "config.json"
        raw = json.loads(path.read_text())
        raw.pop("rope_parameters", None)
        settings["sliding_window"] = 64
        raw.update(rope_theta=theta, sliding_window=settings["sliding_window"])
        path.write_text(json.dumps(raw))
        source = transformers.Qwen2ForCausalLM.from_pretrained(receiver).eval()
        # Simulate a loader retaining only its default in the config after
        # initializing the rotary embeddings from the checkpoint.
        parameters = getattr(source.config, "rope_parameters", None)
        if isinstance(parameters, dict):
            parameters["rope_theta"] = 10_000.0
        else:
            source.config.rope_theta = 10_000.0
    atom = constant_atom(128)._replace(down=torch.zeros(128, 128))
    export_qwen2_moe_circuit_checkpoint(
        source, {1: CircuitLayer((atom, atom), gate)}, tmp_path
    )

    # Transformers 4 and vLLM read the top-level value even with nested RoPE.
    saved = json.loads((tmp_path / "config.json").read_text())
    assert saved["rope_theta"] == theta
    if "rope_parameters" in saved:
        assert saved["rope_parameters"]["rope_theta"] == theta
    if variant == "linear":
        assert saved["rope_scaling"] == {"rope_type": "linear", "factor": 2.0}
    for key, value in settings.items():
        assert saved[key] == value
    generation = json.loads((tmp_path / "generation_config.json").read_text())
    assert generation["bos_token_id"] == 1
    assert generation["eos_token_id"] == [2, 3]
    assert generation["pad_token_id"] == 0

    model = transformers.AutoModelForCausalLM.from_pretrained(
        tmp_path, trust_remote_code=False, dtype=torch.float32
    ).eval()
    assert model.generation_config.eos_token_id == [2, 3]
    ids = torch.tensor([[5, 8, 12, 44, 63], [3, 7, 33, 11, 19], [17, 31, 86, 89, 23]])
    for _ in range(4):
        reference = source(ids).logits
        actual = model(ids).logits
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        token = reference[:, -1].argmax(-1, keepdim=True)
        assert torch.equal(actual[:, -1].argmax(-1, keepdim=True), token)
        ids = torch.cat((ids, token), dim=1)


def test_live_stream_and_momentum() -> None:
    x = torch.eye(2)
    atom = constant_atom(2)
    gate = torch.tensor([[1.0, 1.0], [0.0, 0.0]])
    observed: list[Tensor] = []

    def fit(index: int, h: Tensor) -> CircuitLayer:
        observed.append(h)
        return CircuitLayer((atom,), gate)

    trace = LiveRoutedCircuitCompiler().compile(
        x, 2, dense_step=lambda i, h: (h, h), fit_layer=fit
    )
    expected = x + atom(x) * torch.sigmoid(torch.tensor(1.0))
    torch.testing.assert_close(observed[1], expected)
    assert (trace.hidden > expected).all()
    assert len(trace.routes) == 2
    bus = PersistentCircuitMomentumBus(0.5)
    torch.testing.assert_close(bus.update(x), 0.5 * x)
    torch.testing.assert_close(bus.update(2 * x), 1.25 * x)
    choices = torch.tensor([0, 1, 0, 1])
    assert mutual_information(choices, choices) == pytest.approx(0.69314718)
    assert mutual_information(choices, torch.tensor([0, 0, 1, 1])) == pytest.approx(0.0)
    assert switch_churn(choices.reshape(2, 2)) == 1.0


def test_matched_depth_and_impossible_anchors() -> None:
    load = torch.arange(6)
    leverage = torch.tensor([1, 1, 1, 4, 1, 1])
    allocator = SuperpositionMoEDepthAllocator(2)
    assert allocator.select(load, leverage).sparse_layers == (3, 5)
    assert allocator.select(
        load, leverage, mode="inverse_lowest_load"
    ).sparse_layers == (0, 1)
    assert allocator.select(load, leverage, mode="uniform").sparse_layers == (1, 4)
    plan = allocator.select(load, leverage, mode="random_mask", seed=41)
    assert plan == allocator.select(load, leverage, mode="random_mask", seed=41)
    assert len(plan.sparse_layers) == 2 and sorted(
        plan.sparse_layers + plan.mlp_only_layers
    ) == list(range(6))
    with pytest.raises(ValueError):
        NullSinkDynamicKCalibrator(2).fit(torch.eye(2), torch.zeros(2, 2))


@pytest.mark.parametrize("scale", [0.125, 1.0])
def test_sink_distinguishes_overlapping_post_norm_panels(scale: float) -> None:
    rng = torch.Generator().manual_seed(17)
    direction = torch.ones(64)
    direction[::2] = -1

    def panel(sign: int) -> Tensor:
        raw = 3 + sign * 0.15 * direction + torch.randn(256, 64, generator=rng)
        return raw / raw.square().mean(1, keepdim=True).sqrt()

    boilerplate, specialist = panel(1), panel(-1)
    real = torch.randn(64, 64, generator=rng) * scale
    gate = NullSinkDynamicKCalibrator(4).fit(real, boilerplate, specialist)
    assert torch.equal(gate[:64], real)
    skip = (boilerplate @ gate.T).softmax(-1).topk(4).indices >= 64
    capture = (specialist @ gate.T).softmax(-1).topk(4).indices >= 64
    assert skip.all(1).float().mean() >= 0.65
    assert capture.any(1).float().mean() <= 0.25
    with pytest.raises(ValueError):
        NullSinkDynamicKCalibrator(4, min_boilerplate_skip_rate=1.0).fit(
            real, boilerplate, specialist
        )
    with pytest.raises(ValueError):
        NullSinkDynamicKCalibrator(4).fit(real, specialist, specialist)


@pytest.mark.parametrize(("count", "k"), [(64, 4), (256, 8)])
@pytest.mark.parametrize("zero", [False, True])
@torch.no_grad()
def test_native_routed_fit(tmp_path: Path, count: int, k: int, zero: bool) -> None:
    transformers = pytest.importorskip("transformers", minversion="4.57.6")
    rng = torch.Generator().manual_seed(45)
    width = 32
    cfg = transformers.Qwen2Config(
        vocab_size=43,
        hidden_size=width,
        intermediate_size=11008,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        source = transformers.Qwen2ForCausalLM(cfg).float().eval()
    trunk = source.model.layers[0].mlp
    x = torch.randn(48, width, generator=rng)
    x = x / x.square().mean(1, keepdim=True).sqrt()
    labels = torch.arange(len(x)) % 4
    if count == 64:
        centroids = torch.cat((x[:4], torch.randn(count - 4, width, generator=rng)))
        x = centroids[labels] + 0.12 * x
        gate = CosinePromptGate.fit(centroids, torch.arange(count), k_max=k).weight
    else:
        scores = torch.eye(count)[labels]
        gate = RidgeMixtureTargetRouter.fit(x, scores, k_max=k).weight
    gate = torch.cat((gate, gate.new_zeros(k, width)))
    donor = SwiGLU(
        trunk.gate_proj.weight,
        trunk.up_proj.weight,
        torch.randn(width, 11008, generator=rng) / 100,
    )
    target = donor(x)
    blocks = tuple(
        SwiGLU(
            donor.gate[i : i + 128], donor.up[i : i + 128], donor.down[:, i : i + 128]
        )
        for i in range(0, 11008, 128)
    )
    atoms = tuple(blocks[i % len(blocks)] for i in range(count))
    layer = CircuitLayer(atoms, gate)
    assert target.norm() > 0
    y = torch.zeros_like(target) if zero else target
    saved: dict[int, CircuitLayer] = {}
    trace = LiveRoutedCircuitCompiler().compile(
        x,
        1,
        dense_step=lambda i, h: (trunk(h), h),
        fit_layer=lambda i, h: layer,
        target_delta=lambda i, h: y,
        save_layer=saved.__setitem__,
    )
    export_qwen2_moe_circuit_checkpoint(source, saved, tmp_path)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        tmp_path, trust_remote_code=False
    ).eval()
    sparse = model.model.layers[0].mlp
    assert type(sparse).__name__ == "Qwen2MoeSparseMoeBlock"
    assert model.config.norm_topk_prob is False
    assert model.config.num_experts == count + k
    output = sparse(x[None])
    actual = (output[0] if isinstance(output, tuple) else output)[0]
    torch.testing.assert_close(actual, trace.hidden, atol=1e-6, rtol=1e-5)
    if not zero:
        unused = next(i for i in range(count) if not (trace.routes[0] == i).any())
        assert torch.equal(saved[0].atoms[unused].down, atoms[unused].down)
        error = (actual - trunk(x) - y).norm() / y.norm()
        assert error < 0.20
    else:
        assert torch.equal(actual, trunk(x))
        assert all(not atom.down.count_nonzero() for atom in saved[0].atoms)


def test_routed_readouts_match_joint_primal_ridge() -> None:
    rng = torch.Generator().manual_seed(13)
    x = torch.randn(18, 3, dtype=torch.double, generator=rng)
    target = torch.randn(x.shape, dtype=x.dtype, generator=rng)
    atoms = tuple(
        SwiGLU(
            torch.randn(2, 3, dtype=x.dtype, generator=rng),
            torch.randn(2, 3, dtype=x.dtype, generator=rng),
            torch.randn(3, 2, dtype=x.dtype, generator=rng),
        )
        for _ in range(3)
    )
    gate = torch.randn(5, 3, dtype=x.dtype, generator=rng)
    saved: dict[int, CircuitLayer] = {}
    compiler = LiveRoutedCircuitCompiler(ridge=0.01)
    trace = compiler.compile(
        x,
        1,
        dense_step=lambda i, h: (torch.zeros_like(h), h),
        fit_layer=lambda i, h: CircuitLayer(atoms, gate),
        target_delta=lambda i, h: target,
        save_layer=saved.__setitem__,
    )
    p, ids = (x @ gate.T).float().softmax(-1).topk(2)
    weights = torch.zeros(len(x), len(gate)).scatter(1, ids, p)
    design = torch.cat(
        [a.features(x) * weights[:, i : i + 1] for i, a in enumerate(atoms)], dim=1
    )
    prior = torch.cat([a.down for a in atoms], dim=1).T
    gram = design.T @ design
    gram.diagonal().add_(compiler.ridge * design.square().sum() / len(x))
    expected = prior + torch.linalg.solve(gram, design.T @ (target - design @ prior))
    actual = torch.cat([a.down for a in saved[0].atoms], dim=1).T
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(trace.hidden, design @ expected)


def test_circuit_config_holds_depth_fixed_and_varies_memory() -> None:
    path = Path(__file__).parents[1] / "configs/circuit_of_experts.json"
    config = json.loads(path.read_text())
    allocator = SuperpositionMoEDepthAllocator(config["sparse_count"])
    load = torch.arange(1, 7, dtype=torch.float)
    plans = {
        mode: allocator.select(
            load, torch.ones_like(load), mode=mode, seed=config["seed"]
        )
        for mode in config["ablate_placement"]
    }
    assert plans["highest_load"].sparse_layers == (4, 5)
    assert plans["inverse_lowest_load"].sparse_layers == (0, 1)
    assert plans["uniform"].sparse_layers == (1, 4)
    assert len(plans["random_mask"].mlp_only_layers) == 4
    for plan in plans.values():
        assert sorted(plan.sparse_layers + plan.mlp_only_layers) == list(range(6))
    logits = torch.tensor([[1.0, 0.0]])
    responses = []
    for gamma in config["ablate_gamma"]:
        bus = PersistentCircuitMomentumBus(gamma)
        bus.update(logits)
        responses.append(bus.update(1 - logits).tolist()[0])
    assert responses == [[0.0, 1.0], [0.25, 0.5]]
