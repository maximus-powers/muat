from types import SimpleNamespace

import pytest
import torch
from decoder_fit import batches, emit, tensor_hash, update, validation
from design import SEED, SEEN
from subjects import panels
from teachers import initialized
from weight_decoding.from_scratch_heads import ARMS, FromScratchDecoder


def test_prefix_sampling():
    for count in (12, 24, 48, 96, 192):
        seq = list(batches(SEED, count, 20))
        assert seq == list(batches(SEED, count, 20))
        assert all(
            g in SEEN and len(ids) == 8 and max(ids) < count // 3 for g, ids in seq
        )


@pytest.mark.parametrize("arm", ARMS)
def test_synthetic_updates_validation_and_controls(arm):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(12)
    graph = SEEN[0]
    # All tasks share identical images. Only the responses are reassigned.
    x = torch.randn(1, 256, 3, 16, 16).to(device).expand(8, -1, -1, -1, -1)
    p = torch.randn(8, 256, 10).log_softmax(-1).to(device)
    y = torch.randn(8, 64, 10).log_softmax(-1).to(device)
    weights = {
        k: t.expand(8, *t.shape[1:]).contiguous().to(device)
        for k, t in initialized(graph, torch.Generator().manual_seed(99)).items()
    }
    data = SimpleNamespace(
        probe=x,
        training={
            (graph, "b"): dict(weights, probe_logp=p),
            (graph, "a"): dict(weights, probe_logp=p),
        },
        validation={g: (p, y) for g in SEEN},
        val_images=x[:, :64],
        responses={(s, g): p for s, g in panels(True) + panels(False)},
        mean=p.mean(0, keepdim=True).expand_as(p),
    )
    model = FromScratchDecoder(arm, host=True).place(device, torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, foreach=False)
    before = tensor_hash(dict(model.named_parameters()))
    loss = update(model, data, opt, graph, list(range(8)), 1)
    assert (
        torch.isfinite(loss) and tensor_hash(dict(model.named_parameters())) != before
    )
    assert validation(model, data) >= 0
    if arm == ARMS[1]:
        regular = emit(model, data, False)
        shuffled = emit(model, data, False, "Shuffled-Probe")
        zero = emit(model, data, False, "Origin-ZeroBase")
        assert all(torch.count_nonzero(v) == 0 for v in zero.values())
        for key, w in regular.items():
            torch.testing.assert_close(
                shuffled[key], w.roll(-1, 0), atol=1e-5, rtol=1e-5
            )


def test_synthetic_cell_freezes_compact_finite_weights():
    from decoder_fit import cell_spec, train

    from tooling.harness.local_study import MIB

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(72)
    p = torch.randn(8, 256, 10).log_softmax(-1).to(device)
    data = SimpleNamespace(
        device=device,
        probe=torch.randn(1, 256, 3, 16, 16).to(device).expand(8, -1, -1, -1, -1),
        training={(g, "a"): {"probe_logp": p} for g in SEEN},
        responses={(s, g): p for s, g in panels(True)},
    )
    spec = cell_spec(
        {"capacity": 250000, "seed": SEED, "subjects": 12, "storage": "float16"}, 3e-4
    )
    spec["steps"] = 3
    model, stats = train(spec, data)
    assert stats["selected_step"] == 3 and not stats["selection"]
    assert stats["phi_sha256"] == tensor_hash(dict(model.named_parameters()))
    weights = emit(model, data, True)
    assert sum(t.numel() * t.element_size() for t in weights.values()) < 15 * MIB
    assert all(t.isfinite().all() for t in weights.values())


def test_full_memory_seal_rechecks_every_digest(tmp_path, monkeypatch):
    import decoders
    import frozen
    from design import CELLS, UNSEEN
    from frozen import EXPECTED, Frozen
    from weight_decoding.from_scratch_heads import GRAPHS, SKIP

    from tooling.harness.local_study import MIB

    params = {
        g: 650 + sum(layer.size for layer in ops) + (SKIP.size if g == UNSEEN else 0)
        for g, ops in GRAPHS.items()
    }
    total = sum(
        sum(params[g] for _, g in panels(sc)) * count * 8 * 4
        for sc, count in [(False, 17), (True, 29)]
    )
    assert total < 768 * MIB
    calls = []
    monkeypatch.setattr(frozen, "reserve", lambda n: calls.append(n))
    monkeypatch.setattr(decoders, "reserve", lambda n: calls.append(n))
    monkeypatch.setattr(decoders, "collect", lambda: None)
    monkeypatch.setattr(decoders, "emit", lambda *args: {"head": torch.ones(8, 10, 65)})
    monkeypatch.setattr(
        decoders,
        "FromScratchDecoder",
        lambda *args, **kwargs: FromScratchDecoder(ARMS[0], 250000),
    )

    def stub(spec, data):
        model = FromScratchDecoder(ARMS[0], 250000)
        return model, {
            "phi_sha256": tensor_hash(dict(model.named_parameters())),
            "validation_kl": spec["lr"],
            "selected_step": 200,
            "selection": [{"step": 200, "validation_kl": spec["lr"]}],
        }

    monkeypatch.setattr(decoders, "train", stub)
    store = Frozen(tmp_path, {})
    data = SimpleNamespace(device="cpu")
    with pytest.raises(RuntimeError):
        store.seal({}, "arm1-rate1", 0.001)
    selected, winner, lr = decoders.bakeoff(store, data)
    assert winner == "arm1-rate1" and lr == 3e-4
    cells = [
        {"capacity": c, "subjects": n, "seed": SEED + i, "storage": "float32"}
        for i, (c, n) in enumerate(CELLS)
    ]
    decoders.scaling(store, data, lr, cells)
    sha = store.seal(selected, winner, lr)
    assert set(store.verify(sha)["receipts"]) == EXPECTED and len(EXPECTED) == 46
    assert calls.count(128) == 46 and not list(tmp_path.rglob("*.safetensors"))
    assert len(list(store.folder.glob("*.json"))) == 46
    store.students["cell00"]["head"][0, 0, 0] = 0
    with pytest.raises(RuntimeError, match="Changed condition"):
        store.verify(sha)
    with pytest.raises(ValueError):
        store.put("cell00", {}, {}, {})
