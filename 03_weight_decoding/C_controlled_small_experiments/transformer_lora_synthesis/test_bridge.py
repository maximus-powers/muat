import inspect

import torch
from bridge import ARMS, BASE, MEAN, PREFIX, RAW, SHUFFLE, SVD, inference
from transformer import Pythia
from weight_decoding.lora_synthesis import AdapterBank, Synthesizer


def test_inference_has_no_heldout_adapter_or_target_input():
    assert list(inspect.signature(inference).parameters) == [
        "decoders",
        "bank",
        "observation",
        "mean_observation",
        "shifted_observation",
    ]
    torch.manual_seed(72)
    training = [{"q": (torch.randn(2, 4), torch.randn(3, 2))} for _ in range(16)]
    signals = torch.randn(16, 5)
    decoders = {a: Synthesizer(a, signals, 16, 4) for a in (RAW, SVD, PREFIX)}
    bank = AdapterBank(training, 4)
    test = torch.randn(5, requires_grad=True)
    controls = inference(decoders, bank, test, signals.mean(0), signals[2])
    assert tuple(controls) == ARMS
    assert controls[BASE] == {} and controls[PREFIX]["prefix"].shape == (4, 4)
    for arm in (SVD, RAW, MEAN, SHUFFLE):
        assert not controls[arm]["delta"]["q"].requires_grad
    duplicate = inference(decoders, bank, test, test, test)
    for arm in (MEAN, SHUFFLE):
        torch.testing.assert_close(
            duplicate[arm]["delta"]["q"], controls[SVD]["delta"]["q"]
        )


def test_hooks_are_removed_after_failure():
    from types import SimpleNamespace

    model = object.__new__(Pythia)
    qkv = torch.nn.Linear(2, 6)
    mlp = torch.nn.Linear(4, 2)
    model.block = SimpleNamespace(
        attention=SimpleNamespace(query_key_value=qkv),
        mlp=SimpleNamespace(dense_4h_to_h=mlp),
    )
    try:
        with model.applied({}):
            assert qkv._forward_hooks and mlp._forward_hooks
            raise RuntimeError("Interrupted")
    except RuntimeError:
        pass
    assert not qkv._forward_hooks and not mlp._forward_hooks


def test_frozen_bridge_groups_seeds_before_domains():
    import hashlib
    import json
    from pathlib import Path
    from statistics import mean

    import pytest

    root = Path(__file__).resolve().parent
    seal = root / "frozen_v2_manifest.json"
    plan = json.loads(seal.read_text())
    result = json.loads((root / "study_summary.json").read_text())
    assert result["seal_sha256"] == hashlib.sha256(seal.read_bytes()).hexdigest()
    assert len(plan["subjects"]) == 28
    assert len(plan["outputs"]) == 8
    assert set(plan["outputs"]) == set(result["rows"])
    assert plan["files"]["model.safetensors"] == plan["config"]["weights_sha256"]
    for arm in ARMS:
        for k in ("byte_nll", "token_accuracy"):
            scores = []
            for domain, rows in result["domains"].items():
                values = [
                    r[arm][k]
                    for name, r in result["rows"].items()
                    if name.startswith(domain + ".")
                ]
                assert len(values) == 2
                assert rows[arm][k] == pytest.approx(mean(values))
                scores.append(mean(values))
            assert len(scores) == 4 and result["methods"][arm][k] == pytest.approx(
                mean(scores)
            )
