"""The admission gate may reject corruption, never poor general performance."""

import itertools
import json
from typing import Any

import pytest
import torch
from behavioral_algebra.wild_hub_ingestor import (
    BenchmarkContaminationQuarantine,
    CachedBaseLoRAHotSwapper,
    WildHubStreamingIngestor,
    layout,
    micro_gate,
    scan,
    url,
)
from torch import nn


def test_same_layout_different_payload() -> None:
    raw = b'{"x":{"shape":[2],"dtype":"F16","data_offsets":[0,4]}}'
    digest = layout(raw, 4)
    with pytest.raises(ValueError):
        layout(raw, 5)
    with pytest.raises(ValueError):
        layout(raw.replace(b"[0,4]", b"[1,5]"), 5)
    with pytest.raises(ValueError):
        layout(b'{"x":0,"x":1}', 4)
    rows = [
        {
            "stratum": "causal",
            "repo": str(i),
            "stage": 1,
            "layout": digest,
            "sha256": s * 64,
            "status": "eligible",
        }
        for i, s in enumerate("aba")
    ]
    assert [r["status"] for r in WildHubStreamingIngestor.deduplicate(rows)] == [
        "eligible",
        "eligible",
        "mirror",
    ]


def test_small_header_stops_before_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = b'{"x":{"shape":[2],"dtype":"F16","data_offsets":[0,4]}}'

    def fake(
        row: dict[str, Any], file: str, start: int, end: int, **kwargs: Any
    ) -> tuple[bytes, int, str]:
        if file == "config.json":
            return (
                json.dumps(
                    {"model_type": "llama", "architectures": ["LlamaForCausalLM"]}
                ).encode(),
                120,
                "",
            )
        assert (start, end) in [(0, 7), (8, len(raw) + 7)]
        return (
            (len(raw).to_bytes(8, "little") + raw)[start : end + 1],
            len(raw) + 12,
            "f" * 64,
        )

    monkeypatch.setattr("behavioral_algebra.wild_hub_ingestor.fetch", fake)
    assert (
        scan({"file": "model.safetensors", "tokenizer": True})["status"] == "eligible"
    )
    with pytest.raises(ValueError):
        url({"repo": "org/model", "revision": "main"}, "model.safetensors")


def test_specialist_and_broken() -> None:
    scores = torch.zeros(16, 4)
    scores[:, 0] = 2.0
    assert micro_gate(scores) == "pass"
    assert micro_gate(scores.clone()) == "pass"
    assert micro_gate(scores * 100) == "collapsed"
    for invalid in (float("nan"), float("inf"), -float("inf")):
        scores[0, 1] = invalid
        assert micro_gate(scores) == "nonfinite"


def test_swap_no_base_mutation() -> None:
    model = nn.Sequential(nn.Linear(3, 2, bias=False))
    x = torch.tensor([[1.0, 2.0, 3.0]])
    original = model(x)
    swapper = CachedBaseLoRAHotSwapper(model)
    a = torch.ones(1, 3)
    b = torch.ones(2, 1)
    state = {
        "base_model.model.0.lora_A.weight": a,
        "base_model.model.0.lora_B.weight": b,
    }
    for scale in (1.0, 2.0, 0.0):
        swapper.swap(state, scale, 1)
        torch.testing.assert_close(model(x), original + scale * x @ (b @ a).T)
    with pytest.raises(ValueError):
        swapper.swap(state, 1.0, 2)
    torch.testing.assert_close(model(x), original)


def test_permutations_ties_and_residual_cutoff() -> None:
    items = tuple("abcde")
    logp = {x: -10.0 for x in itertools.permutations(items)}
    screen = BenchmarkContaminationQuarantine()
    evidence = screen.evidence(items, logp, [-3.0], [-3.0])
    assert evidence["p_value"] == 1
    assert not screen.decide(evidence, 3.0, 0.0, 1.0).quarantined
    assert screen.decide(evidence, 3.001, 0.0, 1.0).residual_flag
    logp[items] = -1.0
    exposed = screen.evidence(items, logp, [-0.1], [-4.0])
    assert exposed["p_value"] == 1 / 120
    decision = screen.decide(exposed, 0.0, 0.0, 1.0)
    assert decision.order_flag and decision.canary_flag


def test_reject_packed_checkpoints() -> None:
    raw = b'{"x.qweight":{"shape":[1],"dtype":"I32","data_offsets":[0,4]}}'
    with pytest.raises(ValueError, match="packed_weights"):
        layout(raw, 4)
