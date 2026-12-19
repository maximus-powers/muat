from pathlib import Path
import numpy as np
import torch
from safetensors.torch import save_file
import app
from fingerprints import YonedaEncoder, encode
from replay import replay


def test_cpu_replay_matches_transformer(tmp_path: Path):
    torch.manual_seed(13)
    net = YonedaEncoder().eval()
    tokens = torch.randn(128, 64)
    path = tmp_path / "trunk.safetensors"
    save_file(net.state_dict(), path)
    np.testing.assert_allclose(
        replay(path, tokens.numpy()), encode(net, tokens).numpy(), atol=1e-5
    )


def test_screen_and_filter():
    rows = [
        {"architecture": "Sparse MoE", "parameters": 7_000_000_000, "modality": "llm"}
    ]
    assert app.subset(rows, "llm", "Sparse MoE", "4-14B") == rows
    assert app.subset(rows, "llm", "Dense", "All") == []


def test_cache_only_saves_repeated_loads():
    metrics = {
        k: {"warm128_s": 1.0, "cold_s": 2.0}
        for k in (
            "tiny",
            "text",
            "vision",
            "audio",
            "olmoe",
            "qwen",
            "base",
            "lol_379",
            "lol_400",
        )
    }
    first, second = app.estimate(10000, 0, metrics, [0.004])
    assert first[1:] == second[1:]
    first, second = app.estimate(10000, 100, metrics, [0.004])
    assert first[1] < second[1] and first[2] < second[2]
