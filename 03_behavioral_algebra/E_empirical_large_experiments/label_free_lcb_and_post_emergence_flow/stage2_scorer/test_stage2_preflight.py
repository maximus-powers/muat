"""Synthetic only. Exercise the exact persistence and resampling paths."""

import json
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file

from panel import Item, Query
from stage2_scorer.evaluate_heldout import bootstrap, components, persist


def test_roundtrip(tmp_path: Path) -> None:
    torch.set_num_threads(2)
    gen = torch.Generator().manual_seed(18)
    obs, forecast, base, temp = (
        torch.randn((4, 250, 4), generator=gen, dtype=torch.float64)
        .softmax(-1)
        .unbind()
    )
    y = torch.arange(250) % 4
    items = [
        Item(str(i), i // 50, Query("synthetic", ("a", "b", "c", "d")), i % 4)
        for i in range(250)
    ]
    rows = {
        "observed_7b": obs,
        "forecast_7b": forecast,
        "post_emergence_damped_flow_7b": forecast,
        "unchanged_3b": base,
        "temperature_scaled_3b": temp,
        "label_free_lcb_super_target": obs.clone(),
        "best_single_specialist": base.clone(),
    }
    path = tmp_path / "synthetic.safetensors"
    saved = persist(path, rows, items, "synthetic")
    loaded = load_file(path)
    with safe_open(str(path), framework="pt") as file:
        metadata = file.metadata()
        assert metadata and len(json.loads(metadata["ids"])) == 250
        assert json.loads(metadata["report"]) == saved
    assert torch.equal(loaded["observed_7b"], obs)
    assert torch.equal(loaded["forecast_7b"], forecast)
    assert not torch.equal(obs, forecast)
    assert bootstrap(loaded) == saved["contrasts"]

    def distance(q: torch.Tensor) -> float:
        return float((obs * (obs / q).log()).sum(1).mean())

    assert saved["contrasts"]["B"]["effect"] == pytest.approx(
        min(distance(base), distance(temp)) - distance(forecast)
    )
    delta = ((obs.argmax(1) == y).double() - (base.argmax(1) == y).double()).mean()
    assert saved["contrasts"]["A"]["effect"] == pytest.approx(float(delta))
    with pytest.raises(ValueError):
        components(rows | {"observed_7b": forecast}, y)
    with pytest.raises(KeyError):
        components({k: v for k, v in rows.items() if k != "observed_7b"}, y)
    with pytest.raises(ValueError):
        components(rows, y[:-1])
