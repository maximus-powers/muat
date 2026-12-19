import io

import numpy as np
import pytest
import torch
from PIL import Image
from safetensors.torch import load_file
from teachers import SEEN, UNSEEN, committed, conditions, decode, fit, persist, stem

from tooling.harness.local_study import MIB, atomic_json


def test_unique_seeds_and_matched_conditions():
    plan = conditions()
    assert len({stem(x) for x in plan}) == len({x["seed"] for x in plan}) == 440
    slugs = {stem(x) for x in plan}
    for graph in (*SEEN, UNSEEN):
        assert all(f"unseen00-{graph}-{s}" in slugs for s in "ab")
        assert (f"seen00-{graph}-a" in slugs) == (graph == UNSEEN)
        assert (f"train00-{graph}-b" in slugs) == (graph != UNSEEN)
        assert f"train32-{graph}-b" not in slugs


def test_area_average():
    pixels = np.zeros((32, 32, 3), np.uint8)
    pixels[::2, ::2, 0] = 255
    raw = io.BytesIO()
    Image.fromarray(pixels).save(raw, format="PNG")
    x = decode(raw.getvalue())
    assert x.shape == (3, 16, 16) and np.all(x[0] == 0.25) and np.all(x[1:] == 0)


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_synthetic_fit_and_resume(tmp_path, device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("Metal required")
    rng = torch.Generator().manual_seed(99)
    x = torch.randn(130, 3, 16, 16, generator=rng).to(device)
    y = (torch.arange(len(x)) % 10).to(device)
    for graph in (*SEEN, UNSEEN):
        data = fit(graph, 11, x, y, x[:8], epochs=2)
        assert data["probe_logp"].shape == (1, 8, 10)
        dest = tmp_path / (graph + ".safetensors")
        binding = {"seed": 11}
        sha = persist(dest, data, MIB)
        assert not committed(dest, binding)
        atomic_json(dest.with_suffix(".json"), {**binding, "checkpoint_sha256": sha})
        assert committed(dest, binding)
        assert all(torch.equal(v, load_file(dest)[k]) for k, v in data.items())
        with pytest.raises(ValueError, match="mismatch"):
            committed(dest, {"seed": 12})
