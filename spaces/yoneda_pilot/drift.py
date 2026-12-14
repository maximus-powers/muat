"""Post-run diagnostic on recorded routed responses with a common fixed encoder."""

import json

import torch
from safetensors.torch import load_file

from fingerprints import OUT, DualChannelAnchorExtractor, encode, trunk
from stage import ROOT


@torch.no_grad()
def report():
    model = trunk()

    def code(x):
        h = DualChannelAnchorExtractor()(x, torch.arange(len(x)))
        return encode(model, h).double()

    result = {}
    for key in ["olmoe", "qwen"]:
        trace = load_file(ROOT / f"{key}-trace.safetensors")
        raw = trace["keys"]
        mix = raw.new_zeros(raw.shape[:2]).scatter_(1, trace["ids"], trace["g"])
        keys = (raw * mix[:, :, None]).flatten(1).float()
        base = trace["output"].float()
        original = code(base)
        z = load_file(OUT / f"{key}-overlay.safetensors")["projected_keys"]
        coeff = load_file(OUT / f"{key}-coefficients.safetensors")
        product = keys @ z.T
        values = {}
        for mask in range(1, 256):
            indices = [i for i in range(8) if mask & (1 << i)]
            delta = product[:, indices] @ coeff[str(mask)]
            after = code(base + delta)
            values[str(mask)] = {
                "relative_change": float(delta.norm() / base.norm()),
                "code_cosine_distance": max(
                    0.0,
                    1
                    - float(
                        torch.nn.functional.cosine_similarity(original, after, dim=0)
                    ),
                ),
            }
        result[key] = values
        print(key, values["255"])
    (OUT / "routed-drift.json").write_text(json.dumps(result))


if __name__ == "__main__":
    report()
