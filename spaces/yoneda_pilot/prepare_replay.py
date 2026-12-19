import json

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from fingerprints import OUT, DualChannelAnchorExtractor
from replay import replay
from stage import ROOT


def export():
    metrics = json.loads((OUT / "metrics.json").read_text())
    tokens = {}
    for key in ("tiny", "vision", "text", "audio"):
        if key not in metrics:
            continue
        h = load_file(ROOT / (key + "-responses.safetensors"))["responses"].float()
        t = DualChannelAnchorExtractor()(h, torch.arange(len(h)))
        z = replay(OUT / "trunk.safetensors", t.numpy())
        cos = z @ np.asarray(metrics[key]["code"]) / 128
        assert cos > 0.999
        print(key, cos)
        tokens[key] = t.contiguous()
    save_file(tokens, OUT / "probe-tokens.safetensors")


if __name__ == "__main__":
    export()
