import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch.nn.functional import cosine_similarity

OUT = Path("/pilot/release")
if Path("../../02_behavioral_fingerprinting").exists():
    sys.path.insert(
        0,
        str(
            Path(
                "../../02_behavioral_fingerprinting/behavioral-fingerprinting/src"
            ).resolve()
        ),
    )
from behavioral_fingerprinting import DualChannelAnchorExtractor
from behavioral_fingerprinting.yoneda_encoder import YonedaEncoder


def trunk():
    net = YonedaEncoder()
    net.load_state_dict(load_file(OUT / "trunk.safetensors"))
    return net.eval()


@torch.no_grad()
def encode(net, tokens):
    ids = torch.arange(tokens.shape[0])[None, :]
    z = net(tokens.float()[None], ids)[0][0]
    assert z.shape == (128,) and torch.isfinite(z).all()
    return z


def code(hidden):
    h = hidden.detach().cpu().float()
    return encode(trunk(), DualChannelAnchorExtractor()(h, torch.arange(len(h))))


def compare(a, b):
    return float(cosine_similarity(a.flatten(), b.flatten(), dim=0))


def atlas():
    net = trunk()
    rows = []
    for p in sorted(Path("/atlas/atlas_v1/models").glob("*.json")):
        info = json.loads(p.read_text())
        z = encode(net, load_file(p.with_suffix(".safetensors"))["tokens"])
        rows.append(
            {
                "name": info["repo"] + " / " + info["quantization"],
                "family": info["family"],
                "modality": info["modality"],
                "parameters": info["param_count"],
                "architecture": "Dense",
                "code": z.tolist(),
                "revision": info["revision_sha"],
                "origin": "Atlas",
            }
        )
    assert len(rows) == 131
    (OUT / "atlas.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    atlas()
