"""Open small-model check of the Qwen2 layer implementation against Transformers."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import torch
from measure import Battery, prefetch
from safetensors import safe_open
from stream import Shards, layer
from torch.nn import functional as F

Row = dict[str, Any]


class SingleFile(Shards):
    def __init__(self, path: Path) -> None:
        self.path = path

    def get(self, key: str) -> torch.Tensor:
        with safe_open(self.path, framework="pt", device="cpu") as reader:
            value: torch.Tensor = reader.get_tensor(key)
        return value

    def retire(self, prefix: str) -> None:
        pass


def check(row: Row) -> Row:
    if row["stage"] != 1 or row["repo"] != "Qwen/Qwen2.5-0.5B-Instruct":
        raise ValueError("open control")
    with tempfile.TemporaryDirectory() as folder:
        path = prefetch(row, Path(folder))
        model = Battery(path, 771343)
        cfg = json.loads((path / "config.json").read_bytes())
        source = SingleFile(path / row["file"])
        ids = model.ids[:32]
        expected = model.model.base_model(
            input_ids=ids, use_cache=False
        ).last_hidden_state.cpu()
        x = F.embedding(ids.cpu(), source.get("model.embed_tokens.weight"))
        for i in range(cfg["num_hidden_layers"]):
            x = layer(x, source, i, cfg)
        actual = F.rms_norm(
            x.float(),
            (x.size(-1),),
            source.get("model.norm.weight").float(),
            cfg["rms_norm_eps"],
        ).to(x.dtype)
        valid = torch.arange(ids.size(1))[None, :] < model.lengths[:32, None].cpu()
        cosine = F.cosine_similarity(
            actual[valid].float(), expected[valid].float(), dim=-1
        )
        h = actual[torch.arange(32), model.lengths[:32].cpu() - 1]
        choices = model.choices[:32].cpu()
        logits = (
            h[:, None, :].float()
            * source.get("model.embed_tokens.weight")[choices].float()
        ).sum(-1)
        reference = model.logits(0, 32).cpu()
        return {
            "repo": row["repo"],
            "revision": row["revision"],
            "layers": cfg["num_hidden_layers"],
            "mean_cosine": float(cosine.mean()),
            "min_cosine": float(cosine.min()),
            "choice_agreement": int((logits.argmax(-1) == reference.argmax(-1)).sum()),
            "probes": 32,
            "retained_blobs": 0,
        }
