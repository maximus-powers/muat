"""Resolve immutable native model revisions without loading weights."""

import json
import re
from pathlib import Path
from typing import Any

NAMES = (
    "HuggingFaceTB/SmolLM2-135M",
    "EleutherAI/pythia-160m",
    "Qwen/Qwen2.5-0.5B",
    "state-spaces/mamba-130m-hf",
    "state-spaces/mamba-370m-hf",
)
TYPES = ("llama", "gpt_neox", "qwen2", "mamba", "mamba")


def resolve() -> None:
    from huggingface_hub import HfApi, hf_hub_download

    records: dict[str, Any] = {}
    for name, kind in zip(NAMES, TYPES, strict=True):
        api = HfApi()
        sha = api.model_info(name).sha
        assert sha and re.fullmatch("[0-9a-f]{40}", sha)
        m = api.model_info(name, revision=sha)
        assert m.sha == sha and any(
            s.rfilename == "model.safetensors" for s in (m.siblings or [])
        )
        cfg = json.loads(
            Path(hf_hub_download(name, "config.json", revision=sha)).read_text()
        )
        assert cfg["model_type"] == kind
        if kind == "mamba":
            assert cfg["architectures"] == ["MambaForCausalLM"]
        records[name] = {
            "revision": sha,
            "type": kind,
            "architecture": cfg["architectures"][0],
            "license": m.card_data.license if m.card_data else None,
        }
    with Path("models.json").open("x") as f:
        print(json.dumps(records, indent=2), file=f)


if __name__ == "__main__":
    resolve()
