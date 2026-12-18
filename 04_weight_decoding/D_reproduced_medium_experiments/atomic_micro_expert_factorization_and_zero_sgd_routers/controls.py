"""Compile the upstream full-FFN control and inventory native checkpoints."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from loader import load_tokenizer

ROOT = Path("/cache/stage1")
SUBSET = (2, 3, 4, 6)


def locate(index: int) -> Path:
    item = json.loads((ROOT / "eligibility" / f"{index}.json").read_text())
    if len(item["screen"]) != 6 or any(
        t["quarantine"] for t in item["screen"].values()
    ):
        raise ValueError("Specialist failed screening")
    return ROOT / "sources" / str(item["model"]["sha"])


def inventory(path: Path) -> dict[str, str]:
    files = {}
    for p in sorted(path.rglob("*")):
        if p.is_file() and ".cache" not in p.parts:
            with p.open("rb") as f:
                files[str(p.relative_to(path))] = hashlib.file_digest(
                    f, "sha256"
                ).hexdigest()
    return files


def verify(name: str, path: Path) -> None:
    from metadata import check

    check(path, locate(0), restore=True)
    import torch
    from transformers import AutoModelForCausalLM

    tok = load_tokenizer(path, trust_remote_code=False)
    loaded: Any = AutoModelForCausalLM.from_pretrained(
        path,
        trust_remote_code=False,
        dtype=torch.bfloat16,
        use_safetensors=True,
        output_loading_info=True,
    )
    model, details = loaded
    if any(
        details[k]
        for k in ("missing_keys", "unexpected_keys", "error_msgs", "mismatched_keys")
    ):
        raise ValueError(str(details)[:300])
    with torch.inference_mode():
        logit = model(**tok("Some stars", return_tensors="pt")).logits
        if not torch.isfinite(logit).all():
            raise ValueError("Nonfinite checkpoint")
    target = ROOT / "inventory"
    target.mkdir(exist_ok=True)
    (target / (name + ".json")).write_text(
        json.dumps(
            dict(
                files=inventory(path),
                architecture=type(model).__name__,
                probe=int(logit[0, -1].argmax()),
            )
        )
    )
    print(name, type(model).__name__, flush=True)


def merge() -> None:
    banks = json.loads((ROOT / "data/banks.json").read_text())

    def expert(index: int, pillar: int) -> dict[str, Any]:
        return dict(
            source_model=str(locate(index)),
            positive_prompts=[r["text"] for r in banks["fit"] if r["pillar"] == pillar][
                :4
            ],
        )

    config = dict(
        base_model=str(locate(0)),
        experts=[expert(i, p) for i, p in zip(SUBSET, (0, 1, 2, 3), strict=True)],
        gate_mode="hidden",
        dtype="bfloat16",
        experts_per_token=1,
        shared_experts=[expert(0, 3)],
        architecture="qwen",
    )
    file = ROOT / "merge.json"
    file.write_text(json.dumps(config))
    out = ROOT / "models/mergekit"
    out.parent.mkdir(exist_ok=True)
    subprocess.run(["mergekit-moe", str(file), str(out), "--clone-tensors"], check=True)
    load_tokenizer(locate(0), trust_remote_code=False).save_pretrained(out)
    verify("mergekit", out)


if __name__ == "__main__":
    if sys.argv[1] in ("stock", "stock_32"):
        verify(sys.argv[1], locate(0))
    else:
        merge()
