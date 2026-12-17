"""Export two same-architecture donors and upstream merge controls."""

from dataclasses import asdict
from pathlib import Path
from typing import Any

from safetensors.torch import load_model
from weight_decoding.realistic_harness_contract import mergekit_yaml


def build(
    model: Any, tk: Any, source: Path, dest: Path, fit: list[Any]
) -> dict[str, Any]:
    donors = []
    for name in ("python", "fraction"):
        load_model(
            model, str(source / f"{name}-101-specialist.safetensors"), strict=True
        )
        path = dest / name
        model.save_pretrained(path, safe_serialization=True)
        tk.save_pretrained(path)
        donors.append(path)
    receipts = {}
    for name in ("linear", "slerp"):
        plan = mergekit_yaml(
            name,
            donors,
            base_model=None,
            config=dest / f"{name}.yaml",
            output=dest / name,
        )
        receipts[name] = asdict(plan.run(dest / f"{name}.log"))
        tk.save_pretrained(dest / name)
    return receipts
