from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = Path(
    "/vol/refinement_state/trust_region_repacking_and_superposition_net2wider_1b_3b"
)
PACKAGES = {
    "behavioral_fingerprinting": "02_behavioral_fingerprinting/behavioral-fingerprinting",
    "behavioral_algebra": "03_behavioral_algebra/behavioral-algebra",
    "weight_decoding": "04_weight_decoding/weight-decoding",
    "weight_editing": "04_weight_decoding/weight-decoding",
}
BASE = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
PINS = {
    BASE: "31b70e2e869a7173562077fd711b654946d38674",
    "Qwen/Qwen2.5-Math-7B-Instruct": "ef9926d75ab1d54532f6a30dd5e760355eb9aa4d",
    "Qwen/Qwen2.5-Coder-7B-Instruct": "c03e6d358207e414f1eca0bb1891e29f1db0e242",
}


def digest(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def canonical(data: Any) -> str:
    return (
        json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    )


def packages() -> dict[str, str]:
    out = {}
    for name, path in PACKAGES.items():
        tree = HERE.parents[2] / path / "src" / name
        files = {
            str(p.relative_to(tree)): digest(p)
            for p in tree.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts
        }
        if "__init__.py" not in files:
            raise ValueError(name)
        out[name] = hashlib.sha256(canonical(files).encode()).hexdigest()
    return out


def snapshot(repo: str) -> Path:
    return (
        ROOT
        / "hf/hub"
        / ("models--" + repo.replace("/", "--"))
        / "snapshots"
        / PINS[repo]
    )


def prepare() -> dict[str, str]:
    source = ROOT.parent / "elastic_dense_expansion_and_repacking_1b_8b"
    for repo in PINS:
        dest = snapshot(repo)
        src = source / dest.relative_to(ROOT)
        dest.mkdir(parents=True, exist_ok=True)
        for p in sorted(src.iterdir()):
            if p.suffix in {".json", ".txt", ".safetensors", ".model"}:
                target = dest / p.name
                if not target.exists():
                    print(repo, p.name, flush=True)
                    shutil.copyfile(p, target)
                if target.stat().st_size != p.stat().st_size:
                    raise ValueError(p.name)
    return inventory()


def inventory() -> dict[str, str]:
    return {
        str(p.relative_to(ROOT)): digest(p)
        for sub in ["hf", "fits"]
        for p in sorted((ROOT / sub).rglob("*"))
        if p.is_file()
    }


def tokenizer(repo: str) -> Any:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        str(snapshot(repo)), trust_remote_code=False, local_files_only=True
    )
    tok.name_or_path = repo
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def load(repo: str) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM

    tok = tokenizer(repo)
    model = (
        AutoModelForCausalLM.from_pretrained(
            str(snapshot(repo)),
            trust_remote_code=False,
            local_files_only=True,
            dtype=torch.bfloat16,
            device_map="cuda",
        )
        .eval()
        .requires_grad_(False)
    )
    model.config.use_cache = False
    return model, tok
