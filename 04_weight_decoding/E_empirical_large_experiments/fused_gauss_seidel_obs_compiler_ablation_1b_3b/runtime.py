from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PACKAGE = "04_weight_decoding/weight-decoding"
CONFIG = ROOT / PACKAGE / "configs/fused_gauss_seidel_obs_compiler.json"
STATE = Path("/vol/refinement_state") / HERE.name
KEY = HERE.name + ":stage2"
Record = dict[str, Any]


def read(p: Path) -> Record:
    value: Record = json.loads(p.read_text())
    return value


def digest(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def canonical(data: object) -> str:
    return (
        json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    )


def snapshot(name: str) -> Path:
    repo, rev = read(CONFIG)["models"][name]
    root = (
        STATE.parent / "orthogonal_1b_8b_bridge_gate/hf/hub"
        if name == "ssm"
        else Path("/vol/hf_cache/hub")
    )
    return root / ("models--" + str(repo).replace("/", "--")) / "snapshots" / str(rev)


def inventory(name: str) -> dict[str, str]:
    directory = snapshot(name)
    return {p.name: digest(p) for p in sorted(directory.iterdir()) if p.is_file()}


def load(name: str) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    source = snapshot(name)
    local = Path("/tmp") / source.name
    if not local.exists():
        shutil.copytree(source, local)
    kwargs = {"local_files_only": True, "trust_remote_code": False}
    tok = AutoTokenizer.from_pretrained(str(local), **kwargs)
    tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        str(local), dtype=torch.bfloat16, **kwargs
    ).eval()
    return model, tok


def digits(tok: Any) -> list[int]:
    values = [tok.encode(str(i), add_special_tokens=False) for i in range(10)]
    if any(len(row) != 1 for row in values):
        raise ValueError("Ambiguous digit tokenization")
    return [int(row[0]) for row in values]
