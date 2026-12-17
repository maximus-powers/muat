from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PKG = "04_weight_decoding/weight-decoding"
PACKAGES = {
    "weight_decoding": PKG,
    "weight_editing": "04_weight_decoding/weight-decoding",
    "behavioral_fingerprinting": "02_behavioral_fingerprinting/behavioral-fingerprinting",
    "behavioral_algebra": "03_behavioral_algebra/behavioral-algebra",
}
CONFIG = REPO / PKG / "configs/second_order_block_compiler_ablation.json"
CERT = CONFIG.with_name("decontamination_certificate.json")
STATE = Path("/vol/refinement_state/second_order_obs_streaming_tree_compiler")
KEY = "second_order_obs_streaming_tree_compiler:stage2_v1"
LOCK = STATE / "reservation.lock"
OUT = STATE / "heldout"
RESULTS = HERE / "results"
BIND = HERE / "stage2_scorer/scorer_binding.json"
Record = dict[str, Any]


def check(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def digest(path: Path) -> str:
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, allow_nan=False, indent=2) + "\n"


def read(path: Path) -> Record:
    data: Record = json.loads(path.read_text())
    return data


def snapshot() -> Path:
    cfg = read(CONFIG)
    return Path(
        "/vol/hf_cache/hub/models--HuggingFaceTB--SmolLM2-360M/snapshots"
    ) / str(cfg["revision"])


def inventory() -> dict[str, str]:
    return {
        str(p): digest(p)
        for folder in (snapshot(), STATE / "open")
        for p in sorted(folder.iterdir())
        if p.is_file()
    }


def load() -> tuple[Any, Any]:
    import shutil

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = read(CONFIG)
    local = snapshot()
    check(local.is_dir() and local.name == cfg["revision"], "Missing offline snapshot")
    if torch.cuda.is_available():
        cache = Path("/dev/shm") / local.name
        shutil.copytree(local, cache, dirs_exist_ok=True)
        local = cache
    tok = AutoTokenizer.from_pretrained(
        str(local), local_files_only=True, trust_remote_code=False
    )
    model = AutoModelForCausalLM.from_pretrained(
        str(local),
        local_files_only=True,
        trust_remote_code=False,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).eval()
    model.name_or_path = model.config.name_or_path = tok.name_or_path = cfg["model"]
    tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return model, tok
