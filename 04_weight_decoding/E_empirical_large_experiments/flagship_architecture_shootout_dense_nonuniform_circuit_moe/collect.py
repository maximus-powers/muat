"""Summarize only complete per-task receipts. Keep missing results explicit."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from banks import read
from config_check import verify_config
from pairing import pair
from score_frozen import ARMS, GROUPS, canonical, require
from weights import ROOT, digest


def resources(cfg: dict[str, Any]) -> dict[str, int]:
    """Resident BF16 parameters and matrix multiply FLOPs per decode token."""
    d = cfg["hidden_size"]
    kv = (d // cfg["num_attention_heads"]) * cfg["num_key_value_heads"]
    layers, width = cfg["num_hidden_layers"], cfg["intermediate_size"]
    vocab = cfg["vocab_size"] * d
    attention = 2 * d * (d + kv)
    # The q, k and v biases, two layer norms per layer and one final norm.
    scalars = layers * (3 * d + 2 * kv) + d
    sparse = 0
    if cfg["model_type"] == "qwen2_moe":
        sparse = sum(
            (i + 1) % cfg["decoder_sparse_step"] == 0
            and i not in cfg["mlp_only_layers"]
            for i in range(layers)
        )
    trunk = layers * attention + (layers - sparse) * 3 * d * width
    active = resident = trunk + vocab
    if sparse:
        experts = cfg["num_experts"]
        router = (experts + 1) * d
        shared = cfg["shared_expert_intermediate_size"] * 3 * d
        expert = 3 * d * cfg["moe_intermediate_size"]
        resident += sparse * (router + shared + experts * expert)
        active += sparse * (router + shared + cfg["num_experts_per_tok"] * expert)
    parameters = scalars + resident + (0 if cfg["tie_word_embeddings"] else vocab)
    return {
        "parameters": parameters,
        "parameter_bytes": 2 * parameters,
        "active_flops": 2 * active,
        "sparse_layers": sparse,
    }


def load(path: Path) -> Any:
    return json.loads(path.read_bytes())


def collect(arm: str) -> dict[str, Any]:
    size = arm.split("-")[0]
    stock = ROOT / "weights" / size
    path = stock if size == arm else ROOT / "compiled" / arm
    record = ROOT / (("weights-" if arm == size else "inventory-") + arm + ".json")
    if not record.is_file():
        return {}
    verify_config(stock, path)
    files = load(record)
    for name in ("config.json", "generation_config.json"):
        require(digest(path / name) == files[name], "Configuration drift")
    config = load(path / "config.json")
    result: dict[str, Any] = {
        "checkpoint": files,
        "resources": resources(config),
        "config": config,
        "receipts": {},
        "scores": {},
    }
    for group in (
        "likelihood",
        "generate",
        "math",
        "batch",
        "livecodebench",
        "retention",
    ):
        matches = sorted((ROOT / "open" / arm / group).glob("*/receipt.json"))
        if not matches:
            continue
        (receipt,) = matches
        obj = load(receipt)
        require(obj["arm"] == arm, "Wrong arm")
        result["receipts"][group] = {
            "file": str(receipt.relative_to(ROOT)),
            "sha256": digest(receipt),
        }
        if group == "retention":
            result["retention"] = obj["retention"]
            continue
        if group in ("likelihood", "generate", "math"):
            expected = GROUPS["generation" if group == "generate" else group]
            require(
                obj["group"] == group and set(expected) == set(obj["scores"]),
                "Missing suite",
            )
            result["receipts"][group]["artifacts"] = obj["artifacts"]
            result["scores"].update(pair(receipt, obj))
            continue
        if group == "batch":
            require(
                set(obj["code"]) == {"humaneval", "mbpp", "bigcodebench"},
                "Incomplete batch",
            )
            results = obj["code"]
        else:
            require(obj["task"] == group, "Wrong code task")
            results = {group: obj}
        for key, values in results.items():
            ids = read("code_ids.json")[key]["ids"]
            require(set(ids) == set(values["scores"]), "Wrong code rows")
            result["scores"][key] = [values["scores"][i] for i in ids]
            result["receipts"][group][key] = {
                k: v for k, v in values.items() if k.endswith("sha256")
            }
    for kind in ("sweeps", "circuit"):
        data = ROOT / f"{kind}-{arm}.json"
        if data.exists():
            result[kind] = load(data)
    return result


def summary() -> None:
    for arm in ARMS:
        row = collect(arm)
        if row:
            roll = row.get("retention")
            natural = (
                (
                    str(sum(roll["eos"]))
                    + " stops, "
                    + format(math.fsum(roll["repetition"]) / 128, ".4f")
                )
                if roll
                else ""
            )
            print(
                arm,
                row["resources"]["parameters"],
                sorted(row["receipts"]),
                natural,
                "sweeps",
                row.get("sweeps", {}).get("sweeps", "-"),
            )
            (Path("results") / (arm + ".json")).write_bytes(canonical(row))
    files = {
        str(p.relative_to(ROOT)): digest(p)
        for pattern in (
            "capture-*.json",
            "edited-*.pt",
            "headroom-*.json",
            "open/references/bigcodebench/*/upstream.log",
            "open/*/bigcodebench/*/receipt.json",
            "circuit-*.json",
            "sweeps-*.json",
            "traces-*.json",
            "weights-*.json",
            "*.yaml",
            "*.log",
        )
        for p in sorted(ROOT.glob(pattern))
    }
    failures = {}
    for path in sorted((ROOT / "open").glob("*/*/*/upstream.log")):
        if (path.parent / "receipt.json").exists() or path.parts[-4] == "references":
            continue
        log = path.read_bytes()[-5000:].decode(errors="replace")
        if "padded_num_experts" in log:
            reason = "expert alignment limit"
        elif "vllm<0.10.2" in log:
            reason = "LightEval version constraint"
        elif "FileNotFoundError" in log:
            reason = "missing LiveCodeBench prompt resources"
        elif "Error:" in log:
            reason = "failed upstream invocation"
        else:
            continue
        failures[str(path.relative_to(ROOT))] = {
            "reason": reason,
            "sha256": digest(path),
        }
    Path("results/attempts.json").write_bytes(canonical(failures))
    Path("results/data_inventory.json").write_bytes(canonical(files))


if __name__ == "__main__":
    summary()
