"""Bind all development inputs, predictions, factors and analysis code."""

from __future__ import annotations

import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from typing import Any

from safetensors.torch import load_file

from benchmark import anchors, commitment, development
from develop import ACTIVE, RANDOM, RESULTS, SINGLE, dump
from runtime import CLAIM, HERE, MODELS, STATE, digest, reserve, torch
from score_frozen import BINDING, MANIFEST, SCORER, STAGE, verify
from solve import mine


def sums(path: Path, files: list[Path]) -> None:
    path.write_text(
        "".join(f"{digest(f)}  {f.relative_to(path.parent)}\n" for f in sorted(files))
    )


def check_schedule(rows: list[dict[str, Any]], key: str) -> None:
    native = json.loads((RESULTS / f"validation_native_{key}.json").read_text())
    if len(rows) != 15 or len(native) != 15 or set(native) != {r["file"] for r in rows}:
        raise ValueError("Incomplete validation or native checks")
    for row in rows:
        audit = native[row["file"]]
        if (
            audit["digit_disagreements"]
            or not 0 < audit["native_anchor_ratio"] <= 1.01
            or abs(audit["native_anchor_ratio"] - row["anchor_ratio"]) > 0.0001
        ):
            raise ValueError("Native validation mismatch")
        if not 0 < row["anchor_ratio"] <= 1.01 or row["student"] != key:
            raise ValueError("Invalid student or anchor gate")
    arms = {
        r["arm"]: r
        for r in rows
        if r["target"] == ("coder" if key == "mamba" else "large")
    }

    def ids(name: str, rank: int) -> torch.Tensor:
        row = arms[name]
        edit = load_file(STATE / row["file"])
        b = edit["branches"]
        if not (
            row["probes"] == len(b) == len(set(b.tolist())) == rank * 1024
            and row["rank_per_matrix"]
            == edit["left"].size(1)
            == edit["read"].size(1)
            == rank
            and int(b.min()) >= 0
            and int(b.max()) < 4096
        ):
            raise ValueError("Branch or rank budget mismatch")
        return b

    for method in (RANDOM, ACTIVE):
        prev = ids("compile", 1)
        for gen in range(1, 4):
            current = ids(method + str(gen), gen)
            if not torch.equal(prev, current[: len(prev)]):
                raise ValueError("Probe prefix mismatch")
            prev = current
    data = load_file(STATE / f"{key}.safetensors")
    teacher = "coder" if key == "mamba" else "large"
    target = load_file(STATE / f"{teacher}.safetensors")["logits"]
    order = torch.randperm(4096, generator=torch.Generator().manual_seed(821))
    if not torch.equal(ids(RANDOM + "3", 3), order[:3072]):
        raise ValueError("Random schedule mismatch")
    for gen in (1, 2):
        previous = ids(ACTIVE + str(gen), gen)
        remaining = order[~torch.isin(order, previous)]
        edit = load_file(STATE / arms[ACTIVE + str(gen)]["file"])
        next_batch = mine(data, edit, target, remaining)
        if not torch.equal(ids(ACTIVE + str(gen + 1), gen + 1)[-1024:], next_batch):
            raise ValueError("Active schedule did not use the current student")
    if not torch.equal(ids(SINGLE, 3), ids(RANDOM + "3", 3)):
        raise ValueError("Matched budget control differs")


def freeze() -> None:
    if CLAIM.exists() or (STATE / "stage2").exists():
        raise RuntimeError("Development closed")
    reserve()
    sources = [
        *HERE.glob("*.py"),
        *RESULTS.glob("validation*.json"),
        HERE / "README.md",
    ]
    local = [STATE / "lexicon.json", *(STATE / f"{k}.safetensors" for k in MODELS)]
    words = json.loads(local[0].read_text())
    if len(words) != 4096 or len(set(words)) != 4096:
        raise ValueError("Invalid shared lexicon")
    expected_rows = 64 * 2 + 128 * 64 + 192 * 2
    from safetensors import safe_open

    counts = {}
    for name in MODELS:
        with safe_open(STATE / f"{name}.safetensors", framework="pt") as f:
            total, width = f.get_slice("logits").get_shape()
            if width != 4096 or total <= expected_rows:
                raise ValueError("Invalid emission dimensions")
            if (
                name in ("mamba", "smol")
                and len(f.get_tensor("labels")) != total - expected_rows
            ):
                raise ValueError(
                    "Unexpected rows beyond development and anchor observations"
                )
            counts[name] = {
                "development_positions": expected_rows,
                "anchor_transitions": total - expected_rows,
            }
    for key in ("mamba", "smol"):
        rows = json.loads((RESULTS / f"validation_{key}.json").read_text())
        check_schedule(rows, key)
        local.extend(STATE / r["file"] for r in rows)
    manifest = {
        "phase": "development",
        "observations": counts,
        "heldout_rendered": 0,
        "split": commitment(),
        "sizes": {
            "screen": 64,
            "probe": 128,
            "val": 192,
            "heldout": 256,
            "anchors": 64,
        },
        "development_inputs": hashlib.sha256(
            json.dumps([development(), anchors()]).encode()
        ).hexdigest(),
        "models": MODELS,
        "device": "mps:0",
        "threads": torch.get_num_threads(),
        "versions": {
            k: version(k)
            for k in (
                "torch",
                "transformers",
                "behavioral-algebra",
                "weight-decoding",
                "safetensors",
                "huggingface-hub",
            )
        },
        "sources": {str(f.relative_to(HERE)): digest(f) for f in sources},
        "local": {f.name: digest(f) for f in local},
        "primary": {
            "A": "Mamba coder compile accuracy minus original",
            "B": "Mamba coder single solve forward KL minus active generation 3 forward KL",
            "alpha": 0.0125,
            "bootstrap": 10000,
            "seed": 81731,
            "anchor_cap": 1.01,
        },
    }
    dump(MANIFEST, manifest)
    dump(
        BINDING,
        {"manifest": digest(MANIFEST), "scorer": digest(SCORER), "claim": str(CLAIM)},
    )
    sums(
        STAGE / "SHA256SUMS_STAGE2", [*STAGE.glob("*.py"), STAGE / "README.md", BINDING]
    )
    sums(HERE / "SHA256SUMS", [*sources, MANIFEST, STAGE / "SHA256SUMS_STAGE2"])
    verify()


if __name__ == "__main__":
    freeze()
