"""Mounted runtime checks shared by CPU and scoring inputs."""

from __future__ import annotations

import os
import sys
from importlib import import_module
from importlib.metadata import version
from pathlib import Path

import modal

from analysis_plan import ARMS, Record
from score_frozen import BINDING, DEST, KEY, LOCK, RESULTS, check, identity, verify
from storage import (
    HERE,
    PACKAGES,
    PINS,
    ROOT,
    canonical,
    digest,
    inventory,
    packages,
    snapshot,
    tokenizer,
)


def live() -> dict[str, str]:
    record = {
        "task": os.environ.get("MODAL_TASK_ID", ""),
        "input": modal.current_input_id() or "",
        "call": modal.current_function_call_id() or "",
    }
    identity(record)
    return record


def claims() -> modal.Dict:
    return modal.Dict.from_name(
        "muat-refinement-unseal-claims", create_if_missing=False
    )


def sealed() -> dict[str, int]:
    state = {
        "claims": int(claims().contains(KEY)),
        "locks": int(LOCK.exists()),
        "heldout_outputs": sum(
            len(list(folder.glob("heldout_*"))) for folder in (DEST, RESULTS)
        ),
    }
    check(not any(state.values()), "Existing reservation or output")
    return state


def owns(record: Record) -> bool:
    return (
        all(record[k] == v for k, v in live().items())
        and LOCK.read_text() == canonical(record)
        and claims().get(KEY) == record
    )


def mounted(expected: str) -> Record:
    import json

    import torch
    from transformers import AutoConfig

    from cloud import REMOTE

    check(HERE == REMOTE and digest(BINDING) == expected, "Wrong mount or review")
    check(
        sys.version_info[:2] == (3, 11)
        and modal.__version__ == "1.7.0"
        and version("transformers") == "4.57.3"
        and os.environ["HF_HUB_OFFLINE"] == "1",
        "Runtime",
    )
    manifest = verify()
    check(packages() == manifest["packages"], "Package drift")
    for name, sub in PACKAGES.items():
        path = import_module(name).__file__
        check(
            bool(path)
            and Path(str(path)).is_relative_to(Path("/study") / sub / "src" / name),
            "Wrong package import",
        )
    for module in ("experiment", "panel", "adapt", "measure"):
        import_module(module)
    check(inventory() == manifest["volume"], "Checkpoint or cache changed")
    configs = {}
    for repo, revision in PINS.items():
        local = snapshot(repo)
        cfg = AutoConfig.from_pretrained(
            str(local), local_files_only=True, trust_remote_code=False
        )
        tok = tokenizer(repo)
        index = local / "model.safetensors.index.json"
        weights = (
            set(json.loads(index.read_text())["weight_map"].values())
            if index.exists()
            else {"model.safetensors"}
        )
        check(
            local.name == revision
            and len(revision) == 40
            and tok.name_or_path == repo
            and bool(tok.encode(" 123 units."))
            and bool(weights)
            and all((local / w).is_file() for w in weights),
            "Offline snapshot",
        )
        configs[repo] = {
            "layers": cfg.num_hidden_layers,
            "tokenizer": type(tok).__name__,
            "logical_name": tok.name_or_path,
            "shards": len(weights),
        }
    training = json.loads((RESULTS / "training.json").read_bytes())
    bank = torch.load(ROOT / "fits/consensus.pt", map_location="cpu", weights_only=True)
    check(bank.shape == (2, 192, 4) and bool(torch.isfinite(bank).all()), "Target bank")
    for arm in ARMS[1:]:
        rows = torch.load(
            ROOT / "fits" / f"{arm}.pt", map_location="cpu", weights_only=True
        )
        check(
            len(rows) == 24
            and all(
                r["replace"].shape == (3, 256, 2048)
                and r["append"].shape[::2] == (3, 2048)
                and r["replace"].dtype == r["append"].dtype == torch.bfloat16
                for r in rows
            ),
            "Tensor layout",
        )
        check(
            [r["append"].size(1) for r in rows] == training["ledger"][arm]["widths"]
            and all(
                r["index"].unique().numel() == 256
                and r["index"].shape == (256,)
                and bool(torch.isfinite(r["append"]).all())
                and bool(torch.isfinite(r["replace"]).all())
                for r in rows
            ),
            "Allocation",
        )
        check(
            sum(r["append"].nbytes for r in rows)
            == (0 if arm in ARMS[1:3] else 18874368),
            "Width",
        )
    return {
        "packages": sorted(PACKAGES),
        "snapshots": configs,
        "fitted": len(ARMS) - 1,
        "hashed_files": len(manifest["volume"]),
        "modal": modal.__version__,
        "live": live(),
    }
