"""Deterministic 200-checkpoint fixture with the real noncontiguous split."""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from archives import identity
from protocol import CAP, HERE, Study, digest, first_freeze, guard, sha


def rewrite(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, sort_keys=True))


def schema() -> dict:
    result = {"observation": ((96, 3), np.float32), "target": ((32, 3), np.float32)}
    for pool in ("last", "mean"):
        result[pool + "_gram"] = ((4, 64, 64), np.float32)
        result[pool + "_rank"] = ((4,), np.float32)
        result[pool + "_drift"] = ((3, 64), np.float32)
        result[pool + "_drift_valid"] = ((3,), np.bool_)
    for name in ("greedy", "replay", "fixed"):
        result[name] = ((32, 16, 3), np.float32)
        result[name + "_ids"] = ((32, 16), np.int32)
    return result


def fixture_rows(first: dict) -> tuple[dict, dict]:
    full = first["cohorts"]["full"]
    dev = full["allowed_indices"]
    held = sorted(set(range(224)) - set(dev))[:37]
    orders = {
        key: c["allowed_indices"] + held[: 37 if key == "full" else 20]
        for key, c in first["cohorts"].items()
    }
    ranks = [i for cell in full["strata"] for i in cell]
    rows = {}
    for i in dev + held:
        if i in dev:
            parent = i if i in ranks else 1
            size = ranks.index(parent)
            family = first["protocol"]["development"][size % 12]
        else:
            size = held.index(i) % 20
            parent = held[size]
            family = first["protocol"]["lockbox"][size % 4]
        rows[i] = {
            "index": i,
            "model_type": family,
            "parent_lineage_id": str(parent),
            "parameters": 100 + size,
            "expected_bytes": 320_000_000,
            "repo_id": f"synthetic/{i}",
            "revision_sha": f"{i:040x}",
            "weights_sha256": sha(str(i).encode()),
            "entry_sha256": f"{i:064x}",
        }
    return rows, orders


def extraction(data: Study, rng: np.random.Generator) -> None:
    receipts, attempts = {}, []
    for i, row in data.rows.items():
        arrays = {}
        for key, (shape, dtype) in data.schema.items():
            if key.endswith("_gram"):
                x = rng.normal(size=(4, 64, 5))
                values = x @ x.transpose(0, 2, 1)
            else:
                values = rng.random(shape)
                if key.endswith("_valid"):
                    values = values > 0.25
            arrays[key] = values.astype(dtype)
        path = data.root / f"{i:03d}.npz"
        description = identity(row, data.sources)
        np.savez(path, identity=json.dumps(description), **arrays)
        receipt = path.with_suffix(".json")
        rewrite(receipt, {"identity": description, "npz_sha256": digest(path)})
        receipts[receipt.name] = digest(receipt)
        attempts.append({"index": i, "charged_bytes": row["expected_bytes"]})
    ledger = data.root / "transfers_2b.json"
    total = sum(a["charged_bytes"] for a in attempts)
    rewrite(ledger, {"cap": CAP, "total": total, "attempts": attempts})
    rewrite(
        data.root / "complete_2b.json",
        {
            "valid": 200,
            "receipts": receipts,
            "transfer_bytes": total,
            "sources": data.sources,
            "schema_version": 1,
            "ledger_sha256": digest(ledger),
        },
    )


@contextmanager
def inputs() -> Iterator[Study]:
    guard()
    torch.set_num_threads(3)
    scratch = HERE.parents[2] / ".local_agent_state/overnight/track2b_prep"
    scratch.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=scratch) as tmp:
        rng = np.random.default_rng(6)
        rows, orders = fixture_rows(first_freeze())
        bank = {
            "items": [{"target": i % 4} for i in range(768)],
            "observation_orders": [np.arange(768).reshape(8, 96)[:, :64].ravel()],
        }
        loss = rng.random((224, 768, 4))
        data = Study(
            Path(tmp),
            Path(tmp),
            rows,
            orders,
            bank,
            lambda selected: loss[[r["index"] for r in selected]],
            {"multichannel_probes.py": sha(b"fixture")},
            schema(),
        )
        extraction(data, rng)
        yield data
