"""Synthetic mixed-epoch archives with the frozen noncontiguous split."""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from protocol import CAP, Study, digest, extractor, first_freeze, guard, sha


def rewrite(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, sort_keys=True))


def fixture_rows(first: dict) -> tuple[dict, dict]:
    full = first["cohorts"]["full"]
    dev = full["allowed_indices"]
    held = sorted(set(range(224)) - set(dev) - {2, 8})[:37]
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
            "files": {"config.json": {"size": 5, "sha256": sha(b"local")}},
        }
    return rows, orders


def metadata():
    meta = {
        k: np.ones(shape, dtype=bool).tolist() for k, shape in extractor.MASKS.items()
    }
    reasons = {
        k.removesuffix("_valid"): [None] * shape[0]
        for k, shape in extractor.MASKS.items()
        if shape
    }
    return meta | {"reasons": reasons, "prefix_mode": "bos", "prefix_ids": [1]}


def extraction(data: Study, rng: np.random.Generator) -> None:
    receipts, sides = {}, {}
    (data.root / "legacy_eligibility").mkdir()
    for i, row in data.rows.items():
        arrays = {}
        meta = metadata()
        for key, (shape, dtype) in extractor.schema(i).items():
            if key.endswith("_gram"):
                x = rng.normal(size=(4, 64, 5))
                values = x @ x.transpose(0, 2, 1)
            elif key.endswith("_valid"):
                values = np.ones(shape, dtype=bool)
            else:
                values = rng.random(shape)
            arrays[key] = values.astype(dtype)
        path = data.root / f"{i:03d}.npz"
        description = extractor.identity(row, data.sources)
        np.savez(path, identity=json.dumps(description), **arrays)
        receipt = path.with_suffix(".json")
        record = {"identity": description, "npz_sha256": digest(path)}
        if i < 30:
            side = extractor.side_path(data.root, i)
            rewrite(
                side,
                meta
                | {
                    "index": i,
                    "entry_sha256": row["entry_sha256"],
                    "legacy_verified": True,
                    "files_sha256": {"config.json": sha(b"local")},
                },
            )
            sides[side.name] = digest(side)
        else:
            record["eligibility"] = meta
        rewrite(receipt, record)
        receipts[receipt.name] = digest(receipt)
    attempts = extractor.schedule(list(data.rows.values()))

    def book(entries):
        return {
            "cap": CAP,
            "total": sum(a["charged_bytes"] for a in entries),
            "attempts": entries,
        }

    ledger = data.root / "transfers_2b.json"
    rewrite(ledger, book(attempts))
    archive = data.root.parent / "overnight/track2b/stop_01_archive"
    archive.mkdir(parents=True)
    rewrite(archive / "transfers_2b_prefix29.json", book(attempts[:29]))
    for name in ("output.log", "exit.json"):
        (archive / name).write_bytes(b"fixture")
    data.spec.update(
        stop={p.name: digest(p) for p in archive.iterdir()},
        prefix_bytes=book(attempts[:29])["total"],
        schedule_sha256=extractor.canonical(attempts),
        legacy_maps={
            ext: extractor.canonical(
                {
                    f"{i:03d}.{ext}": digest(data.root / f"{i:03d}.{ext}")
                    for i in data.rows
                    if i < 30
                }
            )
            for ext in ("json", "npz")
        },
    )
    data.amendment_sha256 = extractor.canonical(data.spec)
    rewrite(
        data.root / "complete_2b.json",
        {
            "valid": 200,
            "receipts": receipts,
            "transfer_bytes": book(attempts)["total"],
            "sources": data.sources,
            "schema_version": 2,
            "ledger_sha256": digest(ledger),
            "legacy_eligibility": sides,
            "amendment_sha256": data.amendment_sha256,
        },
    )


@contextmanager
def inputs() -> Iterator[Study]:
    guard()
    torch.set_num_threads(4)
    with TemporaryDirectory() as tmp:
        rng = np.random.default_rng(6)
        rows, orders = fixture_rows(first_freeze())
        bank = {
            "items": [{"target": i % 4} for i in range(768)],
            "observation_orders": [np.arange(768).reshape(8, 96)[:, :64].ravel()],
        }
        loss = rng.random((224, 768, 4))
        root = Path(tmp) / "multichannel"
        root.mkdir()
        data = Study(
            root,
            root,
            rows,
            orders,
            bank,
            lambda selected: loss[[r["index"] for r in selected]],
            {
                "epochs": {
                    str(i): {"multichannel_probes.py": sha(bytes(i))} for i in (1, 2)
                }
            },
            "",
        )
        extraction(data, rng)
        yield data
