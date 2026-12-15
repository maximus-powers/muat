"""Opt-in serial extraction. Repeat transfer is 59.63 GiB before retries."""

from __future__ import annotations

import argparse
import fcntl
import gc
import hashlib
import io
import json
import os
import shutil
import tempfile
import urllib.parse
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO

import numpy as np
import torch
from behavioral_fingerprinting import multichannel_probes as probes
from study_data import (
    PANEL_SHA,
    SOURCE,
    STATE,
    disk_guard,
    panel,
    sha,
    verified,
)

TRANSFER_CAP = 75 * 2**30
SCHEMA_VERSION = 1
SCHEMA = {"observation": ((96, 3), np.float32), "target": ((32, 3), np.float32)}
for pool in ("last", "mean"):
    SCHEMA[pool + "_gram"] = ((4, 64, 64), np.float32)
    SCHEMA[pool + "_rank"] = ((4,), np.float32)
    SCHEMA[pool + "_drift"] = ((3, 64), np.float32)
    SCHEMA[pool + "_drift_valid"] = ((3,), np.bool_)
for mode in ("greedy", "fixed", "replay"):
    SCHEMA[mode] = ((32, 16, 3), np.float32)
    SCHEMA[mode + "_ids"] = ((32, 16), np.int32)
CAP = 600_000
MIB = 2**20


def pinned_rows() -> list[dict]:
    rows, _, _ = panel()
    manifest = verified(SOURCE / "panel.json", PANEL_SHA)
    roster = verified(STATE / "roster_prelock.json", manifest["roster_sha256"])
    accepted = []
    for row in rows:
        entry = roster["entries"][row["index"]]
        data = json.dumps(entry, sort_keys=True, separators=(",", ":")).encode()
        if (
            hashlib.sha256(data).hexdigest() != row["entry_sha256"]
            or any(
                row[key] != entry[key]
                for key in ("repo_id", "revision_sha", "expected_bytes")
            )
            or sum(item["size"] for item in entry["files"].values())
            != row["expected_bytes"]
        ):
            raise ValueError("Checkpoint identity mismatch")
        accepted.append({**row, "files": entry["files"]})
    sizes = [r["expected_bytes"] for r in accepted]
    if sum(sizes) != 64_024_546_246 or max(sizes) != 651_423_878:
        raise ValueError("Unexpected pinned transfer sizes")
    return accepted


def copy_verified(stream: BinaryIO, path: Path, item: dict) -> None:
    size = item["size"]
    digest = (
        hashlib.sha256()
        if item["sha256"]
        else hashlib.sha1(f"blob {size}\0".encode(), usedforsecurity=False)
    )
    expected = item["sha256"] or item["blob"]
    total = 0
    with path.open("xb") as out:
        try:
            while data := stream.read(MIB):
                disk_guard(size - total + MIB)
                total += len(data)
                if total > size:
                    raise ValueError("Oversize file")
                digest.update(data)
                out.write(data)
            if total != size or digest.hexdigest() != expected:
                raise ValueError("Wrong file length or digest")
        except BaseException:
            path.unlink(missing_ok=True)
            raise


def download(row: dict, folder: Path) -> None:
    repo = urllib.parse.quote(row["repo_id"], safe="/")
    base = f"https://huggingface.co/{repo}/resolve/{row['revision_sha']}/"
    for name, item in sorted(row["files"].items()):
        if Path(name).name != name or not name.endswith((".json", ".safetensors")):
            raise ValueError("Unexpected file")
        disk_guard(item["size"] + MIB)
        with urllib.request.urlopen(base + name, timeout=60) as stream:
            copy_verified(stream, folder / name, item)


def collect(row: dict, scratch: Path) -> dict:
    disk_guard(row["expected_bytes"] + 64 * MIB)
    folder = Path(tempfile.mkdtemp(dir=scratch))
    model = None
    try:
        download(row, folder)
        if tensor_digest(folder / "model.safetensors") != (
            row["weights_sha256"],
            row["parameters"],
        ):
            raise ValueError("Study B1 tensor identity mismatch")
        from transformers import AutoModelForCausalLM, AutoTokenizer

        options = {"local_files_only": True, "trust_remote_code": False, "token": False}
        tokenizer = AutoTokenizer.from_pretrained(folder, **options)
        model, info = AutoModelForCausalLM.from_pretrained(
            folder,
            **options,
            use_safetensors=True,
            weights_only=True,
            dtype=torch.float32,
            output_loading_info=True,
        )
        if (
            any(info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs"))
            or model.config.model_type != row["model_type"]
            or any(t.dtype != torch.float32 for t in model.parameters())
        ):
            raise ValueError("Incomplete native FP32 model")
        return probes.extract(model.eval().to("mps:0"), tokenizer)
    finally:
        del model
        gc.collect()
        shutil.rmtree(folder)


def store(path: Path, arrays: dict, identity: dict) -> None:
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays, identity=json.dumps(identity, sort_keys=True))
    if buf.tell() > CAP:
        raise ValueError("Archive exceeds 600 KB")
    disk_guard(CAP)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        file = Path(tmp.name)
        try:
            tmp.write(buf.getbuffer())
            tmp.flush()
            os.fsync(tmp.fileno())
            os.link(file, path)
        finally:
            file.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-and-run", action="store_true")

    args = parser.parse_args()
    torch.set_num_threads(4)
    rows = pinned_rows()
    total = sum(r["expected_bytes"] for r in rows)
    allocated = sum(
        p.lstat().st_blocks * 512 for p in STATE.parent.rglob("*") if p.exists()
    )
    print(
        f"{len(rows)} checkpoints, {total / 2**30:.2f} GiB before retries, {allocated / 2**30:.2f} GiB local state"
    )
    if not args.download_and_run:
        return
    disk_guard(max(r["expected_bytes"] for r in rows) + len(rows) * CAP + 64 * MIB)
    destination = STATE.parent / "multichannel"
    destination.mkdir(parents=True, exist_ok=True)
    with locks(destination, STATE / "mac_preflagship.lock"):
        if not torch.backends.mps.is_available():
            raise RuntimeError("Metal required")
        run(destination, rows)


@contextmanager
def locks(destination: Path, shared: Path):
    with (
        shared.open("rb") as device,
        (destination / ".extraction.lock").open("a") as local,
    ):
        for handle in (device, local):
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def tensor_digest(path: Path) -> tuple[str, int]:
    """Study B1 canonical tensor order, names, dtypes, shapes and raw bytes."""
    from safetensors import safe_open

    h = hashlib.sha256()
    count = 0
    with safe_open(path, framework="pt", device="cpu") as handle:
        for name in sorted(handle.keys()):
            t = handle.get_tensor(name)
            header = json.dumps(
                [name, str(t.dtype), list(t.shape)], separators=(",", ":")
            ).encode()
            h.update(len(header).to_bytes(8, "big"))
            h.update(header)
            h.update(memoryview(t.reshape(-1).view(torch.uint8).numpy()).cast("B"))
            count += t.numel()
    return h.hexdigest(), count


def atomic_json(path: Path, data: dict) -> None:
    disk_guard(MIB)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        name = Path(tmp.name)
        try:
            tmp.write(
                (
                    json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n"
                ).encode()
            )
            tmp.flush()
            os.fsync(tmp.fileno())
            name.replace(path)
            fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        finally:
            name.unlink(missing_ok=True)


def read_ledger(path: Path, rows: list[dict]) -> dict:
    prices = {r["index"]: r["expected_bytes"] for r in rows}
    if not path.exists():
        if any(path.parent.glob("*.npz")) or any(path.parent.glob("[0-9]*.json")):
            raise ValueError("Missing transfer ledger")
        return {"attempts": [], "total": 0, "cap": TRANSFER_CAP}
    data = json.loads(path.read_text())
    total = 0
    for charge in data["attempts"]:
        index = charge["index"]
        if index not in prices or charge["charged_bytes"] != prices[index]:
            raise ValueError("Invalid transfer ledger charge")
        total += prices[index]
    if data["cap"] != TRANSFER_CAP or total != data["total"] or total > TRANSFER_CAP:
        raise ValueError("Invalid transfer ledger total")
    return data


def attempt(destination: Path, row: dict, rows: list[dict]) -> dict:
    """Charge the full pinned size before any transfer. Failures stay charged."""
    path = destination / "transfers_2b.json"
    data = read_ledger(path, rows)
    size = row["expected_bytes"]
    disk_guard(size + 64 * MIB)
    if size <= 0 or data["total"] + size > TRANSFER_CAP:
        raise ValueError("75 GiB transfer budget exhausted")
    data["total"] += size
    data["attempts"].append({"index": row["index"], "charged_bytes": size})
    atomic_json(path, data)
    return collect(row, destination)


def sources() -> dict:
    module = Path(probes.__file__)
    result = {
        p.name: sha(p)
        for p in (
            module,
            module.with_name("open_texts.json"),
            Path(__file__),
            Path(__file__).with_name("study_data.py"),
        )
    }
    result["panel.json"] = PANEL_SHA
    result["prompt_panel_sha256"] = hashlib.sha256(
        json.dumps(
            {
                "texts": [vars(text) for text in probes.bank()],
                "replay": probes.replay_bank(),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    return result


def identity(row: dict, materials: dict) -> dict:
    result = {
        key: row[key]
        for key in (
            "index",
            "repo_id",
            "revision_sha",
            "weights_sha256",
            "entry_sha256",
        )
    }
    result.update(
        schema_version=SCHEMA_VERSION,
        sources=materials,
        device="mps:0",
        dtype="float32",
    )
    return result


def validate(arrays) -> None:
    if set(arrays) - {"identity"} != set(SCHEMA):
        raise ValueError("Wrong channel fields")
    for name, (shape, dtype) in SCHEMA.items():
        value = arrays[name]
        if value.shape != shape or value.dtype != dtype or not np.isfinite(value).all():
            raise ValueError(f"Invalid channel {name}")


def record(destination: Path, row: dict, materials: dict, arrays: dict) -> None:
    validate(arrays)
    path = destination / f"{row['index']:03d}.npz"
    expected = identity(row, materials)
    store(path, arrays, expected)
    atomic_json(
        path.with_suffix(".json"), {"identity": expected, "npz_sha256": sha(path)}
    )


def check_record(destination: Path, row: dict, materials: dict) -> str:
    path = destination / f"{row['index']:03d}.npz"
    receipt = path.with_suffix(".json")
    data = json.loads(receipt.read_text())
    expected = identity(row, materials)
    if path.stat().st_size > CAP or data != {
        "identity": expected,
        "npz_sha256": sha(path),
    }:
        raise ValueError("Receipt or response digest mismatch")
    with np.load(path, allow_pickle=False) as z:
        if json.loads(str(z["identity"])) != expected:
            raise ValueError("Embedded checkpoint identity mismatch")
        validate(z)
    return sha(receipt)


def complete(destination: Path, rows: list[dict], materials: dict) -> None:
    ledger = destination / "transfers_2b.json"
    charges = read_ledger(ledger, rows)
    charged = {entry["index"] for entry in charges["attempts"]}
    if len(rows) != 200 or len(charged) != 200 or charged != {r["index"] for r in rows}:
        raise ValueError("Expected charges for 200 accepted checkpoints")
    receipts = {
        f"{r['index']:03d}.json": check_record(destination, r, materials) for r in rows
    }
    proof = {
        "schema_version": SCHEMA_VERSION,
        "sources": materials,
        "receipts": receipts,
        "ledger_sha256": sha(ledger),
        "transfer_bytes": charges["total"],
        "valid": len(receipts),
    }
    path = destination / "complete_2b.json"
    if path.exists():
        if json.loads(path.read_text()) != proof:
            raise ValueError("Inconsistent completion record")
    else:
        atomic_json(path, proof)


def run(destination: Path, rows: list[dict]) -> None:
    materials = sources()
    if (destination / "complete_2b.json").exists():
        complete(destination, rows, materials)
        return
    ledger = read_ledger(destination / "transfers_2b.json", rows)
    charged = {a["index"] for a in ledger["attempts"]}
    pending = []
    for row in rows:
        path = destination / f"{row['index']:03d}.npz"
        if path.exists() or path.with_suffix(".json").exists():
            if row["index"] not in charged:
                raise ValueError("Uncharged response")
            check_record(destination, row, materials)
        else:
            pending.append(row)
    for row in pending:
        try:
            arrays = attempt(destination, row, rows)
            record(destination, row, materials, arrays)
            print(row["index"], check_record(destination, row, materials), flush=True)
        finally:
            torch.mps.empty_cache()
    complete(destination, rows, materials)


if __name__ == "__main__":
    main()
