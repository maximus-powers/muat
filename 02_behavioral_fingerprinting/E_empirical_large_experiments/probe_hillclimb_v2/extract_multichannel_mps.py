"""Opt-in serial recovery from the authenticated 29-charge prefix."""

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
import zipfile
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
SCHEMA_VERSION = 2
HERE = Path(__file__).resolve().parent
AMENDMENT = HERE / "amendment_wave2b_v2.json"
FIRST = "62a307f2208daa80c77170101b6650a362019f810e3df0c3399e759ae596c6ce"
REFERENCE = "1fc0639f568439e57664d4439eb12198497edede05e3b8d4281366277d01d455"
SIDECAR = "legacy_tokenizer_sidecar"
FILES = {
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.model",
    "spiece.model",
    "added_tokens.json",
}
SCHEMA = {"observation": ((96, 3), np.float32), "target": ((32, 3), np.float32)}
for pool in ("last", "mean"):
    SCHEMA[pool + "_gram"] = ((4, 64, 64), np.float32)
    SCHEMA[pool + "_rank"] = ((4,), np.float32)
    SCHEMA[pool + "_drift"] = ((3, 64), np.float32)
    SCHEMA[pool + "_drift_valid"] = ((3,), np.bool_)
for mode in ("greedy", "fixed", "replay"):
    SCHEMA[mode] = ((32, 16, 3), np.float32)
    SCHEMA[mode + "_ids"] = ((32, 16), np.int32)
SCHEMA_V1 = SCHEMA.copy()
MASKS = {
    "observation_valid": (96,),
    "target_valid": (32,),
    "relational_valid": (),
    "greedy_valid": (32,),
    "fixed_valid": (32,),
    "replay_valid": (32,),
}
SCHEMA.update({key: (shape, np.bool_) for key, shape in MASKS.items()})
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
    content = hashlib.sha256() if not item["sha256"] else None
    total = 0
    with path.open("xb") as out:
        try:
            while data := stream.read(MIB):
                disk_guard(size - total + MIB)
                total += len(data)
                if total > size:
                    raise ValueError("Oversize file")
                digest.update(data)
                if content is not None:
                    content.update(data)
                out.write(data)
            if total != size or digest.hexdigest() != expected:
                raise ValueError("Wrong file length or digest")
            if content is not None:
                out.flush()
                if sha(path) != content.hexdigest():
                    raise ValueError("Stored bytes failed SHA-256 verification")
        except BaseException:
            path.unlink(missing_ok=True)
            raise


def download(row: dict, folder: Path) -> None:
    repo = urllib.parse.quote(row["repo_id"], safe="/")
    base = f"https://huggingface.co/{repo}/resolve/{row['revision_sha']}/"
    for name, item in sorted(row["files"].items()):
        if Path(name).name != name or (
            name not in FILES
            and name not in {"model.safetensors", "generation_config.json"}
        ):
            raise ValueError("Unexpected file")
        disk_guard(item["size"] + MIB)
        with urllib.request.urlopen(base + name, timeout=60) as stream:
            copy_verified(stream, folder / name, item)


def collect(row: dict, scratch: Path) -> tuple[dict, dict]:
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
        metadata = {}
        return probes.extract(
            model.eval().to("mps:0"), tokenizer, metadata=metadata
        ), metadata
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


def current_sources() -> dict:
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


def canonical(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def amendment() -> dict:
    pins = {
        name: digest
        for digest, name in (
            line.split() for line in (HERE / "SHA256SUMS_V2").read_text().splitlines()
        )
    }
    binding = pins[str(AMENDMENT.relative_to(HERE.parents[2]))]
    spec = verified(AMENDMENT, binding)
    if (
        spec["intervals"]
        != [
            {"schema_version": 1, "start": 0, "stop": 30, "accepted": 28},
            {"schema_version": 2, "start": 30, "stop": 224, "accepted": 172},
        ]
        or spec["transfer_cap"] != TRANSFER_CAP
        or spec["retries"] != 0
        or sha(HERE / "SHA256SUMS") != REFERENCE
        or sha(HERE / "dev_2a_freeze_manifest.json") != FIRST
        or spec["dev_2a_sha256"] != FIRST
        or spec["epochs"]["2"] != current_sources()
        or spec["epochs"]["1"] != sources()
    ):
        raise ValueError("Source or freeze mismatch")
    return spec


def sources() -> dict:
    """Reconstruct the original map from the retained first checksum list."""
    path = HERE / "SHA256SUMS"
    if sha(path) != REFERENCE:
        raise ValueError("Invalid original checksum list")
    pins = {
        Path(name).name: digest
        for digest, name in (line.split() for line in path.read_text().splitlines())
    }
    return {k: pins.get(k, v) for k, v in current_sources().items()}


def version(index: int) -> int:
    return 1 if index < 30 else 2


def schema(index: int) -> dict:
    return SCHEMA_V1 if index < 30 else SCHEMA


def identity(row: dict, materials: dict) -> dict:
    keys = ("index", "repo_id", "revision_sha", "weights_sha256", "entry_sha256")
    epoch = version(row["index"])
    return {k: row[k] for k in keys} | {
        "schema_version": epoch,
        "sources": materials[str(epoch)],
        "device": "mps:0",
        "dtype": "float32",
    }


def side_files(row: dict) -> dict:
    return {k: v for k, v in row["files"].items() if k in FILES}


def charge(row: dict, side: bool = False) -> dict:
    if side:
        return {
            "kind": SIDECAR,
            "index": row["index"],
            "charged_bytes": sum(x["size"] for x in side_files(row).values()),
        }
    return {"index": row["index"], "charged_bytes": row["expected_bytes"]}


def schedule(rows: list[dict]) -> list[dict]:
    ordered = sorted(rows, key=lambda r: r["index"])
    first = [r for r in ordered if r["index"] < 30]
    rest = [r for r in ordered if r["index"] >= 30]
    if (
        len(first) != 28
        or any(not side_files(r) for r in first)
        or len(rest) != 172
        or rest[0]["index"] != 30
        or len({r["index"] for r in ordered}) != 200
    ):
        raise ValueError("Wrong recovery roster")
    return (
        [charge(r) for r in first + [rest[0]]]
        + [charge(r, True) for r in first]
        + [charge(r) for r in rest]
    )


def validate_book(data: dict, plan: list[dict], *, finished: bool = False) -> None:
    attempts = data["attempts"]
    n = len(attempts)
    if canonical(attempts) != canonical(plan[:n]) or (finished and n != len(plan)):
        raise ValueError("Invalid ordered ledger")
    total = sum(c["charged_bytes"] for c in attempts)
    if (
        data["cap"] != TRANSFER_CAP
        or total != data["total"]
        or total > TRANSFER_CAP
        or any(c["charged_bytes"] <= 0 for c in attempts)
    ):
        raise ValueError("Invalid ledger total")


def read_ledger(path: Path, rows: list[dict]) -> dict:
    if path.exists():
        data = json.loads(path.read_bytes())
    elif any(path.parent.glob("*.npz")) or any(path.parent.glob("[0-9]*.json")):
        raise ValueError("Missing transfer ledger")
    else:
        data = {"attempts": [], "total": 0, "cap": TRANSFER_CAP}
    if len(rows) == 1 and "files" not in rows[0]:
        plan = [charge(rows[0])] * len(data["attempts"])
    elif all("files" not in r for r in rows):
        plan = [charge(r) for r in sorted(rows, key=lambda r: r["index"])]
    else:
        plan = schedule(rows)
    validate_book(data, plan)
    return data


def precharge(path: Path, data: dict, entry: dict) -> None:
    size = entry["charged_bytes"]
    disk_guard(size + 64 * MIB)
    if size <= 0 or data["total"] + size > TRANSFER_CAP:
        raise ValueError("75 GiB transfer budget exhausted")
    data["total"] += size
    data["attempts"].append(entry)
    atomic_json(path, data)


def attempt(destination: Path, row: dict, rows: list[dict]) -> tuple[dict, dict]:
    path = destination / "transfers_2b.json"
    data = read_ledger(path, rows)
    if len(rows) > 1 and schedule(rows)[
        len(data["attempts"]) : len(data["attempts"]) + 1
    ] != [charge(row)]:
        raise ValueError("Unexpected model attempt")
    precharge(path, data, charge(row))
    return collect(row, destination)


def legacy(row: dict, scratch: Path) -> dict:
    """Only tokenizer assets enter scratch. Transport and integrity failures are fatal."""
    from transformers import AutoConfig, AutoTokenizer

    files = side_files(row)
    folder = Path(tempfile.mkdtemp(dir=scratch))
    try:
        download({**row, "files": files}, folder)
        hashes = {name: sha(folder / name) for name in files}
        result = {
            "index": row["index"],
            "entry_sha256": row["entry_sha256"],
            "files_sha256": hashes,
        }
        options = {"local_files_only": True, "trust_remote_code": False, "token": False}
        try:
            config = AutoConfig.from_pretrained(folder, **options)
            tokenizer = AutoTokenizer.from_pretrained(folder, **options)
            width = config.vocab_size
            if (
                type(width) is not int
                or width < 2
                or config.model_type != row["model_type"]
            ):
                raise ValueError("Unknown vocabulary or config")
            meta = probes.preflight(
                tokenizer, config, width, width, legacy=True
            ).metadata
            if meta["prefix_mode"] == "none":
                raise ValueError("Original prefix unavailable")
        except (
            ValueError,
            KeyError,
            AttributeError,
            TypeError,
            ImportError,
            OSError,
        ) as error:
            if (
                isinstance(error, OSError)
                and error.errno is not None
                and not isinstance(error, FileNotFoundError)
            ):
                raise
            meta = {
                k: np.zeros(shape, dtype=bool).tolist() for k, shape in MASKS.items()
            }
            reasons = {
                k.removesuffix("_valid"): ["legacy_unverified"] * shape[0]
                for k, shape in MASKS.items()
                if shape
            }
            return (
                result
                | meta
                | {
                    "legacy_verified": False,
                    "prefix_mode": "none",
                    "prefix_ids": [],
                    "reasons": reasons,
                }
            )
        return result | meta | {"legacy_verified": True}
    finally:
        shutil.rmtree(folder)


def validate_metadata(meta: dict, arrays=None) -> None:
    for key, shape in MASKS.items():
        value = np.asarray(meta[key])
        if (
            value.shape != shape
            or value.dtype != np.bool_
            or (arrays is not None and not np.array_equal(value, arrays[key]))
        ):
            raise ValueError("Invalid eligibility mask")
        if shape:
            codes = meta["reasons"][key.removesuffix("_valid")]
            if len(codes) != len(value) or any(
                bool(ok) != (code is None)
                for ok, code in zip(value, codes, strict=True)
            ):
                raise ValueError("Invalid eligibility reasons")
    if meta["prefix_mode"] not in {
        "none",
        "bos",
        "period",
        "space",
        "fallback_space_A",
        "fallback_A",
        "fallback_newline",
    } or bool(meta["prefix_ids"]) != (meta["prefix_mode"] != "none"):
        raise ValueError("Invalid prefix metadata")
    if meta["relational_valid"] != all(
        v for i, v in enumerate(meta["observation_valid"]) if i % 12 < 8
    ):
        raise ValueError("Invalid capture eligibility")


def validate_sidecar(meta: dict, row: dict) -> None:
    validate_metadata(meta)
    files = side_files(row)
    hashes = meta["files_sha256"]
    if (
        meta["prefix_mode"] not in {"bos", "space", "period", "none"}
        or meta["legacy_verified"] != (meta["prefix_mode"] != "none")
        or meta["index"] != row["index"]
        or meta["entry_sha256"] != row["entry_sha256"]
        or type(meta["legacy_verified"]) is not bool
        or set(hashes) != set(files)
        or any(
            len(bytes.fromhex(hashes[k])) != 32
            or v["sha256"]
            and v["sha256"] != hashes[k]
            for k, v in files.items()
        )
    ):
        raise ValueError("Invalid tokenizer sidecar")


def authenticate_prefix(root: Path, spec: dict, book: dict, indices: list[int]) -> None:
    if (
        len(book["attempts"]) == 29
        and sha(root / "transfers_2b.json")
        != spec["stop"]["transfers_2b_prefix29.json"]
    ):
        raise ValueError("Changed starting ledger")
    for ext in ("json", "npz"):
        files = {
            f"{i:03d}.{ext}": sha(root / f"{i:03d}.{ext}") for i in indices if i < 30
        }
        if len(files) != 28 or canonical(files) != spec["legacy_maps"][ext]:
            raise ValueError("Changed original pairs")
    archive = root.parent / "overnight/track2b/stop_01_archive"
    for name, expected in spec["stop"].items():
        if sha(archive / name) != expected:
            raise ValueError("Changed stop archive")
    prefix = json.loads((archive / "transfers_2b_prefix29.json").read_bytes())
    if (
        len(prefix["attempts"]) != 29
        or prefix["total"] != spec["prefix_bytes"]
        or prefix["cap"] != TRANSFER_CAP
        or book["attempts"][:29] != prefix["attempts"]
    ):
        raise ValueError("Wrong ledger prefix")


def validate(arrays, index: int) -> None:
    fields = schema(index)
    if set(arrays) - {"identity"} != set(fields):
        raise ValueError("Wrong channel fields")
    for name, (shape, dtype) in fields.items():
        value = arrays[name]
        if value.shape != shape or value.dtype != dtype or not np.isfinite(value).all():
            raise ValueError(f"Invalid channel {name}")


def epoch_maps(materials: dict) -> dict:
    if "1" in materials:
        return materials
    return {"1": materials, "2": current_sources()}


def record(
    destination: Path,
    row: dict,
    materials: dict,
    arrays: dict,
    metadata: dict | None = None,
) -> None:
    index = row["index"]
    path = destination / f"{index:03d}.npz"
    if path.with_suffix(".json").exists():
        raise FileExistsError(path)
    if index < 30 and "files" in row:
        raise ValueError("Original records are immutable")
    if index < 30:
        arrays = {k: v for k, v in arrays.items() if k not in MASKS}
    validate(arrays, index)
    expected = identity(row, epoch_maps(materials))
    receipt = {"identity": expected}
    if metadata is not None:
        validate_metadata(metadata, arrays)
        receipt["eligibility"] = metadata
    elif index >= 30 and "files" in row:
        raise ValueError("Missing preflight")
    store(path, arrays, expected)
    atomic_json(path.with_suffix(".json"), receipt | {"npz_sha256": sha(path)})


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def inspect_headers(raw: bytes, expected: dict, schema: dict) -> None:
    """Read identity and NPY headers only. Numerical rows stay sealed."""
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        names = [f"{k}.npy" for k in [*schema, "identity"]]
        require(sorted(archive.namelist()) == sorted(names), "Unexpected NPZ fields")
        identity_file = archive.getinfo("identity.npy")
        require(identity_file.file_size <= 64 * 1024, "Oversize identity")
        value = np.load(io.BytesIO(archive.read(identity_file)), allow_pickle=False)
        require(json.loads(str(value)) == expected, "Wrong embedded identity")
        for key, (shape, dtype) in schema.items():
            info = archive.getinfo(key + ".npy")
            with archive.open(info) as stream:
                require(np.lib.format.read_magic(stream) == (1, 0), "NPY version")
                dims, _, kind = np.lib.format.read_array_header_1_0(stream)
                require(
                    dims == shape
                    and kind == dtype
                    and info.file_size == stream.tell() + kind.itemsize * np.prod(dims),
                    f"Invalid header for {key}",
                )


def check_record(destination: Path, row: dict, materials: dict) -> str:
    path = destination / f"{row['index']:03d}.npz"
    receipt = path.with_suffix(".json")
    data = json.loads(receipt.read_bytes())
    expected = identity(row, epoch_maps(materials))
    if (
        path.stat().st_size > CAP
        or data["identity"] != expected
        or data["npz_sha256"] != sha(path)
    ):
        raise ValueError("Receipt or response digest mismatch")
    raw = path.read_bytes()
    inspect_headers(raw, expected, schema(row["index"]))
    if row["index"] >= 30 and "files" in row:
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            validate_metadata(data["eligibility"], z)
    return sha(receipt)


def side_path(root: Path, index: int) -> Path:
    return root / "legacy_eligibility" / f"{index:03d}.json"


def complete(destination: Path, rows: list[dict], materials: dict) -> None:
    ledger = destination / "transfers_2b.json"
    charges = read_ledger(ledger, rows)
    if len(rows) != 200:
        raise ValueError("Expected 200 checkpoints")
    extra = {}
    if "1" in materials or any("files" in row for row in rows):
        spec = amendment()
        validate_book(charges, schedule(rows), finished=True)
        require(
            canonical(charges["attempts"]) == spec["schedule_sha256"],
            "Wrong transfer plan",
        )
        authenticate_prefix(destination, spec, charges, [r["index"] for r in rows])
        if materials != spec["epochs"]:
            raise ValueError("Wrong sources")
        sides = {}
        for row in rows:
            if row["index"] < 30:
                side = side_path(destination, row["index"])
                validate_sidecar(json.loads(side.read_bytes()), row)
                sides[side.name] = sha(side)
        extra = {"legacy_eligibility": sides, "amendment_sha256": sha(AMENDMENT)}
    elif len(charges["attempts"]) != len(rows):
        raise ValueError("Incomplete ledger")
    receipts = {
        f"{r['index']:03d}.json": check_record(destination, r, materials) for r in rows
    }
    proof = dict(
        schema_version=2,
        sources=epoch_maps(materials),
        receipts=receipts,
        ledger_sha256=sha(ledger),
        transfer_bytes=charges["total"],
        valid=len(receipts),
        **extra,
    )
    path = destination / "complete_2b.json"
    if path.exists():
        if json.loads(path.read_bytes()) != proof:
            raise ValueError("Inconsistent completion record")
    else:
        atomic_json(path, proof)


def run(destination: Path, rows: list[dict]) -> None:
    spec = amendment()
    materials = spec["epochs"]
    rows = sorted(rows, key=lambda r: r["index"])
    ledger = destination / "transfers_2b.json"
    book = read_ledger(ledger, rows)
    authenticate_prefix(destination, spec, book, [r["index"] for r in rows])
    if (destination / "complete_2b.json").exists():
        complete(destination, rows, materials)
        return
    plan = schedule(rows)
    require(canonical(plan) == spec["schedule_sha256"], "Wrong transfer plan")
    done = len(book["attempts"])
    by_index = {r["index"]: r for r in rows}
    for row in rows:
        i = row["index"]
        pair = destination / f"{i:03d}.npz"
        if i < 30 or charge(row) in book["attempts"][29:]:
            check_record(destination, row, materials)
        elif pair.exists() or pair.with_suffix(".json").exists():
            raise ValueError("Uncharged response")
        if i < 30:
            side = side_path(destination, i)
            if charge(row, True) in book["attempts"]:
                validate_sidecar(json.loads(side.read_bytes()), row)
            elif side.exists():
                raise ValueError("Uncharged sidecar")
    (destination / "legacy_eligibility").mkdir(exist_ok=True)
    for entry in plan[done:]:
        row = by_index[entry["index"]]
        if entry.get("kind") == SIDECAR:
            precharge(ledger, book, entry)
            meta = legacy(row, destination)
            validate_sidecar(meta, row)
            atomic_json(side_path(destination, row["index"]), meta)
            continue
        try:
            arrays, meta = attempt(destination, row, rows)
            record(destination, row, materials, arrays, meta)
            print(row["index"], check_record(destination, row, materials), flush=True)
        finally:
            torch.mps.empty_cache()
    complete(destination, rows, materials)


if __name__ == "__main__":
    main()
