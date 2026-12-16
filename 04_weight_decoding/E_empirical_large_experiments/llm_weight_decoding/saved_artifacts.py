"""Read-only artifact verification and reconstruction of the screened census."""

from __future__ import annotations

import hashlib
import itertools
import json
import re
from pathlib import Path

from .cache import digest
from .census import ANCHOR_REPO
from .splits import assign_lineage_splits

CENSUS = Path(__file__).with_name("qwen2p5_1p5b_models.json")
EXPECTED_SHAPE = (30, 192)
INPUT_HASHES = {"pool_sha256", "probe_sha256", "fit_sha256", "dictionary_sha256"}


def run_directory(volume: Path, run_id: str) -> Path:
    if (not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", run_id)
            or ".." in run_id or run_id == "."):
        raise ValueError(f"invalid run id {run_id!r}")
    runs = volume.resolve(strict=True) / "runs"
    path = runs / run_id
    if runs.is_symlink() or path.is_symlink() or path.resolve(strict=True) != path:
        raise ValueError(f"redirected run directory {path}")
    return path


def read_artifact(path: Path, artifacts: dict) -> bytes:
    """Hash the exact bytes that will be decoded, including manifest bytes."""
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing or redirected artifact {path.name}")
    data = path.read_bytes()
    if not data:
        raise ValueError(f"empty artifact {path.name}")
    artifacts[path.name] = {
        "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
    }
    return data


def dictionary_name(name: str) -> str:
    if name == "dense":
        return name
    if not re.fullmatch(r"protected_tau[0-9]+(?:\.[0-9]+)?", name):
        raise ValueError(f"unknown dictionary {name}")
    return f"protected_tau{float(name.removeprefix('protected_tau'))}"


def read_products(root: Path):
    """Verify a common identity and sizes. Pin legacy products on first read."""
    artifacts, pins, products, manifests = {}, {}, {}, {}
    identity = None
    stems = {"behavioral_coords"}
    stems.update(p.stem for p in root.glob("gram_bank_*.pt"))
    stems.update(p.name.removesuffix(".manifest.json")
                 for p in root.glob("gram_bank_*.manifest.json"))
    for stem in sorted(stems):
        record = root / f"{stem}.manifest.json"
        saved = json.loads(read_artifact(record, artifacts))
        inputs = saved["inputs"]
        if not all(re.fullmatch("[0-9a-f]{64}", inputs.get(k, ""))
                   for k in INPUT_HASHES):
            raise ValueError(f"invalid cache identity for {stem}")
        if identity is None:
            identity = inputs
        if inputs != identity:
            raise ValueError(f"inconsistent cache identity for {stem}")
        path = root / f"{stem}.pt"
        data = read_artifact(path, artifacts)
        if saved["bytes"] != {path.name: len(data)}:
            raise ValueError(f"byte count mismatch for {stem}")
        sha = artifacts[path.name]["sha256"]
        if "output_sha256" in saved:
            if saved["output_sha256"] != sha:
                raise ValueError(f"SHA-256 mismatch for {stem}")
        elif "solver_version" in inputs:
            raise ValueError(f"missing output SHA-256 for {stem}")
        else:
            pins[path.name] = sha
            pins[record.name] = artifacts[record.name]["sha256"]
        manifests[stem] = saved.get("fallbacks", [])
        products[stem] = data
    return products, {
        "cache_identity": identity, "artifacts": artifacts,
        "first_read_content_sha256_pins": pins, "saved_fallbacks": manifests,
    }


def recover_pool(pool_sha256: str, baseline: dict | None = None):
    """Splits precede screening. Match the 30 survivors to the saved pool digest."""
    rows = json.loads(CENSUS.read_text())["admitted"]
    recs = {r["repo_id"]: r for r in rows}
    candidates = sorted(
        r for r, v in recs.items()
        if v["interface_format"] == "chat_instruct_compatible" and r != ANCHOR_REPO
    )
    assigned = assign_lineage_splits(candidates, anchor=ANCHOR_REPO, seed=0)
    for subset in itertools.combinations(candidates, EXPECTED_SHAPE[0]):
        pool = list(subset)
        splits = {r: assigned[r] for r in pool}
        train = [i for i, r in enumerate(pool) if splits[r] == "train"]
        revisions = [(r, recs[r]["commit_sha"]) for r in (ANCHOR_REPO, *pool)]
        if digest([revisions, train]) != pool_sha256:
            continue
        if baseline is not None and (
            pool != baseline["pool"] or splits != baseline["splits"]
        ):
            raise ValueError("baseline pool or splits mismatch")
        val = [i for i, r in enumerate(pool) if splits[r] == "val"]
        return pool, splits, train, val
    raise ValueError("no census pool and training indices match the saved identity")
