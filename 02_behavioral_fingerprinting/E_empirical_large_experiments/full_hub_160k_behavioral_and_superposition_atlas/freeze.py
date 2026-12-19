"""Bind the development directory to package sources and a separate remote bundle."""

from __future__ import annotations

import gzip
import importlib.metadata
import os
import shutil
from pathlib import Path

from catalog import ROOT as VOLUME
from custody import state
from metrics import Row, canonical, require, sha
from score_frozen import LOCKED, ROOT, SCOPE, SCORER, VERSIONS, checksum, read, verify


def packages() -> Row:
    repo = ROOT.parents[2]
    files = {
        str(p.relative_to(repo)): checksum(p)
        for p in sorted(repo.glob("0*/[a-z]*-*/src/**/*.py"))
    }
    versions = {k: importlib.metadata.version(k) for k in VERSIONS}
    digest = sha(canonical(files))
    require(
        len(files) == 111 and digest == LOCKED and versions == VERSIONS,
        "package identity",
    )
    return dict(versions=versions, files=files, digest=digest)


def stage() -> None:
    source = VOLUME / "bundle"
    manifest = read(source / "manifest.json")
    for name, expected in manifest["artifacts"].items():
        path = source / name
        require(checksum(path) == expected, "remote drift " + name)
        if name in {
            "development.json.gz",
            "disposition.json",
            "validation.json",
            "screen.json.gz",
            "spectra.json.gz",
            "extension.json",
            "live.json",
            "panels.json",
            "parity.json",
            "excluded_cycles.json",
            "pins.json.gz",
            "clean_donors_manifest.json",
        } or name.startswith("catalog_"):
            shutil.copyfile(path, ROOT / name)
    shutil.copyfile(source / "manifest.json", ROOT / "manifest.json")
    (ROOT / "packages.json").write_bytes(canonical(packages()))


def freeze() -> None:
    require(
        not any((ROOT / n).exists() for n in ("heldout.json", "heldout.sha256")),
        "already exported",
    )
    spool = Path(os.environ.get("ATLAS_SPOOL", "/spool"))
    require(
        VOLUME.is_dir() and spool.is_dir() and VOLUME.resolve() != spool.resolve(),
        "two mounted volumes required",
    )
    custody = state(VOLUME, spool)
    require(custody == [0] * 5, "production activity")
    stage()
    paths = sorted(
        p
        for pattern in ("*.py", "*.ini", "*.md", "*.json", "*.gz", "tests/*.py")
        for p in ROOT.glob(pattern)
        if p.name not in ("dev_freeze_manifest.json", "scorer_binding.json")
    )
    require(all(p.stat().st_size < 50_000_000 for p in paths), "oversize artifact")
    inventory = {str(p.relative_to(ROOT)): checksum(p) for p in paths}
    # Commit to canonical bytes only. No evaluation or case inspection is required.
    sealed = VOLUME / "bundle" / "heldout_input.json.gz"
    dev = dict(
        scope=SCOPE,
        status="frozen",
        packages=LOCKED,
        custody=custody,
        files=dict(inventory),
        cases_sha256=sha(gzip.decompress(sealed.read_bytes())),
    )
    (ROOT / "dev_freeze_manifest.json").write_bytes(canonical(dev))
    inventory["dev_freeze_manifest.json"] = sha(canonical(dev))
    binding = dict(
        scope=SCOPE, freeze=sha(canonical(dev)), files={n: inventory[n] for n in SCORER}
    )
    (ROOT / "scorer_binding.json").write_bytes(canonical(binding))
    inventory["scorer_binding.json"] = sha(canonical(binding))
    (ROOT / "SHA256SUMS").write_text(
        "".join(f"{h}  {name}\n" for name, h in sorted(inventory.items()))
    )
    print(verify()[1])
    print("production", custody)


if __name__ == "__main__":
    freeze()
