"""Run the original multi-task learner on nested, smaller Fit cohorts."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

HYPER = Path("/hyper")
FROZEN = "35f9259b8f8547d766fe6b3977663ae0e3d03c4d9bd515796676329975495df7"


def digest(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inputs() -> dict[str, str]:
    manifest = HYPER / "SHA256SUMS"
    if digest(manifest) != FROZEN:
        raise ValueError("Source inventory changed")
    hashes = {r[66:]: r[:64] for r in manifest.read_text().splitlines()}
    names = [
        "jobs.json",
        "identities.json",
        "bank.safetensors",
        "atlas.safetensors",
        "responses.safetensors",
        "screen.json",
        "splits_manifest.json",
        *["runtime/" + s + ".py" for s in ("learn", "metrics", "prepare")],
    ]
    for j in range(51):
        names.extend([f"receipts/{j:03}.json", f"sketches/{j:03}.safetensors"])
    for a in range(6):
        for seed in (49, 149, 249):
            names.extend(
                [f"checkpoints/{a}-{seed}.safetensors", f"results/{a}-{seed}.json"]
            )
    for name in names:
        if digest(HYPER / name) != hashes[name]:
            raise ValueError("Source mismatch " + name)
    return {name: hashes[name] for name in names}


def order(data: dict[str, Any], jobs: list[dict[str, Any]]) -> list[int]:
    fit = data["masks"][3]
    small = data["masks"][2]
    if int(fit.sum()) != 115060 or int(small.sum()) != 10000 or (small & ~fit).any():
        raise ValueError("Invalid partitions")
    # Keep all weight-supervision anchors and one live pair per available chart.
    chosen = [int(jobs[j]["idx"]) for j in (6, 45, 48, 49)]
    for tag in range(6):
        chosen.append(
            int(torch.where(small & data["live"] & (data["tags"] == tag))[0][0])
        )
    chosen.extend(j["idx"] for j in jobs[:48])
    chosen.extend(torch.where(small & data["live"])[0].tolist())
    chosen.extend(torch.where(small)[0].tolist())
    chosen.extend(torch.where(fit)[0].tolist())
    ids = list(dict.fromkeys(chosen))
    if len(ids) != 115060 or not small[ids[:10000]].all() or not fit[ids].all():
        raise ValueError("Cohort leakage")
    return ids


def main(n: int) -> None:
    if n not in (24, 1000):
        raise ValueError("Use frozen checkpoints at the two larger sizes")
    hashes = inputs()
    reg = json.loads((HYPER / "splits_manifest.json").read_bytes())
    ids = json.loads((HYPER / "identities.json").read_bytes())
    data = load_file(str(HYPER / "atlas.safetensors"))
    selected = order(data, reg["jobs"])[:n]
    if any(ids[i][3] != "fit" for i in selected):
        raise ValueError("Non-Fit row")
    data["masks"][2].zero_()
    data["masks"][2, selected] = True
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for key in (
            "splits_manifest.json",
            "sketches",
            "receipts",
            "responses.safetensors",
        ):
            (root / key).symlink_to(HYPER / key)
        save_file(data, str(root / "atlas.safetensors"))
        for key in ("results", "checkpoints"):
            (root / key).mkdir()
        sys.path.insert(0, str(HYPER / "runtime"))
        import learn

        learn.ROOT = root
        learn.fit(2, 49)
        r = json.loads((root / "results/2-49.json").read_bytes())
        checkpoint = root / "checkpoints/2-49.safetensors"
        if r["fit_counts"][0] != n or r["checkpoint"] != digest(checkpoint):
            raise ValueError("Unpaired corpus training")
        r.update(
            arm="omnimodal_subset",
            indices=selected,
            learner=hashes["runtime/learn.py"],
            source=FROZEN,
        )
        output = Path("/out/fits")
        output.mkdir(exist_ok=True)
        (output / f"{n}.safetensors").write_bytes(checkpoint.read_bytes())
        (output / f"{n}.json").write_text(
            json.dumps(r, sort_keys=True, allow_nan=False)
        )
        print(n, r["fit_counts"], r["checkpoint"], flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
