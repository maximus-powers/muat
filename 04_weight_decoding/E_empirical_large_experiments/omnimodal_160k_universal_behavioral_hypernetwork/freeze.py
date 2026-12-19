"""Build a portable replay from all recorded Fit and Validation runs."""

from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import shutil
from typing import Any
from pathlib import Path
from safetensors.numpy import load_file
import numpy as np
from metrics import Row, ARMS, LOCKED, SEEDS, pack, sha, need
from prepare import ROOT as VOLUME, digest
from score_frozen import ROOT, read, validate, verify, TASKS


def encode(x: Any) -> str:
    return str(x.astype("<f4").tobytes().hex())


def save(name: str, x: Row) -> None:
    (ROOT / name).write_bytes(pack(x) + b"\n")


def peak(jobs: list[Row]) -> int:
    times = [(j["start"], 1) for j in jobs] + [(j["end"], -1) for j in jobs]
    active = high = 0
    for _, d in sorted(times):
        active += d
        high = max(high, active)
    return high


def collect() -> None:
    from cohort import identities

    split = read(VOLUME / "splits_manifest.json")
    split["confirmation"], _ = identities(Path("/atlas/bundle"), VOLUME)
    save("splits_manifest.json", split)
    panels: Row = {key: dict(arms={name: [] for name in ARMS}) for key in TASKS}
    jobs = []
    results = VOLUME / "results"
    for i, arm in enumerate(ARMS):
        for seed in SEEDS if i < 6 else SEEDS[:1]:
            name = f"{i}-{seed}"
            job = read(results / (name + ".json"))
            need(job["arm"] == arm and job["seed"] == seed, "training receipt")
            if i < 6:
                need(
                    job["checkpoint"]
                    == digest(VOLUME / "checkpoints" / (name + ".safetensors")),
                    "checkpoint",
                )
            jobs.append(job)
            arr = load_file(str(results / (name + ".safetensors")))
            for k, key in enumerate(TASKS):
                frame = panels[key]
                target = encode(arr["y" + str(k)])
                tags = arr["tag" + str(k)].tolist()
                need(
                    frame.setdefault("target", target) == target
                    and frame.setdefault("tags", tags) == tags,
                    "divergent targets",
                )
                frame["arms"][arm].append(encode(arr["pred" + str(k)]))
    receipts = []
    for i in range(51):
        row = read(VOLUME / "receipts" / f"{i:03d}.json")
        path = VOLUME / "sketches" / f"{i:03d}.safetensors"
        need(digest(path) == row["sha256"], "sketch")
        sk = load_file(str(path))
        row["quarter_relative_error"] = float(
            np.linalg.norm(sk["summary"] - sk["quarter"])
            / np.linalg.norm(sk["summary"])
        )
        receipts.append(row)
    behavior = {
        r["suite"]: r for r in (read(results / f"behavior-{i}.json") for i in [48, 35])
    }
    data = dict(
        runs=jobs,
        receipts=receipts,
        panels=panels,
        behavior=behavior,
        pairs=read(VOLUME / "pairs.json"),
        vault=read(VOLUME / "vault.json"),
        screen=read(VOLUME / "screen.json"),
        training_peak=peak(jobs),
        sketch_peak=peak(receipts),
    )
    scores = validate(data, split)
    save("scoreboard.json", scores)
    (ROOT / "development.json.gz").write_bytes(gzip.compress(pack(data), mtime=0))
    print("concurrency", peak(receipts), peak(jobs))
    print(
        "quarter relative error",
        np.median([j["quarter_relative_error"] for j in receipts]),
    )
    repo = ROOT.parents[2]
    files = {
        str(p.relative_to(repo)): digest(p)
        for p in sorted(repo.glob("0*/[a-z]*-*/src/**/*.py"))
    }
    need(len(files) == 115 and sha(pack(files)) == LOCKED, "package lock")
    save(
        "packages.json",
        dict(
            files=files,
            digest=LOCKED,
            versions={
                "behavioral-fingerprinting": "1.0.0",
                "behavioral-algebra": "1.0.0",
                "weight-decoding": "1.1.0",
            },
        ),
    )


def inventory() -> None:
    def record(p: Path) -> str:
        return f"{digest(p)}  {p.relative_to(VOLUME)}\n"

    members = [
        p
        for p in sorted(VOLUME.rglob("*"))
        if p.is_file() and p != VOLUME / "SHA256SUMS"
    ]
    with ThreadPoolExecutor(16) as pool:
        records = list(pool.map(record, members))
    (VOLUME / "SHA256SUMS").write_text("".join(records))
    shutil.copyfile(VOLUME / "SHA256SUMS", ROOT / "volume.sha256")
    paths = [
        *ROOT.glob("*.py"),
        *ROOT.glob("tests/*.py"),
        *ROOT.glob("*.md"),
        *ROOT.glob("*.json"),
        *ROOT.glob("*.gz"),
        ROOT / "mypy.ini",
        ROOT / "volume.sha256",
    ]
    (ROOT / "SHA256SUMS").write_text(
        "".join(f"{digest(p)}  {p.relative_to(ROOT)}\n" for p in sorted(paths))
    )
    print(json.dumps(verify(), sort_keys=True))


if __name__ == "__main__":
    collect()
    inventory()
