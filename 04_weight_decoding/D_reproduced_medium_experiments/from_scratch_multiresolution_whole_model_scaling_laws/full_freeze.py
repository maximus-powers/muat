"""Archive only the new evidence, retaining both previous manifests verbatim."""

from __future__ import annotations

import gzip
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from artifacts import ORIGINAL, manifest
from collect import read
from design import tasks
from full_blank import BLANK
from layout import inspect
from metrics import Row, canonical, check, sha
from native import upstream
from teacher_inputs import DEST, PREVIOUS, ROOT, TEACHERS, digest

TRAINED = "d069458b30711866dffedbbab3012bf4e7a8ad54353f43552d76cd55820526f0"
BASE = Path(__file__).resolve().parent


def prior_receipts() -> dict[str, str]:
    checks: dict[str, str] = {}
    for rel, expected, n in (
        ("SHA256SUMS", ORIGINAL, 116),
        ("frozen/SHA256SUMS", TRAINED, 226),
    ):
        path = ROOT / rel
        check(digest(path) == expected, "Prior manifest")
        rows = {
            line[66:]: line[:64]
            for line in path.read_text().splitlines()
            if line.endswith("/receipt.json")
        }
        check(len(rows) == n and not set(checks).intersection(rows), "Prior panel")
        checks.update(rows)
    with ThreadPoolExecutor(8) as pool:
        actual = pool.map(digest, [ROOT / key for key in checks])
        check(
            dict(zip(checks, actual, strict=True)) == checks, "Prior receipts changed"
        )
    print("Verified", len(checks), "prior receipts", flush=True)
    return checks


def inspect_unit(folder: Path) -> Row:
    from safetensors import safe_open

    stored = inspect(folder)
    gains = []
    with safe_open(str(folder / "model.safetensors"), framework="pt") as f:
        for name in sorted(f.keys()):
            if name.endswith("norm.weight"):
                check(bool((f.get_tensor(name) == 1).all()), "Non-unit RMS gain")
                gains.append(name)
    return dict(stored, unit_gains=gains)


def gather() -> Row:
    prev = ROOT / "frozen/development.json.gz"
    check(digest(prev) == PREVIOUS, "Prior evidence")
    dev: Row = json.loads(gzip.decompress(prev.read_bytes()))
    split = read(BASE / "splits_manifest.json")
    for key, value in split["selection_files"].items():
        check(digest(ROOT / "selection" / key) == value, "Panel change")
    previous = prior_receipts()
    records = {}
    blank = ROOT / "models" / BLANK
    for task in tasks(BLANK):
        folder = DEST / "blank" / task
        row = read(folder / "receipt.json")
        if "artifacts" in row:
            row["items"] = upstream(ROOT, folder / "native", task, row)
        records[task] = row
    teachers = {}
    for key in TEACHERS:
        directory = DEST / "teachers" / key
        teachers[key] = dict(
            health=read(directory / "health.json"),
            engine=read(DEST / "prose" / key / "receipt.json"),
            stored=inspect_unit(directory),
        )
    paths = [
        ROOT / p
        for p in ("SHA256SUMS", "frozen/SHA256SUMS", "frozen/development.json.gz")
    ]
    for directory in (
        blank,
        DEST / "teachers",
        DEST / "inputs",
        DEST / "prose",
        DEST / "blank",
    ):
        paths.extend(p for p in directory.rglob("*") if p.is_file())
    paths.append(DEST / "scope.json")
    with ThreadPoolExecutor(6) as pool:
        files = {
            str(p.relative_to(ROOT)): h
            for p, h in zip(paths, pool.map(digest, paths), strict=True)
        }
    data = dict(
        files=files,
        previous=sha(canonical(previous)),
        teachers=teachers,
        scope=read(DEST / "scope.json"),
        blank=dict(
            receipt=read(blank / "print.json"),
            stored=inspect_unit(blank),
            measurements=records,
        ),
    )
    dev["full1536"] = data
    return dev


def save(dev: Row) -> None:
    from full_replay import replay_full

    summary = replay_full(dev, read(BASE / "splits_manifest.json"), BASE)
    print(json.dumps(summary, sort_keys=True), flush=True)
    directory = DEST / "frozen"
    directory.mkdir(exist_ok=True)
    for key, raw in (
        ("SHA256SUMS", manifest(dev["full1536"]["files"])),
        ("development.json.gz", gzip.compress(canonical(dev), mtime=0)),
    ):
        path = directory / key
        if not path.exists():
            with path.open("xb") as f:
                f.write(raw)
        check(path.read_bytes() == raw, "Existing native archive differs")
        print(key, sha(raw), flush=True)


if __name__ == "__main__":
    save(gather())
