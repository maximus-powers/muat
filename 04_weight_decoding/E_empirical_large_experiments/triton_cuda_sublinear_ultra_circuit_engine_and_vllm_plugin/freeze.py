"""Deterministic packaging of downloaded development files, without Modal or Git."""

from __future__ import annotations
import argparse
import gzip
import zipfile
import tarfile
from pathlib import Path
from grid import PRICE
from metrics import JOBS, Row, canonical, need, parse, sha
from score_frozen import ROOT, diagnostics, inventory, packages, split, sums, validate


def distributions(raw: Path, digests: dict[str, str] | None = None) -> dict[str, str]:
    files = parse((ROOT / "packages.json").read_bytes())["files"]
    output = {}
    folder = raw / "dist"
    need(folder.is_dir() and not folder.is_symlink(), "distribution directory")
    for p in sorted(folder.iterdir()):
        need(
            p.is_file() and not p.is_symlink() and p.name.endswith((".whl", ".tar.gz")),
            "unexpected archive",
        )
        path = "dist/" + p.name
        output[path] = sha(p.read_bytes())
        if digests is not None:
            need(output[path] == digests.get(path), "distribution identity")
        name = p.name.split("-")[0].replace("_", "-")
        expected = {
            f.split("/src/")[1]: h for f, h in files.items() if f"/{name}/src/" in f
        }
        actual = {}
        if p.suffix == ".whl":
            with zipfile.ZipFile(p) as archive:
                actual = {
                    f: sha(archive.read(f))
                    for f in archive.namelist()
                    if f.endswith(".py")
                }
        else:
            with tarfile.open(p) as tar:
                for item in tar.getmembers():
                    if "/src/" in item.name and item.name.endswith(".py"):
                        stream = tar.extractfile(item)
                        if stream is None:
                            raise ValueError("missing source")
                        actual[item.name.split("/src/")[1]] = sha(stream.read())
        need(bool(expected) and expected == actual, "archive source")
    need(
        len(output) == 4 and (digests is None or output == digests),
        "distribution coverage",
    )
    return output


def package(raw: Path) -> None:
    packages(ROOT)
    sources = {
        str(p.relative_to(raw)): p.read_text()
        for p in raw.glob("development/*/code/*.py")
        if p.parent.parent.name != "eager"
    }
    records: Row = {}
    versions: Row = {}
    identities: Row = {}
    for chip in PRICE:
        for job in JOBS:
            kind = "kernels" if job.isdecimal() else job
            path = f"development/{kind}/{chip}-{job}.json"
            b = (raw / path).read_bytes()
            r = parse(b)
            need(canonical(r) == b, "canonical raw receipt")
            records[path] = r
            versions["serving" if job == "serving" else "cuda"] = {
                k: r[k] for k in ("torch", "triton", "cuda", "vllm", "image")
            }
            identities[kind] = r["sources"]
            for f, h in r["sources"].items():
                need(
                    sha(sources[f"development/{kind}/code/{f}"].encode()) == h,
                    "executed source",
                )
    dist = distributions(raw)
    runtime = dict(**versions, sources=identities, dist=dist)
    board = validate(
        {Path(n).stem: r for n, r in records.items()}, "development", runtime
    )
    hashes = {k: sha(canonical(v)) for k, v in records.items()}
    hashes.update({k: sha(v.encode()) for k, v in sources.items()})
    eager = raw / "development/eager"
    audit = dict(
        code={p.name: p.read_text() for p in (eager / "code").glob("*.py")},
        runs={
            chip: parse((eager / (chip + "-serving.json")).read_bytes())
            for chip in PRICE
        },
    )
    hashes.update(
        diagnostics(
            audit, {Path(n).stem: r for n, r in records.items()}, board, runtime
        )
    )
    hashes.update(dist)
    need((raw / "SHA256SUMS").read_bytes() == sums(hashes), "volume digests")
    outputs = {
        "runtime.json": canonical(runtime),
        "raw.sha256": sums(hashes),
        "splits_manifest.json": canonical(split()),
        "scoreboard.json": canonical(board),
        "development.json.gz": gzip.compress(
            canonical(dict(sources=sources, records=records, eager=audit)),
            compresslevel=6,
            mtime=0,
        ),
    }
    for name, blob in outputs.items():
        dest = ROOT / name
        need(not dest.exists() or dest.read_bytes() == blob, "existing freeze differs")
    for name, blob in outputs.items():
        (ROOT / name).write_bytes(blob)
    (ROOT / "SHA256SUMS").write_bytes(sums(inventory(ROOT)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    package(parser.parse_args().raw)
