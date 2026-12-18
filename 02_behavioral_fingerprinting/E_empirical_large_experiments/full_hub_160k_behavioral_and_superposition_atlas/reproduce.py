"""Recover pinned inputs on an empty replication volume, independent of Hub sort order."""

from __future__ import annotations

import asyncio
import gzip
import json
import os
import shutil
import sys
import tarfile

import aiohttp

from catalog import ROOT, Row
from freeze import packages
from headers import Reader
from metrics import canonical, require
from score_frozen import ROOT as HERE
from score_frozen import checksum, read, verify


def setup() -> None:
    verify()
    packages()
    if any(ROOT.iterdir()):
        raise ValueError("choose an empty replication volume")
    for name in ("pins", "ranges", "runtime"):
        (ROOT / name).mkdir()
    for name, row in read(HERE / "pins.json.gz").items():
        (ROOT / "pins" / name).write_bytes(canonical(row))
    for p in HERE.glob("*.py"):
        shutil.copyfile(p, ROOT / "runtime" / p.name)
    src = (
        HERE.parents[2]
        / "02_behavioral_fingerprinting/behavioral-fingerprinting/src/behavioral_fingerprinting"
    )
    shutil.copytree(
        src,
        ROOT / "runtime/behavioral_fingerprinting",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    import panel
    import prompts

    prompts.main()
    require(
        checksum(ROOT / "prompts.json")
        == read(HERE / "manifest.json")["artifacts"]["prompts.json"],
        "prompt drift",
    )
    panel.render()
    with tarfile.open(ROOT / "media.tar", "w") as archive:
        for folder in ("charts", "speech"):
            archive.add(ROOT / folder, arcname=folder)
    jobs = [r["repo"] for r in read(HERE / "live.json").values()]
    masked = [n[:-5].replace("__", "/") for n in read(HERE / "manifest.json")["masked"]]
    (ROOT / "jobs.json").write_bytes(canonical({"live": jobs, "masked": masked}))


async def recheck(reader: Reader, row: Row) -> Row:
    header = await reader.inspect(row, row["files"][0])
    require(header == row["header"] and row["lfs_oid"] == header["oid"], "range drift")
    return {
        k: v
        for k, v in row.items()
        if k
        not in (
            "component",
            "split",
            "measurement_tier",
            "eligible",
            "edges",
            "clone_alias_of",
        )
    }


async def ranges() -> None:
    auth = {"Authorization": "Bearer " + os.environ["HF_TOKEN"]}
    async with aiohttp.ClientSession(
        headers=auth, connector=aiohttp.TCPConnector(limit=45)
    ) as session:
        reader = Reader(session)
        for source in sorted(HERE.glob("catalog_*.jsonl.gz")):
            with gzip.open(source, "rb") as f:
                rows = [json.loads(line) for line in f]
            for start in range(0, len(rows), 250):
                dest = ROOT / "ranges" / f"{source.stem}-{start:05}.json.gz"
                if dest.exists():
                    continue
                records = await asyncio.gather(
                    *(
                        recheck(reader, row)
                        for row in rows[start : start + 250]
                        if "group" not in row
                    )
                )
                tmp = dest.with_suffix(".part")
                tmp.write_bytes(gzip.compress(canonical(records), mtime=0))
                tmp.replace(dest)


def rebuild() -> None:
    from development import main
    from screen import inventory

    expected = read(HERE / "manifest.json")
    require(
        set(inventory()[2]) == set(read(HERE / "live.json")),
        "incomplete live responses",
    )
    require(
        {p.name for p in (ROOT / "masked").glob("*.json")} == set(expected["masked"]),
        "missing encoder screens",
    )
    main()


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "setup":
        setup()
    elif command == "ranges":
        asyncio.run(ranges())
    elif command == "analyze":
        rebuild()
    else:
        raise ValueError("expected setup, ranges or analyze")
