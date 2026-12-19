"""Repository and measurement identities, independent of numeric outcomes."""

from __future__ import annotations
import itertools
from pathlib import Path
import json
from metrics import CHARTS, Row, need, pack, sha

N = 22550
DEV = 137450
WORKERS = 12
WIDTHS = (2, 128, 2)
ATLAS = "299f5111098bc7b9cbe4ca3898de4b8b069f32b11bf7a9011558ee9d05e2fe58"
VOLUME = "35f9259b8f8547d766fe6b3977663ae0e3d03c4d9bd515796676329975495df7"


def identities(base: Path, source: Path) -> tuple[Row, Row]:
    import pyarrow.parquet as pq
    from prepare import digest

    need(digest(base / "manifest.json") == ATLAS, "atlas")
    manifest = json.loads((base / "manifest.json").read_bytes())
    artifacts = manifest["artifacts"]
    for name in ("atlas.parquet", "live.json"):
        need(digest(base / name) == artifacts[name], "catalog")
    cols = ["repo", "revision", "component", "split", "family", "measurement_tier"]
    records = pq.read_table(base / "atlas.parquet", columns=cols).to_pylist()
    dev = json.loads((source / "identities.json").read_bytes())
    need(
        [[r[k] for k in cols] for r in records if r["split"] in ("fit", "val")] == dev
        and len(records) == N + DEV,
        "development rows",
    )
    reserved = sorted(
        (r for r in records if r["split"] == "heldout"), key=lambda r: r["repo"]
    )
    need({r["component"] for r in reserved}.isdisjoint(r[2] for r in dev), "lineages")
    names = [r["repo"] for r in reserved]
    fit = sorted(r[0] for r in dev)
    need(
        len(names) == len(set(names)) == N
        and len(fit) == len(set(fit)) == DEV
        and set(names).isdisjoint(fit),
        "repository coverage",
    )
    live = json.loads((base / "live.json").read_bytes())
    responses = []
    bridges = []
    for i, r in enumerate(reserved):
        if r["measurement_tier"] != "live_gpu_forward":
            continue
        meta = live[r["repo"].lower()]
        need(
            meta["repo"] == r["repo"]
            and meta["revision"] == r["revision"]
            and r["family"] in meta["charts"],
            "live identity",
        )
        responses.append([i, sha(pack(r["component"])), CHARTS.index(r["family"])])
        for a, b in itertools.permutations(sorted(meta["charts"]), 2):
            bridges.append([i, CHARTS.index(a), CHARTS.index(b)])
    pin = dict(
        repository_sha256=sha(pack(names)),
        development_sha256=sha(pack(fit)),
        response=responses,
        bridge=bridges,
        targets_sha256=artifacts["heldout_input.json.gz"],
        live_sha256=artifacts["live.json"],
    )
    return pin, dict(reserved=names, development=fit)


def coverage(roster: Row, pin: Row) -> None:
    need(set(roster) == {"reserved", "development"}, "roster")
    for key, n, field in (
        ("reserved", N, "repository_sha256"),
        ("development", DEV, "development_sha256"),
    ):
        names = roster[key]
        need(
            isinstance(names, list)
            and all(isinstance(s, str) and s for s in names)
            and len(names) == len(set(names)) == n
            and names == sorted(names)
            and sha(pack(names)) == pin[field],
            "repository membership",
        )
    need(
        set(roster["development"]).isdisjoint(roster["reserved"]), "repository crossing"
    )


def positions(index: int, n: int) -> list[int]:
    need(
        type(index) is int and 0 <= index < WORKERS and type(n) is int and n > 0,
        "partition bounds",
    )
    return list(range(index, n, WORKERS))


def panel_ids(pin: Row) -> list[list[int]]:
    return [
        list(range(N)),
        [r[0] for r in pin["response"]],
        [r[0] for r in pin["bridge"]],
    ]
