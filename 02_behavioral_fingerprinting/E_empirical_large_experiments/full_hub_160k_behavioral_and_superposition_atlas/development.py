"""Materialize one measurement bundle, with no path to run confirmation."""

from __future__ import annotations

import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from catalog import ROOT, Row
from geometry import active, align, extend, extract
from metrics import canonical, compare, require
from population import SPLITS, TOTAL, choose, coverage, lineages, partition
from screen import SUITES, inventory, screen

HERE = Path(__file__).resolve().parent


def checksum(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path: Path, data: object) -> None:
    raw = canonical(data)
    path.write_bytes(
        gzip.compress(raw, compresslevel=6, mtime=0) if path.suffix == ".gz" else raw
    )


def index(
    rows: Row,
    split: dict[str, str],
    comp: dict[str, str],
    tiers: list[str],
    mask: Row,
    out: Path,
) -> None:
    # Split the portable index to keep every member well below repository limits.
    for start in range(0, len(rows), 40000):
        keys = list(rows)[start : start + 40000]
        with (
            (out / f"catalog_{start:06}.jsonl.gz").open("wb") as f,
            gzip.GzipFile(fileobj=f, mode="wb", compresslevel=6, mtime=0) as gz,
        ):
            for i, k in enumerate(keys, start):
                r = rows[k]
                gz.write(
                    canonical(
                        {
                            **{a: b for a, b in r.items() if a != "tags"},
                            "component": comp[k],
                            "split": split[k],
                            "measurement_tier": tiers[i],
                            "eligible": [s for s in SUITES if mask[k][s]],
                        }
                    )
                )


def main() -> None:
    files, views, live = inventory()
    require(96 <= len(files) <= 160, "cohort size")
    rows = choose(views)
    lines = lineages(rows)
    split, comp, seed = partition(lines, views)
    require(
        all(
            split[name] == split[parent]
            for row in lines
            for name in [row.checkpoint]
            for parent in row.parents
            if parent in rows
        ),
        "parent crossing",
    )
    counts = coverage(split, views)
    print("partitions", Counter(split.values()), counts, flush=True)
    out = ROOT / "bundle"
    out.mkdir(exist_ok=True)
    require(not (out / "manifest.json").exists(), "bundle already sealed")
    indices = active(files, split)
    coords, spectra = extract(files, views, indices, out)
    vectors, common, ranks = align(coords, split)
    print("bridge ranks", ranks, flush=True)
    z, tiers, extension = extend(rows, vectors, split)
    mask, admitted, audit = screen(lines, files, split)
    require(len(admitted) >= 36, "insufficient screened fit donors")
    donors = {
        k: dict(
            repo=rows[k]["repo"],
            component=comp[k],
            revision=rows[k]["revision"],
            chart=rows[k]["family"],
            quality=scores,
            vectors=vectors[k],
        )
        for k, scores in admitted.items()
    }
    common.update(suites=SUITES, donors=donors)
    cases = {
        s: {k: v for k, v in vectors.items() if split[k] == s and len(v) > 1}
        for s in SPLITS[1:]
    }
    require(
        all(split[k] == "fit" for k in [*extension["fit"], *common["fit"], *donors]),
        "fit leakage",
    )
    save(out / "heldout_input.json.gz", cases["heldout"])
    save(out / "development.json.gz", {"common": common, "cases": cases["val"]})
    save(out / "validation.json", compare(common, cases["val"]))
    save(out / "spectra.json.gz", spectra)
    save(out / "screen.json.gz", audit)
    save(out / "extension.json", extension)
    save(out / "live.json", live)
    save(out / "panels.json", dict(indices=indices, seed=seed))
    np.savez_compressed(
        out / "donor_coordinates.npz",
        **{f"{k}|{c}": x for k in donors for c, x in coords[k].items()},
    )
    save(
        out / "clean_donors_manifest.json",
        dict(
            donors=donors,
            coordinates="donor_coordinates.npz",
            coordinates_sha256=checksum(out / "donor_coordinates.npz"),
            suites=SUITES,
        ),
    )
    meta = {
        "repo": [r["repo"] for r in rows.values()],
        "revision": [r["revision"] for r in rows.values()],
    }
    table = pa.table(
        {
            **meta,
            "family": [r["family"] for r in rows.values()],
            "component": list(comp.values()),
            "split": [split[k] for k in rows],
            "measurement_tier": tiers,
            "parameters": [r["parameters"] for r in rows.values()],
            "clone_alias_of": [r["clone_alias_of"] for r in rows.values()],
            "lfs_oid": [r["lfs_oid"] for r in rows.values()],
            "z_omni": pa.FixedSizeListArray.from_arrays(
                pa.array(z.ravel()), z.shape[1]
            ),
        }
    )
    require(list(rows) == list(comp) and table.num_rows == TOTAL, "atlas order")
    pq.write_table(table, out / "atlas.parquet", compression="zstd")
    matrix = np.asarray([[mask[k][s] for s in SUITES] for k in rows], dtype=bool)
    require(matrix.shape == (TOTAL, 15), "matrix shape")
    pq.write_table(
        pa.table({**meta, **{s: matrix[:, i] for i, s in enumerate(SUITES)}}),
        out / "eligibility.parquet",
        compression="zstd",
    )
    index(rows, split, comp, tiers, mask, out)
    pins = {
        p.name: json.loads(p.read_bytes())
        for p in sorted((ROOT / "pins").glob("*.json"))
    }
    save(
        out / "pins.json.gz",
        {n: r for n, r in pins.items() if r["repo"].lower() in live or r["group"] == 6},
    )
    save(
        out / "disposition.json",
        {
            "pins": len(pins),
            "nonlive": sorted(
                r["repo"] for r in pins.values() if r["repo"].lower() not in live
            ),
            "range_failures": dict(
                Counter(
                    r["failure"]
                    for path in (ROOT / "ranges").glob("*.json.gz")
                    for r in json.loads(gzip.decompress(path.read_bytes()))
                    if "failure" in r
                )
            ),
        },
    )
    for p in ("prompts.json", "parity.json", "excluded_cycles.json"):
        (out / p).write_bytes((ROOT / p).read_bytes())
    report = dict(
        rows=TOTAL,
        seed=seed,
        modalities=Counter(r["family"] for r in rows.values()),
        tiers=Counter(tiers),
        split=Counter(split.values()),
        components=len(set(comp.values())),
        anchors=counts,
        ranks=ranks,
        live=len(live),
        live_families=Counter(rows[k]["family"] for k in live),
        live_split=Counter(split[k] for k in live),
        direct_screens=len(audit["evidence"]),
        clean_donors=len(admitted),
        all_suites=sum(len(q) == 15 for q in admitted.values()),
        eligible=dict(zip(SUITES, matrix.sum(axis=0).tolist(), strict=True)),
        fit_donors={s: sum(s in q for q in admitted.values()) for s in SUITES},
        parent_edges=sum(len(line.parents) for line in lines),
        aliases=sum(bool(line.clone_alias_of) for line in lines),
        fit_bridges=len(common["fit"]),
        val_bridges=len(cases["val"]),
        reserved_bridges=len(cases["heldout"]),
    )
    manifest = {
        "summary": report,
        "artifacts": {
            p.name: checksum(p) for p in sorted(out.iterdir()) if p.is_file()
        },
        "live_responses": {
            str(p.relative_to(ROOT)): checksum(p) for p in files.values()
        },
        "media_sha256": checksum(ROOT / "media.tar"),
        "masked": {
            p.name: checksum(p) for p in sorted((ROOT / "masked").glob("*.json"))
        },
    }
    save(out / "manifest.json", manifest)
    print(json.dumps(report, indent=2), flush=True)
    print("manifest", checksum(out / "manifest.json"))


if __name__ == "__main__":
    main()
