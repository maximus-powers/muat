"""Tier 1 measurements. Use only development entries in the keyed response archive."""

from __future__ import annotations
import gzip
import itertools
import json
from typing import Any
import numpy as np
from safetensors.numpy import load_file, save_file
from prepare import BASE, CHARTS, ROOT, digest, require, write


def collect() -> None:
    ids = json.loads((ROOT / "identities.json").read_text())
    atlas = load_file(str(ROOT / "atlas.safetensors"))
    indices = json.loads((BASE / "panels.json").read_text())["indices"]
    require(len(set(indices)) == 256)
    manifest = json.loads((BASE / "manifest.json").read_text())
    dev = json.loads(gzip.decompress((BASE / "development.json.gz").read_bytes()))
    pivots = dev["common"]["fit"]
    live = np.flatnonzero(atlas["live"]).tolist()
    views: dict[int, dict[str, Any]] = {}
    gaps = {}
    with np.load(BASE / "functional.npz") as features:
        for i in live:
            repo, revision, _, split, chart, _ = ids[i]
            require(split in ("fit", "val"))
            key = repo.lower()
            folder = "paired" if chart == "bidirectional_encoder" else "live"
            name = folder + "/" + repo.replace("/", "__") + ".npz"
            file = BASE.parent / name
            require(digest(file) == manifest["live_responses"][name])
            with np.load(file) as measured:
                require(json.loads(str(measured["meta"]))["revision"] == revision)
                v = measured[chart].astype(float)
                v /= np.linalg.norm(v, axis=1, keepdims=True)
                axis = v[0] - v[1]
                diff = (v[2::2] - v[3::2]) @ (axis / np.linalg.norm(axis))
                gaps[i] = diff[indices]
            views[i] = {
                c: features[key + "|" + c] for c in CHARTS if key + "|" + c in features
            }
            require(chart in views[i])
    pcs: dict[tuple[int, str], Any] = {}
    keys = {ids[i][0].lower(): i for i in live}
    for tag in CHARTS:
        rows = [views[keys[k]][tag] for k in pivots if tag in views[keys[k]]]
        matrix = np.stack(rows)
        mu = matrix.mean(0)
        basis = np.linalg.svd(matrix - mu, full_matrices=False)[2][:2].T
        for i in live:
            if tag in views[i]:
                pcs[i, tag] = (views[i][tag] - mu) @ basis
        if not np.isfinite(basis).all():
            raise ValueError("Singular chart")
    pairs = []
    for i in live:
        for src, dst in itertools.permutations(sorted(views[i]), 2):
            if ids[i][3] == "val":
                case = dev["cases"][ids[i][0].lower()]
                for c in (src, dst):
                    np.testing.assert_allclose(
                        pcs[i, c], case[c]["pc"], rtol=1e-5, atol=1e-5
                    )
            pairs.append((i, CHARTS.index(src), CHARTS.index(dst)))
    val = [p for p in pairs if ids[p[0]][3] == "val"]
    require(len(val) == 22)
    save_file(
        dict(
            indices=np.array(live),
            gaps=np.array([gaps[i] for i in live], dtype="float32"),
            pairs=np.array(pairs),
            pc=np.array(
                [[pcs[i, CHARTS[a]], pcs[i, CHARTS[b]]] for i, a, b in pairs],
                dtype="float32",
            ),
        ),
        str(ROOT / "responses.safetensors"),
    )
    write(ROOT / "pairs.json", [[ids[i][0], CHARTS[a], CHARTS[b]] for i, a, b in val])
    print(len(live), len(pairs), len(val))


if __name__ == "__main__":
    collect()
