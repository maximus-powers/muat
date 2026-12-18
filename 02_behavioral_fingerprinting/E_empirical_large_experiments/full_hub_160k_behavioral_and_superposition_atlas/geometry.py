"""Compute aligned, shuffled, variance-truncated and independent chart readouts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from behavioral_algebra import BridgeAnchorObservation, UniversalOmniLatentAtlas
from behavioral_fingerprinting import OmniModalBridgePanel

from catalog import FAMILIES, Row
from metrics import ARMS, DIM, require
from panel import Array, observe, panel


def active(files: dict[str, Path], split: dict[str, str]) -> list[int]:
    candidates = panel()[1:]
    columns = []
    for c in FAMILIES:
        group = []
        for k, path in sorted(files.items()):
            if split[k] != "fit":
                continue
            with np.load(path, allow_pickle=False) as data:
                if c in data:
                    obs = observe(data[c].astype(float))
                    group.append(obs["logp"][:, 0] - obs["logp"][:, 1])
        x = np.array(group).T
        require(x.shape[1] >= 2, "missing fit disagreement")
        columns.append((x - x.mean(1, keepdims=True)) / np.sqrt(x.shape[1]))
    # Joint pivots keep correspondences identical. Equalize the per-chart sample mass.
    margins = np.concatenate(columns, axis=1)
    selected = [
        OmniModalBridgePanel(c).select_active_probes(candidates, margins)
        for c in FAMILIES
    ]
    require(all(v == selected[0] for v in selected), "different panel")
    return [candidates.index(p) for p in selected[0]]


def extract(
    files: dict[str, Path], views: dict[str, list[str]], indices: list[int], out: Path
) -> tuple[Row, Row]:
    coords: Row = {}
    spectra: Row = {}
    for k, path in sorted(files.items()):
        with np.load(path, allow_pickle=False) as data:
            coords[k] = {}
            spectra[k] = {}
            for c in views[k]:
                x = observe(data[c].astype(float))
                chart = OmniModalBridgePanel(c)
                coords[k][c] = chart.extract_chart_coordinates(
                    x["hidden"][indices], x["logp"][indices]
                )
                sv, rank, load = chart.compute_superposition_spectrum(x["jac"][indices])
                require(rank > 0, "zero Jacobian")
                spectra[k][c] = dict(
                    singular_values=sv.tolist(), effective_rank=rank, load=load
                )
    np.savez_compressed(
        out / "functional.npz",
        **{f"{k}|{c}": x for k, v in coords.items() for c, x in v.items()},
    )
    return coords, spectra


def ridge(x: Array, y: Array, penalty: float = 1e-5) -> Array:
    offset = x.mean(0)
    centered = x - offset
    coef = np.linalg.solve(
        centered.T @ centered + penalty * np.eye(x.shape[1]),
        centered.T @ (y - y.mean(0)),
    )
    return np.asarray(np.vstack([coef, y.mean(0) - offset @ coef]).T, dtype=float)


def align(coords: Row, split: dict[str, str]) -> tuple[Row, Row, Row]:
    fit = sorted(k for k, v in coords.items() if split[k] == "fit" and len(v) > 1)
    model = UniversalOmniLatentAtlas(
        [BridgeAnchorObservation(k, coords[k]) for k in fit], d_z=DIM
    )
    require(set(model.chart_ranks) == set(FAMILIES), "incomplete atlas")
    pcs: Row = {k: {} for k in coords}
    for c in FAMILIES:
        x = np.stack([coords[k][c] for k in fit if c in coords[k]])
        mean = x.mean(axis=0)
        axes = np.linalg.svd(x - mean, full_matrices=False)[2][:DIM].T
        for k, v in coords.items():
            if c in v:
                pcs[k][c] = (v[c] - mean) @ axes
    truncated = UniversalOmniLatentAtlas(
        [BridgeAnchorObservation(k, pcs[k]) for k in fit], d_z=DIM
    )
    models = (model, model.build_shuffled_bridge_control(46), truncated)
    vectors: Row = {}
    for k, views in coords.items():
        vectors[k] = {}
        for c, x in views.items():
            pc = pcs[k][c]
            vectors[k][c] = {
                "pc": pc.tolist(),
                "unstitched": pc.tolist(),
                **{
                    arm: m.project_checkpoint(
                        c, pc if arm == "truncated" else x
                    ).tolist()
                    for arm, m in zip(ARMS[:3], models, strict=True)
                },
            }
    maps: Row = {a: {} for a in ARMS[:3]}
    bank = {}
    for c in FAMILIES:
        rows = [vectors[k][c] for k in fit if c in vectors[k]]
        basis = np.array([r["pc"] for r in rows])
        bank[c] = basis.tolist()
        for arm in maps:
            z = np.array([r[arm] for r in rows])
            maps[arm][c] = {
                "decode": ridge(z, basis).tolist(),
                "encode": ridge(basis, z).tolist(),
            }
    return vectors, dict(fit=fit, maps=maps, random=bank), model.chart_ranks


def features(row: Row) -> list[float]:
    h = row["header"]
    return (
        [
            np.log1p(x)
            for x in (
                row["parameters"],
                h["elements"],
                h["tensor_count"],
                h["max_dim"],
                h["bytes"],
                h["ndim_max"],
                h["matrix_count"],
                h["matrix_elements"],
                len(h["dtypes"]),
                len(row["files"]),
            )
        ]
        + [float(row["family"] == c) for c in FAMILIES]
        + [float(row["adapter"]), float(bool(row["quantization"]))]
    )


def extend(
    rows: Row, vectors: Row, split: dict[str, str]
) -> tuple[Array, list[str], Row]:
    keys = list(rows)
    live = {
        k: np.mean([p["stitched"] for p in views.values()], axis=0)
        for k, views in vectors.items()
    }
    fit = sorted(k for k in live if split[k] == "fit")
    x = np.array([features(rows[k]) for k in keys])
    indices = {k: i for i, k in enumerate(keys)}
    fit_x = x[[indices[k] for k in fit]]
    mean = fit_x.mean(0)
    scale = np.maximum(fit_x.std(0), 0.25)
    coef = ridge((fit_x - mean) / scale, np.stack([live[k] for k in fit]), 1.0)
    z = ((x - mean) / scale) @ coef[:, :-1].T + coef[:, -1]
    tiers = ["header_spectral_chart"] * len(keys)
    for k, v in live.items():
        z[indices[k]] = v
        tiers[indices[k]] = "live_gpu_forward"
    for i, k in enumerate(keys):
        if k in live:
            continue
        row = rows[k]
        if (
            "nf4" in row["quantization"]
            and len(row["edges"]) == 1
            and row["edges"][0] in live
        ):
            z[i] = live[row["edges"][0]]
            tiers[i] = "nf4_parent_surrogate"
    for i, k in enumerate(keys):
        alias = rows[k]["clone_alias_of"]
        if alias and k not in live:
            z[i] = z[indices[alias]]
            tiers[i] = "clone_alias_exact"
    require(bool(np.isfinite(z).all()), "invalid extension")
    return (
        z,
        tiers,
        dict(fit=fit, mean=mean.tolist(), scale=scale.tolist(), coef=coef.tolist()),
    )
