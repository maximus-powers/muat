"""Check the actual mounted tables and donor handoff against the portable evidence."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from catalog import ROOT
from geometry import features as header_features
from metrics import require
from score_frozen import checksum, read


def check(root: Path) -> None:
    bundle = root / "bundle"
    manifest = read(bundle / "manifest.json")
    for k, v in manifest["artifacts"].items():
        require(checksum(bundle / k) == v, k)
    for directory, field in (("", "live_responses"), ("masked", "masked")):
        for name, h in manifest[field].items():
            require(checksum(root / directory / name) == h, name)
    require(checksum(root / "media.tar") == manifest["media_sha256"], "media")
    atlas = pq.read_table(bundle / "atlas.parquet")
    eligibility = pq.read_table(bundle / "eligibility.parquet")
    require(
        atlas.num_rows == eligibility.num_rows == 160000
        and eligibility.num_columns == 17,
        "size",
    )
    for field in ("repo", "revision"):
        require(atlas[field].equals(eligibility[field]), "row alignment")
    donors = read(bundle / "clean_donors_manifest.json")
    require(eligibility.column_names[2:] == donors["suites"], "suite order")
    points = np.asarray(atlas["z_omni"].combine_chunks().values).reshape(-1, 2)
    require(
        points.shape == (160000, 2) and bool(np.isfinite(points).all()), "latent matrix"
    )
    extension = read(bundle / "extension.json")
    means = np.asarray(extension["mean"])
    scales = np.asarray(extension["scale"])
    coefficients = np.asarray(extension["coef"])
    surrogates: dict[int, str] = {}
    keys = {}
    features = atlas.drop(["z_omni"]).to_pydict()
    mask = np.column_stack([eligibility[s].to_numpy() for s in donors["suites"]])
    i = 0
    for part in sorted(bundle.glob("catalog_*.jsonl.gz")):
        with gzip.open(part, "rb") as f:
            for line in f:
                row = json.loads(line)
                k = row["repo"].lower()
                require(
                    k not in keys and all(row[c] == v[i] for c, v in features.items()),
                    "portable identity",
                )
                keys[k] = i
                require(
                    row["eligible"]
                    == [s for j, s in enumerate(donors["suites"]) if mask[i, j]],
                    "published mask",
                )
                if row["measurement_tier"] == "header_spectral_chart":
                    predicted = coefficients @ np.append(
                        (np.asarray(header_features(row)) - means) / scales, 1.0
                    )
                    require(
                        bool(np.allclose(predicted, points[i], atol=1e-10, rtol=1e-10)),
                        "header prediction",
                    )
                if row["measurement_tier"] == "nf4_parent_surrogate":
                    require(
                        "nf4" in row["quantization"] and len(row["edges"]) == 1,
                        "surrogate",
                    )
                    surrogates[i] = row["edges"][0]
                if row["measurement_tier"] == "clone_alias_exact":
                    require(
                        bool(
                            np.array_equal(
                                points[i], points[keys[row["clone_alias_of"]]]
                            )
                        ),
                        "alias coordinate",
                    )
                i += 1
    require(i == 160000, "incomplete index")
    for idx, parent in surrogates.items():
        require(
            features["measurement_tier"][keys[parent]] == "live_gpu_forward"
            and bool(np.array_equal(points[idx], points[keys[parent]])),
            "surrogate projection",
        )
    handoff = bundle / donors["coordinates"]
    require(checksum(handoff) == donors["coordinates_sha256"], "donor hash")
    with np.load(handoff, allow_pickle=False) as coords:
        require(
            set(coords.files)
            == {
                f"{k}|{chart}"
                for k, r in donors["donors"].items()
                for chart in r["vectors"]
            },
            "donor-only archive",
        )
        for k, r in donors["donors"].items():
            idx = keys[k]
            require(
                features["split"][idx] == "fit"
                and features["measurement_tier"][idx] == "live_gpu_forward"
                and features["revision"][idx] == r["revision"],
                "donor identity",
            )
            require(
                set(r["quality"])
                == {s for j, s in enumerate(donors["suites"]) if mask[idx, j]},
                "donor mask",
            )
            require(
                bool(
                    np.allclose(
                        np.mean([v["stitched"] for v in r["vectors"].values()], axis=0),
                        points[idx],
                    )
                ),
                "donor projection",
            )
            for c in r["vectors"]:
                value = coords[f"{k}|{c}"]
                require(
                    value.shape == (256 * 257 // 2 + 512,)
                    and bool(np.isfinite(value).all()),
                    "donor geometry",
                )
    print(
        f"{i} unique rows, {mask.size} eligibility cells, {len(donors['donors'])} fit donors verified"
    )


if __name__ == "__main__":
    check(ROOT)
