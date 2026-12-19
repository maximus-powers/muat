"""Read development identities before joining eligibility or opening any response."""

from __future__ import annotations
import json
import hashlib
from pathlib import Path
from typing import Any
import numpy as np
from safetensors.numpy import save_file

ROOT = Path("/out")
BASE = Path("/atlas/bundle")
CHARTS = (
    "causal_text_llm",
    "bidirectional_encoder",
    "vision_encoder_diffusion",
    "audio_speech",
    "vision_language_vlm",
    "ssm_recurrent",
)
EXTRA = ["Qwen/Qwen2.5-" + size + "B" for size in ("0.5", "1.5", "14")]


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path: Path, x: Any) -> None:
    path.write_text(
        json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False)
    )


def require(ok: bool) -> None:
    if not ok:
        raise ValueError("Invalid development inputs")


def main() -> None:
    import pyarrow.parquet as pq

    manifest = BASE / "manifest.json"
    require(
        digest(manifest)
        == "299f5111098bc7b9cbe4ca3898de4b8b069f32b11bf7a9011558ee9d05e2fe58"
    )
    record = json.loads(manifest.read_text())
    for name in [
        "atlas.parquet",
        "eligibility.parquet",
        "clean_donors_manifest.json",
        "panels.json",
        "functional.npz",
        "development.json.gz",
    ]:
        require(digest(BASE / name) == record["artifacts"][name])
    raw = pq.read_table(
        BASE / "atlas.parquet", filters=[("split", "in", ["fit", "val"])]
    )
    donors = json.loads((BASE / "clean_donors_manifest.json").read_text())
    suites = donors["suites"]
    eligible = pq.read_table(
        BASE / "eligibility.parquet",
        filters=[("repo", "in", list(raw["repo"].to_pylist()))],
    )
    require(
        eligible.column_names[2:] == suites
        and all(eligible[k].equals(raw[k]) for k in ("repo", "revision"))
    )
    x = raw.to_pylist()
    table = {r["repo"]: i for i, r in enumerate(x)}
    require(len(table) == 137450)
    parts = {k: {r["component"] for r in x if r["split"] == k} for k in ("fit", "val")}
    require(parts["fit"].isdisjoint(parts["val"]))
    jobs = []
    for key in [v["repo"] for v in donors["donors"].values()] + EXTRA:
        idx = table[key]
        row = x[idx]
        require(row["measurement_tier"] == "live_gpu_forward")
        pin = json.loads(
            (BASE.parent / "pins" / (key.replace("/", "__") + ".json")).read_text()
        )
        require(pin["revision"] == row["revision"] and pin["repo"] == key)
        clean = [s for s in suites if eligible[s][idx].as_py()]
        if key not in EXTRA:
            donor = donors["donors"][key.lower()]
            require(
                row["split"] == "fit"
                and row["component"] == donor["component"]
                and row["revision"] == donor["revision"]
                and set(clean) == set(donor["quality"])
            )
        jobs.append(
            dict(
                repo=key,
                revision=row["revision"],
                component=row["component"],
                chart=row["family"],
                split=row["split"],
                clean=clean,
                donor=key not in EXTRA,
                idx=idx,
            )
        )
    require(len(jobs) == 51 and len({j["component"] for j in jobs[:48]}) == 20)
    write(ROOT / "jobs.json", jobs)
    fit = np.array([r["split"] == "fit" for r in x])
    tags = np.array([CHARTS.index(r["family"]) for r in x])
    live = np.array([r["measurement_tier"] == "live_gpu_forward" for r in x])
    require(fit.sum() == 115060 and live[~fit].sum() == 23 and live[fit].sum() == 111)
    # Restrict family membership to first-party causal checkpoints.
    family = np.array(
        [r["repo"].lower().startswith(("qwen/qwen", "meta-llama/llama")) for r in x]
    ) & (tags == 0)
    rng = np.random.default_rng(49)
    sub = np.zeros(len(x), bool)
    for k in range(6):
        group = np.flatnonzero(fit & (tags == k))
        n = round(10000 * len(group) / 115060) if k < 5 else 10000 - int(sub.sum())
        sub[rng.choice(group, n, replace=False)] = True
    masks = np.stack([fit & family, fit & np.isin(tags, [0, 1, 5]), sub, fit])
    # Include observed anchors within each stratum for a defined functional loss.
    for k in range(6):
        missing = np.flatnonzero(fit & live & ~sub & (tags == k))
        replace = np.flatnonzero(sub & ~live & (tags == k))[: len(missing)]
        sub[replace] = False
        sub[missing] = True
    masks[2] = sub
    ids = [
        (
            r["repo"],
            r["revision"],
            r["component"],
            r["split"],
            r["family"],
            r["measurement_tier"],
        )
        for r in x
    ]

    def ident(mask: Any) -> str:
        return hashlib.sha256(
            json.dumps(
                [ids[i] for i in np.flatnonzero(mask)], separators=(",", ":")
            ).encode()
        ).hexdigest()

    split = dict(
        atlas=digest(manifest),
        inputs={
            k: record["artifacts"][k]
            for k in [
                "atlas.parquet",
                "eligibility.parquet",
                "functional.npz",
                "panels.json",
                "clean_donors_manifest.json",
                "development.json.gz",
            ]
        },
        fit=115060,
        validation=22390,
        reserved=22550,
        fit_components=len(parts["fit"]),
        validation_components=len(parts["val"]),
        crossings=0,
        validation_digest=ident(~fit),
        suites=suites,
        jobs=jobs,
        groups=[
            dict(
                n=int(g.sum()),
                sha256=ident(g),
                modalities=np.bincount(tags[g], minlength=6).tolist(),
                live=int(live[g].sum()),
            )
            for g in masks
        ],
        validation_counts=np.bincount(tags[~fit]).tolist(),
        live_validation=[ids[i] for i in np.flatnonzero(live & ~fit)],
    )
    write(ROOT / "splits_manifest.json", split)
    print(split["groups"], flush=True)
    write(ROOT / "identities.json", ids)
    save_file(
        dict(
            masks=masks,
            tags=tags,
            live=live,
            z=np.array([r["z_omni"] for r in x], dtype="float32"),
            size=np.log1p(np.array([r["parameters"] for r in x], dtype="float32")),
        ),
        str(ROOT / "atlas.safetensors"),
    )
    for name in ["sketches", "receipts", "results", "checkpoints"]:
        (ROOT / name).mkdir(exist_ok=True)


if __name__ == "__main__":
    main()
