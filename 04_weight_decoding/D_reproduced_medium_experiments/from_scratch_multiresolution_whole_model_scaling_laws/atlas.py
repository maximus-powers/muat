"""Check donor eligibility, atlas coverage and the recurrent target split."""

from __future__ import annotations

import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from weight_decoding.omnimodal_hypernetwork import (
    AtomProvenance,
    DomainScopedCleanDonorRouter,
)

from prepare import MAMBA

SUITES = (
    "gsm8k",
    "minerva_math",
    "mmlu_pro",
    "ifeval",
    "leaderboard_bbh",
    "math_500",
    "humaneval",
    "mbpp",
)


def inspect(root: Path) -> dict[str, Any]:
    manifest = json.loads((root / "manifest.json").read_bytes())["artifacts"]
    sources = {}
    for name in [
        "clean_donors_manifest.json",
        "screen.json.gz",
        *[p.name for p in sorted(root.glob("catalog_*.jsonl.gz"))],
    ]:
        sha = hashlib.sha256((root / name).read_bytes()).hexdigest()
        if manifest[name] != sha:
            raise ValueError("Atlas digest mismatch")
        sources[name] = sha
    donors = json.loads((root / "clean_donors_manifest.json").read_bytes())["donors"]
    screens = json.load(gzip.open(root / "screen.json.gz"))["evidence"]
    tiers: Counter[str] = Counter()
    splits: Counter[str] = Counter()
    candidates = {}
    selected = {}
    fit = set()
    targets = {f"state-spaces/mamba-{k}-hf": s for k, s in MAMBA.items()}
    geometry = 0
    for file in sorted(root.glob("catalog_*.jsonl.gz")):
        for line in gzip.open(file):
            r = json.loads(line)
            tiers[r["measurement_tier"]] += 1
            splits[r["split"]] += 1
            geometry += int(
                "config" in r
                or all(
                    k in r for k in ("num_hidden_layers", "hidden_size", "num_experts")
                )
            )
            name = r["repo"].lower()
            if r["split"] == "fit":
                fit.add(r["component"])
            if r["repo"] in targets:
                if r["revision"] != targets[r["repo"]] or r["split"] != "heldout":
                    raise ValueError("Recurrent target split")
                selected[r["repo"]] = dict(
                    component=r["component"], revision=r["revision"], shards=r["shards"]
                )
            if name not in donors:
                continue
            d = donors[name]
            if (
                r["split"] != "fit"
                or d["component"] != r["component"]
                or d["revision"] != r["revision"]
                or set(d["quality"]) != set(r["eligible"])
            ):
                raise ValueError(f"Donor join failed for {name}")
            permitted = sorted(set(SUITES) & set(r["eligible"]))
            direct = {s: screens[name][s] for s in permitted}
            if any(
                not row["ast_clean"]
                or not row["token_clean"]
                or row["provenance"] != "direct"
                for row in direct.values()
            ):
                raise ValueError("Missing direct screen")
            candidates[name] = dict(
                repo=r["repo"],
                revision=r["revision"],
                component=r["component"],
                chart=d["chart"],
                screens=direct,
                identity=hashlib.sha256(
                    json.dumps(
                        r["shards"], sort_keys=True, separators=(",", ":")
                    ).encode()
                ).hexdigest(),
            )
    if set(selected) != set(targets) or any(
        t["component"] in fit for t in selected.values()
    ):
        raise ValueError("Target component overlap")
    if set(candidates) != set(donors):
        raise ValueError("Missing donor")
    routes = {}
    for suite in SUITES:
        pool = [d for d in candidates.values() if suite in d["screens"]]
        if pool:
            # Assign a contiguous block to each admissible donor for a routing feasibility check.
            side = 8
            blocks = [
                AtomProvenance(
                    i * side**2 // len(pool),
                    (i + 1) * side**2 // len(pool),
                    (d["identity"],),
                    (suite,),
                    (d["component"],),
                )
                for i, d in enumerate(pool)
            ]
            router = DomainScopedCleanDonorRouter(
                side, blocks, {d["identity"]: {suite: True} for d in pool}
            )
            if set(router.donors(suite)) != {d["identity"] for d in pool}:
                raise ValueError("Router drift")
        routes[suite] = sorted(d["identity"] for d in pool)
    return dict(
        sources=sources,
        splits=dict(splits),
        tiers=dict(tiers),
        geometries=geometry,
        candidates=candidates,
        targets=selected,
        routes=routes,
    )


if __name__ == "__main__":
    report = inspect(Path("/atlas"))
    print(report["splits"], len(report["candidates"]), report["geometries"])
    Path("/out/atlas.json").write_text(
        json.dumps(report, sort_keys=True, allow_nan=False)
    )
