"""Bind only complete open outcomes. Never issue or consume an approval."""

from __future__ import annotations

import itertools
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from controls import locate
from metadata import check
from report import comparison
from score_frozen import (
    SCOPE,
    ZERO,
    canonical,
    digest,
    read,
    require,
    reserved_plan,
    verify,
)
from summarize import VOLUME, collect, complete, stock_sanity, winner

ROOT = Path(__file__).resolve().parent
WORKSPACE = "874af0596d15b0ca36cbbefc39328c801e3470c0aaad35bac86a80e22261dcf1"


def grid() -> list[str]:
    return [
        f"{mode}_{r}_{e}_{router}"
        for r, e, router in itertools.product(
            (256, 512), (64, 256, 1024), ("cosine", "lda", "ridge", "peer", "shuffled")
        )
        for mode in (("aligned", "raw") if router == "cosine" else ("aligned",))
    ]


def count_records(root: Path) -> dict[str, int]:
    counts = {}
    for key, paths in dict(
        approvals=["approvals", "tokens"],
        claims=["claims"],
        executions=["executions", "exports"],
        locks=["locks", "bindings"],
        commitments=["commitments"],
    ).items():
        counts[key] = sum(
            len(list((root / p).iterdir())) for p in paths if (root / p).exists()
        )
    return counts


def custody_state() -> dict[str, int]:
    counts = count_records(VOLUME.parent / "v2")
    require(counts == ZERO, "Production custody is not empty")
    return counts


def validate_inventory(name: str) -> dict[str, Any]:
    path = locate(0) if name in ("stock", "stock_32") else VOLUME / "models" / name
    check(path, locate(0))
    entry = read(VOLUME / "inventory" / (name + ".json"))
    require(
        set(entry["files"])
        == {
            str(f.relative_to(path))
            for f in path.rglob("*")
            if f.is_file() and ".cache" not in f.parts
        },
        "Unexpected checkpoint files",
    )
    for key in ("config.json", "generation_config.json"):
        require(
            entry["files"][key] == digest(path / key), "Serialized metadata changed"
        )
    audit = read(VOLUME / "recheck" / (name + ".json"))
    require(
        audit["inventory_sha256"] == digest(VOLUME / "inventory" / (name + ".json"))
        and len(entry["files"]) == audit["files"]
        and sum((path / f).stat().st_size for f in entry["files"]) == audit["bytes"],
        "Independent file audit mismatch",
    )
    return dict(entry, rechecked=audit)


def selected(results: dict[str, Any], trajectories: dict[str, Any]) -> list[str]:
    candidates = [
        n for n in results if n.startswith("aligned_") and "_shuffled_" not in n
    ]
    lead = winner(results, candidates)
    _, r, e, k, *steps = lead.split("_")
    names = ["stock", "mergekit", "static", lead, "full_width"]
    for family in grid():
        mode, width, count, router = family.split("_")
        if width == r and count == e:
            names.extend(family + "_" + str(i) for i in (1, 4, 8))
            names.append(trajectories[family]["selected"])
    return list(dict.fromkeys(names))


def write_binding(manifest: dict[str, Any]) -> None:
    (ROOT / "dev_freeze_manifest.json").write_bytes(canonical(manifest))
    files = {f.name: digest(f) for f in ROOT.glob("*.py")}
    files.update(
        {
            k: digest(ROOT / k)
            for k in (
                "panels.json",
                "panels_v1.json",
                "sources.json",
                "eligibility.json",
                "packages.json",
                "PROTOCOL.md",
                "RESULTS.md",
                "smoke_receipt.json",
                "comparison.md",
            )
        }
    )
    manifest_hash = digest(ROOT / "dev_freeze_manifest.json")
    binding = dict(manifest=manifest_hash, files=files, scope=SCOPE)
    (ROOT / "scorer_binding.json").write_bytes(canonical(binding))
    checks = {
        **files,
        "dev_freeze_manifest.json": manifest_hash,
        "scorer_binding.json": digest(ROOT / "scorer_binding.json"),
    }
    (ROOT / "SHA256SUMS").write_text(
        "".join(f"{v}  {k}\n" for k, v in sorted(checks.items()))
    )
    verify(ROOT)


def freeze() -> None:
    require(digest(ROOT / "packages.json") == WORKSPACE, "Unexpected package revision")
    # The volume records the original development run. Only the bound study
    # receipt supplies confirmation indices to the evaluation workers.
    receipt = read(ROOT / "panels.json")
    original = read(VOLUME / "data/panels.json")
    require(
        receipt["panels"]["open"] == original["panels"]["open"]
        and receipt["canaries"] == original["canaries"]
        and receipt["bank_sha256"] == original["bank_sha256"]
        and receipt["canaries_sha256"] == digest(VOLUME / "data/canaries.json"),
        "Development panel drift",
    )
    require(
        read(ROOT / "sources.json") == read(VOLUME / "sources.json"), "Source drift"
    )
    eligibility = {f.stem: read(f) for f in (VOLUME / "eligibility").glob("*.json")}
    require(eligibility == read(ROOT / "eligibility.json"), "Eligibility drift")
    require(
        all(v["claims"] == 0 for v in eligibility.values()),
        "Unexpected eligibility claim",
    )
    admitted = {
        k
        for k, v in eligibility.items()
        if k != "0" and not any(item["quarantine"] for item in v["screen"].values())
    }
    require(
        admitted == {str(i) for i in range(2, 23) if i != 17}
        and any(item["quarantine"] for item in eligibility["17"]["screen"].values()),
        "Donor admission changed",
    )
    require(
        digest(VOLUME / "data/banks.json") == receipt["bank_sha256"],
        "Changed calibration data",
    )
    panels = receipt["panels"]["open"]
    expected = {"stock", "stock_32", "mergekit", "static", "full_width"} | {
        f"{name}_{k}" for name in grid() for k in (1, 4, 8)
    }
    trajectories = {
        family: read(VOLUME / "adaptive" / (family + ".json")) for family in grid()
    }
    for family, record in trajectories.items():
        require(
            "selected" in record and "pending" not in record,
            "Unfinished adaptive trajectory",
        )
        expected.add(record["selected"])
    names = set(complete())
    inventory = {
        f.name.removesuffix(".json")
        for f in (VOLUME / "inventory").glob("*.json")
        if not f.name.endswith(".fit.json")
    }
    require(expected <= names and names == inventory, "Incomplete factorial or scoring")
    ordered = sorted(names)
    with ThreadPoolExecutor(max_workers=12) as workers:
        results = dict(
            zip(
                ordered, workers.map(lambda n: collect(n, panels), ordered), strict=True
            )
        )
        checks = dict(
            zip(ordered, workers.map(validate_inventory, ordered), strict=True)
        )
    require(
        checks["stock"]["files"] == checks["stock_32"]["files"],
        "Different weights for the runtime check",
    )
    finalists = selected(results, trajectories)
    manifest = dict(
        scope=SCOPE,
        synthetic=False,
        workspace=WORKSPACE,
        custody=custody_state(),
        reserved=reserved_plan(ROOT),
        checkpoints=checks,
        results=results,
        stock_standardized_differences=stock_sanity(results["stock"]),
        adaptive=trajectories,
        finalists=finalists,
        primary=finalists[3],
        selection="Maximize equal-suite mean, then minimize prose PPL, resident bytes, and name.",
        hypotheses=[
            "The selected aligned circuit improves equal-suite accuracy over stock.",
            "The selected aligned circuit improves over both static addition and mergekit.",
            "At fixed geometry, each alternative gate improves over cosine at one sweep.",
            "Adaptive selection improves over each fixed sweep at matched geometry.",
        ],
        data_sha256={
            p.name: digest(p) for p in sorted((VOLUME / "data").glob("*.json"))
        },
        revisions=[
            "d9fde20c0d6c20bc2434e012f2e38ad781b2e2c8",
            "87afdc9d61e777f130141ff17dd1f93e37852e1b",
        ],
    )
    (ROOT / "comparison.md").write_text(comparison(manifest))
    write_binding(manifest)
    print(len(names), finalists, json.dumps(manifest["custody"]))


if __name__ == "__main__":
    freeze()
