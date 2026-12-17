"""Bind the rescreened comparison to a verified read-only preflight."""

from __future__ import annotations

import json
from importlib import import_module
from pathlib import Path

from score_frozen import (
    BINDING,
    KEY,
    MANIFEST,
    ROOT,
    Row,
    arc_floor,
    check_code,
    check_panels,
    packages,
    read,
    require,
    runtime_hashes,
    sha,
    validate,
    verify,
)
from stage2_cli import COMMON, configure


def write(path: Path, row: Row) -> None:
    path.write_text(json.dumps(row, sort_keys=True, indent=2, allow_nan=False) + "\n")


def freeze(counts: dict[str, int]) -> None:
    require(
        counts == {"claims": 0, "locks": 0, "outputs": 0}
        and not list((ROOT / "results").glob("heldout*")),
        "Unclean custody",
    )
    spec = read(ROOT / "splits.json")
    dev = read(ROOT / "results/development.json")
    check_panels(spec)
    validate(dev["arms"], "open")
    check_code(dev)
    import_module("freeze").verify_transfer(dev, spec)
    paths = sorted(
        [
            *ROOT.glob("*.py"),
            *ROOT.glob("*.json"),
            ROOT / "README.md",
            ROOT / "protocol.md",
            ROOT / "results/compute.json",
            ROOT / "results/transfer.json",
            ROOT / "results/development.json",
        ]
    )
    write(
        MANIFEST,
        {
            "key": KEY,
            "preflight": counts,
            "files": {str(p.relative_to(ROOT)): sha(p) for p in paths},
            "runtime": runtime_hashes(COMMON, packages(ROOT.parents[2])),
            "checkpoints": dev["checkpoints"],
            "model_call": dev["export"]["source_call"],
            "model": spec["model"],
            "revision": spec["revision"],
            "open_screen": spec["open_screen"],
            "screen": spec["screen"],
            **{
                k: spec[k]
                for k in ("encoder", "encoder_revision", "open_minilm", "minilm")
            },
            "arc_floor": arc_floor(dev["arms"]["stock"]["scores"]),
        },
    )
    write(
        BINDING,
        {
            "key": KEY,
            "manifest": sha(MANIFEST),
            "retries": 0,
            "max_containers": 1,
            "single_use_containers": True,
        },
    )
    verify()
    checksums = "".join(
        f"{sha(p)}  {p.relative_to(ROOT)}\n"
        for p in sorted([*paths, BINDING, MANIFEST])
    )
    for filename in ("SHA256SUMS", "SHA256SUMS.txt"):
        (ROOT / filename).write_text(checksums)
    print(sha(MANIFEST), sha(BINDING))


def custody_counts() -> dict[str, int]:
    """List remote state without creating a directory or reserving the key."""
    import modal
    from custody import ledger
    from runtime import STATE, VOL

    store = ledger()
    try:
        paths = VOL.listdir(str(STATE.relative_to("/vol")), recursive=True)
    except modal.exception.NotFoundError:
        paths = []
    return {
        "claims": int(store.contains(KEY)),
        "locks": int(any(Path(p.path).name == "lock.json" for p in paths)),
        "outputs": int(store.contains(KEY + ":commitment"))
        + int(any("outputs" in Path(p.path).parts for p in paths)),
    }


if __name__ == "__main__":
    configure()
    freeze(custody_counts())
