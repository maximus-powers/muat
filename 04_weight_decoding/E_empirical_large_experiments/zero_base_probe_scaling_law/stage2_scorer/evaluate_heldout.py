"""Single-use confirmation. The sealed data path exists only inside main."""

import argparse
import json
import os
from pathlib import Path
from typing import Any

from corpus import BUDGETS, MODES, V
from law import CLOSED, quality
from score_frozen import BINDING, MANIFEST, ROOT, STATE, digest, verify


def preflight(
    approval: str, approved_binding: str, expected: str, claim: Path, receipt: Path
) -> None:
    if not approval.strip() or approved_binding != expected:
        raise ValueError("authorization mismatch")
    if claim.exists() or receipt.exists():
        raise FileExistsError("consumed")


def consume(path: Path, info: dict[str, str]) -> None:
    with path.open("x") as f:
        json.dump(info, f, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())


def contrasts(
    rows: list[dict[str, Any]], forecast: list[dict[str, Any]]
) -> dict[str, float]:
    def key(d: dict[str, Any]) -> tuple[str, int, int]:
        return d["mode"], d["probes"], d["rank"]

    kept = [d for d in rows if d["method"] == CLOSED]
    grid = {key(d): d for d in kept}
    if len(kept) != len(grid):
        raise ValueError("duplicate observation")
    if len(grid) != len(forecast) or set(grid) != {key(d) for d in forecast}:
        raise ValueError("forecast mismatch")
    out = quality([grid[key(d)] for d in forecast], [d["point"] for d in forecast])
    out["active_minus_scalar"] = (
        grid[MODES[2], 65536, V]["kl"] - grid[MODES[0], 65536, V]["kl"]
    )
    out["interval_coverage"] = sum(
        d["interval"][0] <= grid[key(d)]["kl"] <= d["interval"][1] for d in forecast
    ) / len(grid)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--approval-reference", required=True)
    parser.add_argument("--approved-binding-sha256", required=True)
    args = parser.parse_args()
    verify()
    import torch

    if torch.cuda.get_device_name() != "NVIDIA L40S" or not STATE.is_dir():
        raise RuntimeError("check GPU and mounted study state")
    if (STATE / "confirmation").exists() or (
        ROOT / "results/confirmation.json"
    ).exists():
        raise FileExistsError("prior attempt")
    claim = STATE / "stage2.claim"
    receipt = ROOT / "results/unseal_start_receipt.json"
    preflight(
        args.approval_reference,
        args.approved_binding_sha256,
        digest(BINDING),
        claim,
        receipt,
    )
    info = {
        "approval": args.approval_reference,
        "binding": digest(BINDING),
        "freeze": digest(MANIFEST),
        "scorer": digest(Path(__file__)),
    }
    consume(claim, info)
    consume(receipt, info)
    from corpus import build
    from run import sweep
    from teacher import inputs, write

    train, gate, probe, val = inputs()
    seen = {bytes(row) for b in (train, gate, probe, val) for row in b.x.tolist()}
    q = build(4, 4096, seen)
    folder = STATE / "confirmation"
    folder.mkdir()
    report = sweep(
        72, (704, 12), (train, gate, probe, q), folder, BUDGETS[1:], extra=val.x
    )
    forecast = json.loads(MANIFEST.read_text())["law"]["prediction_curve"]
    report["contrasts"] = contrasts(report["rows"], forecast)
    write(ROOT / "results/confirmation.json", report)


if __name__ == "__main__":
    main()
