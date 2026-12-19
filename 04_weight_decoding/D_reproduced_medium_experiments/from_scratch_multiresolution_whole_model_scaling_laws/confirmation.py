"""Custody facts only. This incomplete experiment has no production runner."""

from __future__ import annotations

from typing import Any

APPROVER = "human:88988207-ed6b-428e-923a-8d3985c20ef1:from_scratch_multiresolution_whole_model_scaling_laws_stage2"
REFEREE = "muat-study51-independent-audit:/referee.json"
PRODUCTION = "muat-study51-stage2-prod-vol"
COUNTERS = ("claims", "dispatches", "reads", "evaluations", "exports")


def custody() -> dict[str, Any]:
    return dict(
        approver=APPROVER,
        referee=REFEREE,
        production=PRODUCTION,
        counts=dict.fromkeys(COUNTERS, 0),
        workers=[12, 20],
        single_use=True,
        enabled=False,
    )


def verify(manifest: dict[str, Any]) -> None:
    if manifest["stage2"] != custody() or manifest["production_items"] != []:
        raise ValueError("Production access or custody change")
    for ids in manifest["open"].values():
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("Duplicate or empty development split")


if __name__ == "__main__":
    raise SystemExit("Disabled. Incomplete development evidence. No production access.")
