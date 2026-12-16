"""Build the development inventory after training in an isolated study directory."""

import json
import platform
from importlib.metadata import version
from statistics import fmean
from typing import Any

from common import RESULTS, ROOT, STATE, save, sha
from score_frozen import (
    BINDING,
    MANIFEST,
    SCORER,
    binding,
    interval,
    inventory,
    summarize,
)


def paired(a: list[float], b: list[float]) -> dict[str, Any]:
    delta = [x - y for x, y in zip(a, b, strict=True)]
    return {"mean": fmean(delta), "interval": interval(delta), "values": delta}


def main() -> None:
    if any(RESULTS.glob("heldout_*")):
        raise FileExistsError("Scored study")
    rows = json.loads((RESULTS / "validation.json").read_text())
    plan = json.loads((ROOT / "protocol.json").read_text())
    bridge = json.loads((RESULTS / "bridge.json").read_text())
    winner = min(plan["order"], key=lambda k: fmean(rows[k]["kl"]))
    trunk = rows[winner].get("trunk", winner)
    checkpoints = {p.name: sha(p) for p in sorted(STATE.glob("*.pt"))}
    teachers = json.loads((RESULTS / "teachers.json").read_text())
    if len(checkpoints) != 90 or any(
        checkpoints[k] != v["digest"] for k, v in teachers.items()
    ):
        raise ValueError("Development checkpoint drift")
    manifest = {
        "study": ROOT.name,
        "stage2": "sealed",
        "claim_count": 0,
        "heldout_teachers": 0,
        "source_revision": "e82f4ed3ad5cfee327adef02522a726a0dc19528",
        "runtime": {
            "python": platform.python_version(),
            **{
                k: version(k)
                for k in (
                    "torch",
                    "scipy",
                    "numpy",
                    "weight-decoding",
                    "behavioral-algebra",
                    "behavioral-fingerprinting",
                    "modal",
                )
            },
        },
        "volume": "muat-refinement-vol",
        "state": str(STATE),
        "checkpoints": checkpoints,
        "sharding": sha(
            ROOT.parents[1]
            / "weight-decoding/src/weight_decoding/rematerialized_sharding.py"
        ),
        "winner": winner,
        "trunk": trunk,
        "validation": {k: summarize(v) for k, v in rows.items()},
        "fresh_minus_probe": paired(
            bridge["fresh"]["paired"], bridge["probe"]["paired"]
        ),
        "polish_minus_trunk": paired(
            rows["HybridTrunk-AnalyticReadout"]["kl"],
            rows[rows["HybridTrunk-AnalyticReadout"]["trunk"]]["kl"],
        ),
        "lexical_minus_frozen": paired(
            rows["PerceiverLexical"]["kl"], rows["PerceiverChunkedHypernet"]["kl"]
        ),
        "records": {
            p.name: sha(p) for p in sorted(RESULTS.glob("*.json")) if p != MANIFEST
        },
        "protocol": sha(ROOT / "protocol.json"),
    }
    save(MANIFEST, manifest)
    (ROOT / "SHA256SUMS").write_text(inventory(False))
    save(BINDING, binding())
    (SCORER / "SHA256SUMS_STAGE2").write_text(inventory(True))


if __name__ == "__main__":
    main()
