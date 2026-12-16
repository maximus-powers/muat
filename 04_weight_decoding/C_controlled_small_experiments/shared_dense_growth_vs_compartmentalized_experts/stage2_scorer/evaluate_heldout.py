"""One authorized CPU evaluation. All failures after claiming consume the attempt."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from datetime import UTC, datetime
from hashlib import sha256
import os
from pathlib import Path
import shutil
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis import Record, encode, read, report, summary
from score_frozen import (
    BINDING,
    OUTPUTS,
    RECEIPT,
    REPORT,
    RESULTS,
    ROOT,
    STUDY,
    SUMMARY,
    VECTORS,
    authorization,
    digest,
    pack,
    verify,
)

MIN_FREE = 16_106_127_360
REPO = Path("/Users/max/muat")
CLAIM = (
    REPO / ".local_agent_state" / "refinement_state" / "unseal_claims" / f"{STUDY}.lock"
)


def exclusive(path: Path, data: bytes) -> None:
    with path.open("xb") as out:
        out.write(data)
        out.flush()
        os.fsync(out.fileno())
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def execute(
    claim: Path,
    results: Path,
    start: Record,
    choices: dict[str, str],
    produce: Callable[[], Record],
) -> None:
    if any(os.path.lexists(results / name) for name in OUTPUTS):
        raise FileExistsError("Prior scoring artifacts")
    exclusive(claim, encode(start))
    data = produce()
    result = summary(data, choices)
    payloads = {
        VECTORS: pack(data),
        SUMMARY: encode(result),
        REPORT: report(result, "Held-out results"),
    }
    for name, raw in payloads.items():
        exclusive(results / name, raw)
    exclusive(
        results / RECEIPT,
        encode(
            dict(
                claim=start,
                hashes={k: sha256(v).hexdigest() for k, v in payloads.items()},
            )
        ),
    )


def preflight(expected: str, approval: str) -> Record:
    authorization(approval)
    if expected != digest(BINDING):
        raise ValueError("Unreviewed binding")
    freeze = verify()
    if (
        ROOT != REPO / "04_weight_decoding" / "C_controlled_small_experiments" / STUDY
        or read(BINDING)["claim"] != str(CLAIM)
        or CLAIM.parent.resolve() != CLAIM.parent
    ):
        raise ValueError("Wrong authoritative location")
    if shutil.disk_usage(REPO).free < MIN_FREE:
        raise OSError("15 GiB required")
    if os.path.lexists(CLAIM):
        raise FileExistsError("Attempt consumed")
    return freeze


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--claim-binding-sha256", required=True)
    parser.add_argument("--human-authorization", required=True)
    args = parser.parse_args()
    freeze = preflight(args.claim_binding_sha256, args.human_authorization)
    from measure import collect, load_models, runtime
    from tasks import development, edges, panel

    if runtime() != freeze["runtime"]:
        raise ValueError("Runtime changed")
    models = load_models()
    if (
        pack(collect(models, development()[2]))
        != (RESULTS / "validation_paired_vectors.json").read_bytes()
    ):
        raise ValueError("Validation replay changed")

    def produce() -> Record:
        held = panel(edges(2), range(28, 32), range(8), range(6, 7))
        return collect(models, held)

    start = dict(
        approval=args.human_authorization,
        binding_sha256=args.claim_binding_sha256,
        retries=0,
        utc=datetime.now(UTC).isoformat(),
    )
    execute(CLAIM, RESULTS, start, freeze["selection"], produce)


if __name__ == "__main__":
    main()
