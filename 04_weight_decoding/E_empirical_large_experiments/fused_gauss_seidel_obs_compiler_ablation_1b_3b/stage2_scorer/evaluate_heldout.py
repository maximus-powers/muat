"""Default to the unprivileged read-only CPU check."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any


def main() -> None:
    import modal
    from cloud import IMAGE, RO, VOL
    from runtime import canonical, digest
    from score_frozen import (
        BIND,
        EXPORT,
        RESULTS,
        authorization,
        replay,
        require,
        verify,
    )

    cpu = modal.App("muat-fused-compiler-preflight")
    score = modal.App("muat-fused-compiler-heldout")

    @cpu.function(
        image=IMAGE,
        volumes={"/vol": RO},
        serialized=True,
        timeout=900,
        memory=16384,
        cpu=4,
        retries=0,
        single_use_containers=True,
    )
    def check(expected: str) -> dict[str, Any]:
        from worker import preflight

        RO.reload()
        return preflight(expected)

    @score.function(
        image=IMAGE,
        volumes={"/vol": VOL},
        serialized=True,
        gpu="L4",
        timeout=1800,
        memory=16384,
        retries=0,
        single_use_containers=True,
    )
    def evaluate(expected: str, human: str) -> str:
        from worker import evaluate as run

        VOL.reload()
        return run(VOL, expected, human)

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=("preflight", "score"), default="preflight", nargs="?"
    )
    parser.add_argument("--binding")
    parser.add_argument("--authorization")
    args = parser.parse_args()
    verify()
    expected = digest(BIND)
    if args.action == "preflight":
        with modal.enable_output(), cpu.run():
            response = check.remote(expected)
        print(canonical(response))
        (RESULTS / "preflight.json").write_text(canonical(response))
    else:
        require(
            args.binding == expected and bool(args.authorization),
            "Human authorization and reviewed binding required",
        )
        authorization(args.authorization)
        dest = RESULTS / EXPORT
        require(not dest.exists(), "Export exists")
        with score.run():
            raw = evaluate.remote(expected, args.authorization)
        with dest.open("x") as f:
            f.write(raw)
        replay(dest)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    main()
