"""Verify the current development evidence using only the standard library."""

import sys
from pathlib import Path

STUDY = Path(__file__).resolve().parent
sys.path.insert(
    0, str(STUDY.parent / "pareto_pilot_track_a_frozen_vocab_3b_8b_unmodified_harness")
)


if __name__ == "__main__":
    from evidence import verify

    try:
        heldout = verify(STUDY)
    except (ValueError, OSError, KeyError, TypeError, IndexError, OverflowError) as exc:
        raise SystemExit(f"Verification failed. {exc}.") from exc
    print(
        "Held-out replay verified."
        if heldout
        else "Development freeze verified. Stage 2 remains sealed."
    )
