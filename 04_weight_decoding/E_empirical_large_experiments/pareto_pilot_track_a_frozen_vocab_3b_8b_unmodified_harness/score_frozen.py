"""Verify the current development evidence using only the standard library."""

import sys
from pathlib import Path

STUDY = Path(__file__).resolve().parent
sys.path.insert(
    0, str(STUDY.parent / "pareto_pilot_track_a_frozen_vocab_3b_8b_unmodified_harness")
)


if __name__ == "__main__":
    from reserved_replay import verify
    from reserved_screen import verify_screen

    try:
        verify_screen(STUDY)
        heldout = verify(STUDY)
        if heldout:
            from reserved_results import replay

            replay(STUDY)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        raise SystemExit(f"Verification failed. {exc}.") from exc
    print(
        "Held-out replay verified."
        if heldout
        else "Development freeze verified. Stage 2 remains sealed."
    )
