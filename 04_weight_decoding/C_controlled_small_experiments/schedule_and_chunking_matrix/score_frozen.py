"""Verify the pinned analysis only. Stage one cannot open a scoring session."""

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "schedule_and_chunking_matrix"

from .protocol import verify


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", required=True, metavar="EXPECTED_SHA256")
    args = parser.parse_args()
    verify(args.verify)
    print(
        "Freeze, source, eight panels and validation replay verified. Scoring sealed."
    )


if __name__ == "__main__":
    main()
