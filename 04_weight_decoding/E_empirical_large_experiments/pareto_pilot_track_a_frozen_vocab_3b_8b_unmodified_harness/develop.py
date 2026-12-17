"""Screen the public panel before scheduling any model work."""

import sys
from pathlib import Path

STUDY = Path(__file__).resolve().parent
sys.path.insert(
    0, str(STUDY.parent / "pareto_pilot_track_a_frozen_vocab_3b_8b_unmodified_harness")
)


if __name__ == "__main__":
    import argparse

    from pilot.dispatch import launch

    parser = argparse.ArgumentParser(allow_abbrev=False)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--merges", action="store_true")
    options.add_argument("--freeze", action="store_true")
    options.add_argument("--calibrate-merges", action="store_true")
    options.add_argument("--verify-frontier", action="store_true")
    options.add_argument("--evaluate", nargs=2, metavar=("ARM", "TASK"))
    options.add_argument(
        "--canaries", type=Path, help="Start model work after a successful screen"
    )
    args = parser.parse_args()
    if args.calibrate_merges:
        from pilot.schedule import calibrate_missing

        calibrate_missing(STUDY)
        sys.exit(0)
    if args.verify_frontier:
        from pilot.schedule import check_sources

        check_sources(STUDY)
        sys.exit(0)
    if args.freeze:
        from pilot.freeze import freeze
        from reserved_screen import verify_screen

        verify_screen(STUDY)
        freeze(STUDY)
        sys.exit(0)
    if args.evaluate:
        from pilot.open_run import launch_score

        launch_score(STUDY, *args.evaluate)
        sys.exit(0)
    if args.merges:
        from pilot.comparisons import launch_merges

        launch_merges(STUDY)
        sys.exit(0)
    if args.canaries:
        from pilot.development import launch_models

        launch_models(STUDY, args.canaries)
        sys.exit(0)
    launch(STUDY)
