"""Resume the modern development panel from pinned captures and merge receipts."""

import argparse
import sys
from pathlib import Path

STUDY = Path(__file__).resolve().parent
sys.path.insert(
    1, str(STUDY.parent / "pareto_pilot_track_a_frozen_vocab_3b_8b_unmodified_harness")
)


def main() -> None:
    from admission import DONORS, OPEN_FLOORS, REUSE
    from collect import collect, freeze, inventory, require_stock
    from evidence import partition

    parser = argparse.ArgumentParser(allow_abbrev=False)
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument("--frontier", action="store_true")
    options.add_argument(
        "--prepare",
        nargs="+",
        choices=sorted(set(DONORS) - {"3B", "1.5B", "1.5B/same_size_champion"}),
    )
    options.add_argument("--evaluate", nargs=2, metavar=("ARM", "TASK"))
    options.add_argument(
        "--group", choices=["lm_eval", "lighteval", "code", "livecodebench"]
    )
    parser.add_argument(
        "--arms", nargs="+", choices=sorted(set(DONORS) - {"1.5B", "3B"} - REUSE.keys())
    )
    options.add_argument("--freeze", action="store_true")
    options.add_argument("--inventory", action="store_true")
    parser.add_argument("--limit", type=int, choices=range(1, 9), default=1)
    args = parser.parse_args()
    partition(STUDY)
    if args.arms and not args.group:
        parser.error("--arms requires --group")
    if args.group:
        import evalplus_open
        import groups
        import live_open

        data = collect(STUDY)
        require_stock(data)
        arms = args.arms or [
            k for k in data["checkpoints"] if k not in ("1.5B", "3B") and k not in REUSE
        ]
        if (
            not arms
            or len(arms) != len(set(arms))
            or set(arms) - data["checkpoints"].keys()
        ):
            parser.error("Choose distinct, prepared checkpoints")
        if args.group == "code":
            evalplus_open.launch(
                STUDY, arms, list(evalplus_open.OPEN), data["checkpoints"], args.limit
            )
        elif args.group == "livecodebench":
            live_open.launch(
                STUDY,
                [a for a in arms if args.group not in data["open"][a]],
                data["checkpoints"],
                args.limit,
            )
        else:
            groups.launch(STUDY, args.group, arms, args.limit, data)
    elif args.inventory:
        inventory(STUDY)
    elif args.freeze:
        freeze(STUDY)
    elif args.frontier:
        import frontier_traces

        frontier_traces.launch()
    elif args.prepare:
        import candidates

        candidates.launch(STUDY, args.prepare, args.limit)
    else:
        import evalplus_open
        import live_open
        import open_panel

        arm, task = args.evaluate
        if arm not in DONORS or task not in OPEN_FLOORS or arm == "3B" or arm in REUSE:
            parser.error("Select a local arm and a registered task")
        data = collect(STUDY)
        if arm != "1.5B":
            require_stock(data)
        if not data["eligibility"][arm][task] or arm not in data["checkpoints"]:
            parser.error("Excluded cell or missing checkpoint")
        if task in data["open"][arm]:
            parser.error("Already measured")
        if task == "livecodebench":
            live_open.launch(STUDY, [arm], data["checkpoints"])
        elif task in evalplus_open.OPEN:
            evalplus_open.launch(STUDY, [arm], [task], data["checkpoints"])
        else:
            open_panel.launch(STUDY, [arm], [task], args.limit)


if __name__ == "__main__":
    main()
