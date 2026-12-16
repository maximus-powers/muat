"""Run only from the worker that has committed the exclusive lock."""

import os
from pathlib import Path

from freeze import preflight
from score_frozen import BINDING, RESULTS, digest, outputs, verify


def main() -> None:
    m = verify()
    if os.environ.get("CONFIRM_ACTION") == "preflight":
        preflight(Path.cwd(), m)
        return
    from benchmark import require_claim

    info = require_claim()
    if info["binding"] != digest(BINDING):
        raise ValueError("binding drift")
    from controls import combine, controls
    from sensitivity import sensitivity
    from teachers import fit, setup
    from validation import run

    tk, cfg, we = setup(135)
    record = fit(135, "D", 919, tk, cfg, we, confirmed=True)
    rows = [row for i in range(3) for row in run(135, i, tk, cfg, we, confirmed=True)]
    adjusted = sensitivity(tk, cfg, we, m["penalty"], confirmed=True)
    extra = combine(
        [controls(tk, cfg, we, k, True) for k in ("graph", "A", "B", "C", "D")]
    )
    for name, text in outputs(
        {
            **info,
            "grid": rows,
            "teacher": record,
            "adjusted": adjusted,
            "controls": extra,
        },
        m,
    ).items():
        with (RESULTS / name).open("x") as f:
            f.write(text)


if __name__ == "__main__":
    main()
