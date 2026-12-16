"""Stage 1 entry point. Only the three declared development seeds are accepted."""

import sys

from teachers import SEEDS, fit, setup


def main(job: str) -> None:
    mode, size, key = job.split("-")
    scale = int(size)
    if mode == "teacher":
        seed = SEEDS[key]
        fit(scale, key, seed, *setup(scale))
    elif mode == "cache":
        from observations import build

        build(scale, *setup(scale))
    elif mode == "grid":
        from validation import run

        run(scale, int(key), *setup(scale))
    elif mode == "penalty" and scale == 135:
        from sensitivity import sensitivity

        sensitivity(*setup(scale), float(key))
    elif mode == "control" and scale == 135 and key in ("graph", "A", "B", "C"):
        from controls import controls

        controls(*setup(scale), key)
    else:
        raise ValueError(job)


if __name__ == "__main__":
    main(sys.argv[1])
