"""Collect a new open stock or edit run without changing the frozen results."""

import sys
from importlib import import_module
from pathlib import Path

if __name__ == "__main__":
    study = Path(__file__).resolve().parent
    shared = (
        study.parents[2]
        / "03_behavioral_algebra/E_empirical_large_experiments/cross_family_llm_synthesis"
    )
    sys.path[:0] = [str(study), str(shared)]
    import_module("runner").dispatch(study, held=False)
