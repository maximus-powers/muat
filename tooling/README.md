# Internal research tooling

Dataset generation, the experiment harness and shared evaluation metrics live here. Historical imports through `model_zoo` resolve to these sources. The three standalone distributions package only their own `src/` directories.

Use `pnpm zoo` at the repository root to invoke the existing model-zoo CLI.

[Check a proposed probe panel](metrics/README.md) against measurement uncertainty, a uniform error tolerance and a bound on sensitivity before training.
