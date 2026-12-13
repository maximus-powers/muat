# weight-editing

Construct hard or spectral covariance projectors and measure retained covariance. See `projection.project` and `projection.leakage`.

Install with `python -m pip install -e .` from this directory. Run `python -m pytest -q tests`. Run `python ../C_controlled_small_experiments/preserved_subspace.py` for the reference condition. Pass `--config configs/preserved_subspace_threshold.json` to change only `threshold`.
