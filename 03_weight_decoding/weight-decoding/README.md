# weight-decoding

Fit a weighted ridge map, condition a weight autoencoder, or evaluate low-rank adapter reconstruction errors. See `regression.ridge_dual`, `conditioning.condition` and `adapter_losses.effective_update_mse_lowrank`.

Install with `python -m pip install -e .` from this directory. Run `python -m pytest -q tests`. Run `python ../C_controlled_small_experiments/adapter_reconstruction.py` for the reference condition. Pass `--config configs/adapter_reconstruction_rank.json` to change only `rank`.
