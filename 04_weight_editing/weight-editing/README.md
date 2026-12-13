# weight-editing

Construct hard or spectral covariance projectors and measure retained covariance. See `projection.project` and `projection.leakage`.

Install with `python -m pip install -e .` from this directory. Run `python -m pytest -q tests`. Run `python ../C_controlled_small_experiments/preserved_subspace.py` for the reference condition. Pass `--config configs/preserved_subspace_threshold.json` to change only `threshold`.

## Sequential diagnostics

`WoodburyGramAccumulator(base_gram, cache_c=None)` accepts a regularized
square Gram and an optional summed key Gram from a previous batch. Pass
key columns to `update`. Use `verify_against_direct_solve(rhs)` to compare
solutions without advancing the accumulator. The maximum error is the
largest absolute discrepancy divided by the largest absolute reference entry.

`YonedaBehavioralSensor(model, tokenizer).measure()` requires an evaluation-mode
causal LM. It returns a normalized centered Gram, 64 × 4 continuation losses
in nats per UTF-8 byte, canonical margins and entropy effective rank.
`AdaptiveRefreshPolicy(threshold).should_refresh(batch, state)` consumes
pre-batch observations in order. Reuse the clean projector at batch one.
