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
This 64-item raw observation is a companion diagnostic only.

Install the `yoneda` extra with the matching behavioral-fingerprinting
0.2.0 package. `YonedaSharedTrunkSensor(path, panel_ids).measure(model, tok)`
loads the frozen encoder and builds dual-channel tokens on the active
Rosetta panel. `AdaptiveRefreshPolicy(threshold).should_refresh(batch, state)`
uses only the Euclidean distance between shared codes. The clean first
batch and each triggered build reset the reference.

The study's `KeySketch` verifies `WoodburyGramAccumulator` on a 64-coordinate
block of the first edited layer (GPT-2 XL layer 13). This diagnostic does
not establish parity of the full projected solver.

## Repetition and stopping

Use `weight_editing.aha` to detect sustained copying, compare rewind points, count matched retries and construct a rank-one patch. The [AHA experiment](../D_reproduced_medium_experiments/aha/) uses the upstream solver and tests the patch on a separate writing set.
