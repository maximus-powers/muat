# Behavioral refinement

A generator writes low-rank residual blocks from a target matrix of probe
responses. A shared receiver evaluates each prefix. Once a prefix is chosen,
only the receiver and those blocks are needed for inference.

Install from this directory with `python -m pip install -e .`. For example,
decode three blocks on four probes and score the frozen path on two new rows.

```python
import torch
from behavioral_refinement import (
    AnytimeResidualStream,
    BeamSearchConfig,
    DisjointSplitSpec,
    DualStateWeightRefiner,
    RefinerConfig,
    compare_beam_vs_iso_flop_greedy,
)

torch.manual_seed(7)
stream = AnytimeResidualStream(input_dim=3, stream_dim=8, output_dim=2)
refiner = DualStateWeightRefiner(RefinerConfig(8, 8, 2, depth=3))
probes, test = torch.randn(4, 3), torch.randn(2, 3)
target, labels = torch.randn(4, 2), torch.randn(2, 2)
comparison = compare_beam_vs_iso_flop_greedy(
    stream,
    refiner,
    probes,
    target,
    test,
    labels,
    DisjointSplitSpec((0, 1, 2, 3), (), (), (4, 5)),
    BeamSearchConfig(depth=3, beam_width=4),
)
predictions = stream.forward_prefixes(test, comparison.beam.search.blocks, [1, 3])
```

This example uses random untrained models. For experiments, assign stable
identities before splitting and use `build_hashed_split_spec` on raw inputs
in probe, fit, validation and test order. Select subjects, temperature,
curvature limits and depth using validation data. Keep test targets out of
decoding and selection.

## Training and controls

Each block reads with a rank by width matrix and writes with a width by rank
matrix. Paired sign flips preserve the odd tanh activation's contribution.
The atom encoder fixes each pair's sign before pooling over rank. It summarizes
successive blocks in order with a decay factor of one half.

Use `forward_step_from_state` to advance a cached probe matrix. Flattening the
panel's predicted logits gives the fingerprint dimension. For the two-by-two
history and residual comparison, keep `depth_mode="depth_indexed"` and leave
anchor context off in every cell. Set `use_anchor_context=True` for a separate
comparison with RMS-normalized probe states. Weight tying removes sinusoidal positions.
By default it also scales every gate by the residual norm and normalizes the
feedback vector. Set `scale_by_residual_norm=False` to remove position alone.

Build the parallel control with `match_parameter_count(refiner)`. Both decoders
have the same `allocated_parameter_count`. The `active_parameter_count` excludes
disabled projections and their zero-input columns in the shared combiner.

Use `rematerialized_refiner_anytime_loss` for training. Each step emits from the
probe panel and weight history, then measures the fit loss on disjoint inputs.
The default loss is mean prefix MSE. A custom loss must return a scalar.
Checkpointing retains fit, probe and weight states at each boundary and
recomputes one block at a time. Use `rollout_refiner_blocks` to collect the
same blocks for evaluation. The lower-level `rematerialized_anytime_loss`
accepts prebuilt blocks or a callable that sees the supervised stream state.

## Measurement conventions

- Candidate search uses RMS-normalized probe states as anchors. It offers a
  deterministic first proposal and optional Gaussian latent proposals. It
  ranks each step by probe MSE plus weighted forward KL between consecutive
  logit distributions. Greater width can improve a common parent's best score. Later paths can diverge.
- Generalization gaps are held-out MSE minus probe MSE along the winning path.
  Search time excludes held-out replay. The two low-rank matrix products cost
  approximately `4 * probes * width * rank` FLOPs per candidate, counting a
  multiply-add as two. The estimate excludes generation, normalization, scoring
  and replay. For B proposals and M retained paths, search evaluates
  `B * (1 + (K - 1) * M)` blocks. The greedy depth `B * K` matches this count
  for M equal to one. Compare `same_depth_greedy` and `iso_flop_greedy` at
  both budgets. Each retained path adds one `atom_updates` count per step.
  Measure end-to-end costs separately.
- The Tikhonov coefficient multiplies mean squared anchor reads. Increasing
  it suppresses directions with large uncentered second moments while
  preserving directions orthogonal to every anchor.
- For simplex targets supply positive probabilities. Arithmetic uses centered
  log probabilities. The secant curvature rule estimates a quadratic remainder
  from three equally spaced validation snapshots. It is a heuristic. Compare
  `clamp=False` and `clamp=True` on the same triple and record requested and
  effective gamma. A zero validation step caps the clamped arm at the endpoint.
  Use `verify_specialist_competence` before selecting a winner per domain.
  Fit temperature on validation logits and hard labels or soft distributions.
- Variance selection expects subject by probe by feature readings. Prefix KL
  takes two probe by class logit matrices. The kernel diagnostic uses the
  numerical SVD rank. Compression reports the first depth meeting the specified
  relative squared-error fidelity and a maximum over supplied perturbations.
  Finite perturbations do not certify a global Lipschitz bound.
