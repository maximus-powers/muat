# Behavioral refinement

A generator writes low-rank residual blocks from a target matrix of probe
responses. A shared receiver evaluates each prefix. Once a prefix is chosen,
only the receiver and those blocks are needed for inference.

Install from this directory with `python -m pip install -e .`. For example,
decode three blocks on four probes and score the frozen path on two new rows.

```python
import torch
from behavioral_refinement import (
    AnytimeResidualStream, BeamSearchConfig, DisjointSplitSpec,
    DualStateWeightRefiner, RefinerConfig, compare_beam_vs_iso_flop_greedy,
)

torch.manual_seed(7)
stream = AnytimeResidualStream(input_dim=3, stream_dim=8, output_dim=2)
refiner = DualStateWeightRefiner(RefinerConfig(8, 8, 2, depth=3))
probes, test = torch.randn(4, 3), torch.randn(2, 3)
target, labels = torch.randn(4, 2), torch.randn(2, 2)
comparison = compare_beam_vs_iso_flop_greedy(
    stream, refiner, probes, target, test, labels,
    DisjointSplitSpec((0, 1, 2, 3), (), (), (4, 5)),
    BeamSearchConfig(depth=3, beam_width=4),
)
predictions = stream.forward_prefixes(test, comparison.beam.search.blocks, [1, 3])
```

This example uses random untrained models. For experiments, assign stable
identities before splitting and supply content hashes in probe, fit, validation
and test order. Select subjects, temperature, curvature limits and depth using
validation data. Keep test targets out of decoding and selection.

## Training and controls

Each block reads with a rank by width matrix and writes with a width by rank
matrix. Paired sign flips preserve the odd tanh activation's contribution.
The atom encoder fixes each pair's sign before pooling over rank. It summarizes
successive blocks in order with a decay factor of one half.

Use `forward_step_from_state` to advance a cached probe matrix. Flattening the
panel's predicted logits gives the fingerprint dimension. The four masks share
the same parameters. Only dual conditioning adds anchor context. Depth-indexed
generation uses sinusoidal positions. Weight tying removes position and uses
the residual norm as a gate multiplier for every mask. For a strict open-loop
ablation use depth-indexed generation. The parallel control uses fixed target
and position features and learns all projections. Build it with
`match_parameter_count(refiner)`.

`rematerialized_anytime_loss` averages prefix MSE on fit rows. Pass precomputed
blocks or a pure function of the zero-based step and boundary state with an
explicit depth. Only the callable recomputes weight generation. Keep conditioning
on probes alone. Checkpointing recomputes one step's internal activations at a
time and retains one boundary per depth. Use `gradient_parity_error` with a
deterministic loss accepting a checkpoint flag.

## Measurement conventions

- Candidate search uses all probes as anchors, a deterministic first proposal
  and optional Gaussian latent proposals. It ranks each step by probe MSE plus
  weighted forward KL between consecutive logit distributions. Greater width
  can improve a common parent's best score. Later paths can diverge.
- Generalization gaps are held-out MSE minus probe MSE along the winning path.
  Search time excludes held-out replay. The two low-rank matrix products cost
  approximately `4 * probes * width * rank` FLOPs per candidate, counting a
  multiply-add as two. The estimate excludes generation, normalization, scoring
  and replay. For B proposals and M retained paths, search evaluates
  `B * (1 + (K - 1) * M)` blocks. The greedy depth `B * K` matches this count
  for M equal to one. Measure end-to-end costs separately.
- The Tikhonov coefficient multiplies mean squared anchor reads. Increasing
  it suppresses directions with large uncentered second moments while
  preserving directions orthogonal to every anchor.
- For simplex targets supply positive probabilities. Arithmetic uses centered
  log probabilities. The secant curvature rule estimates a quadratic remainder
  from three equally spaced validation snapshots. It is a heuristic. Fit
  temperature on validation logits and hard labels or soft distributions.
- Variance selection expects subject by probe by feature readings. Prefix KL
  takes two probe by class logit matrices. The kernel diagnostic uses the
  numerical SVD rank. Compression reports the first depth meeting the specified
  relative squared-error fidelity and a maximum over supplied perturbations.
  Finite perturbations do not certify a global Lipschitz bound.
