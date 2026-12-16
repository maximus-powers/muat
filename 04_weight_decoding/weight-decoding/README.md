# weight-decoding

Fit a weighted ridge map, condition a weight autoencoder, or evaluate low-rank
adapter reconstruction errors. See `regression.ridge_dual`,
`conditioning.condition` and `adapter_losses.effective_update_mse_lowrank`.

Follow the [workspace install instructions](../../AGENTS.md). Run
`python -m pytest -q tests`. Run
`python ../C_controlled_small_experiments/adapter_reconstruction.py` for the
reference condition. Pass `--config configs/adapter_reconstruction_rank.json`
to change only `rank`.

## Full-weight decoding

Use `build_stratified_cifar_probe_bank` with a CIFAR training dataset and a
deterministic tensor transform. It returns images, labels and a SHA-256
digest over indices, labels and image values. Fit
`TrainOnlyBehavioralCodeProjector` once on training-network logits shaped
`[subjects, probes, classes]`. Call `transform` on each later fold with the
same probe order. The projector standardizes features using training statistics,
retains observed singular directions and pads unused coordinates with zeros.
Class confidence averages winning probabilities by predicted class, with zero
for a class the subject never predicts.
Each nonzero code has a target RMS of 0.25.

`differentiable_tokens_to_params` inverts normalized SANE tokens using the
reference state layout and training layer statistics.
`functional_kl_distillation_loss` evaluates complete classifiers with dropout
disabled. `classifier_head_functional_kl_loss` evaluates decoded classifier rows
on cached penultimate features. Both average temperature-scaled KL over
subjects and images.

Pass **unconditioned** training anchors and their corresponding codes to
`conditioned_sample_models` with the upstream joint sampler. For direct
evaluation use `reconstruct_subject_weights` with an encoded subject dataset.

The [CNN](configs/sane_v02_functional_cnn.json) and
[ResNet](configs/sane_v02_functional_resnet.json) settings drive the
[SANE comparison](../D_reproduced_medium_experiments/sane/README.md).
Its preflight runs the integration test against the pinned CNN3 and tokenizer.

## Behavioral conditioning

With a frozen causal language model in evaluation mode, call
`extract_behavioral_probe_features(model, tokenizer, descriptions)` and
`extract_matched_passive_features` with identical arguments. Both return a
feature matrix and the same ordered sequence lengths. The passive control
uses neutral suffixes on the same forward schedule. Each batch contains
up to eight pairs by default. The active representation concatenates
four suffix blocks, each with three normalized hidden-state differences
and a 64-value next-token distribution summary. Use
`probe_mode="v02_lastlayer"` for a final-layer-only suffix representation.

For support conditioning, call `clip_condition` with all tokenizers and a
held-out `(stem, answer)` pair. Supply the returned description and support
fields to both extractors via `descriptions` and `support_examples`. Use
`conditioning_text` to give the text encoder the same clipped span. The
active representation appends a final answer contrast, mean log-probability
gain and the 10th, 50th and 90th percentiles of token NLL reduction.

Fit `SubspaceConsistentProjector.fit_train_only(train_features)` once, then
apply the frozen module to all splits. It masks dead coordinates, dampens
low-variance axes and returns exact zeros beyond the retained rank. With
centered data, 1,024 retained axes require at least 1,025 independent rows.

The [description](configs/t2l_sft_v03_descriptions.json) and
[support](configs/t2l_sft_v03_support.json) recipes differ only in regime.

## Coupled decoding (0.3.0)

Use an evaluation-mode student with identical initial choice rows (for example,
a zero-initialized classifier). Give the encoder logits in fixed probe order.

```python
encoder = YonedaBehavioralProbeEncoder(len(probes))
decoder = CoupledOperatorDecoder(student, head_name="fc")
loss = coupled_layerwise_vjp_backward(
    student, lambda name: decoder.emit_param(name, *encoder(teacher_logits)),
    probes, teacher_logits,
)
```

Each emission must be deterministic and build a fresh graph. The backward call
accumulates gradients. Clear them before the next optimization step. At test
time use `decoder(*encoder(teacher_logits))` for a single full state emission.
The independent control varies one tensor at a time around the template.
See the [study](../E_empirical_large_experiments/yoneda_decode/README.md).

---

## Behavioral refinement

A generator writes low-rank residual blocks from a target matrix of probe
responses. A shared receiver evaluates each prefix. Once a prefix is chosen,
only the receiver and those blocks are needed for inference.

Decode three blocks on four probes and score the frozen path on two new rows.

```python
import torch
from behavioral_algebra import DisjointSplitSpec
from weight_decoding import (
    AnytimeResidualStream,
    BeamSearchConfig,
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

## Closed-loop ridge refinement

For a fixed receiver, fit each block directly on its current probe states.
This example uses probability readings from a ten-class linear teacher.
The teacher supplies answers only on the probes.

```python
import torch
from weight_decoding import (
    AnytimeResidualStream,
    ClosedLoopRidgeResidualRefiner,
    RidgeRefinerConfig,
)

torch.manual_seed(17)
stream = AnytimeResidualStream(32, 64, 10).requires_grad_(False)
probes, test = torch.randn(3072, 32).split([1024, 2048])
teacher = torch.randn(32, 10) / 32**0.5
target = (probes @ teacher).softmax(-1)
solver = ClosedLoopRidgeResidualRefiner(RidgeRefinerConfig(64, 10))
blocks = solver.rollout(stream, probes, target, logit_space=True)
logits = stream(test, blocks)
```

Each step pulls the prediction error back through the head and fits a ridge
operator on RMS-normalized states. The two regularized solves and the SVD
use float64. The read factors follow the leading left singular vectors.
The write factors carry the singular values and right singular vectors.
The truncation minimizes error in the operator. On anisotropic panels this
can differ from minimizing rank-constrained prediction error.

The default gate searches a nonnegative scale for the actual tanh update.
It compares the probe loss plus `step_reg * alpha**2` with the unchanged
state. Ties and unhelpful directions yield a zero step. With a fixed panel
and deterministic scalar loss, every accepted step lowers probe loss.
Individual predictions can change and held-out loss can rise. Select depth
on validation data. The search is approximate and carries no global
optimality guarantee.

Use MSE for real responses (the default). With `logit_space=True`, supply
probability rows. The solver centers their log probabilities after flooring
at machine epsilon and scores cross-entropy on the original probabilities.
A custom `loss_fn(predictions, target)` changes how the gate scores a step.

- Set `num_subspaces` to a divisor of rank. Farthest probe directions,
  treating opposite signs as equivalent, define soft squared-cosine weights.
  Each local solve gets equal rank. The concatenated block needs no router
  at inference. Compare this choice against one global solve on validation.
- Pass raw stream states as `protected_anchors` with positive
  `tikhonov_damping` to suppress reads along those directions.
- A `learned_correction` takes a matching dual-state refiner with fingerprint
  size equal to the number of target entries. Construction resets its output
  layer to zero. Train the additive read and write offsets by replaying
  emitted blocks on disjoint fit rows. The analytic factors and fitted
  scalar step are held fixed during backpropagation.

Before composing a target, use `verify_valid_alphabet_competence` with losses
in nats and the number of valid answers per domain. It raises if a specialist
fails either strict margin against the baseline or valid-answer chance.
On the same evaluation rows, `summarize_target_vs_weight_realization`
reports reference loss minus compiled target loss, final prefix loss minus
compiled target loss, and the earliest best prefix (numbered from one).
A positive gap measures how much of the target gain the final weights lost.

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

---

## Surgical editing

Construct hard or spectral covariance projectors and measure retained covariance. See `projection.project` and `projection.leakage`.

Install with `python -m pip install -e .` from this directory. Run `python -m pytest -q tests`. Run `python ../C_controlled_small_experiments/preserved_subspace.py --config configs/preserved_subspace.json` for the reference condition. Pass `--config configs/preserved_subspace_threshold.json` to change only `threshold`.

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
0.4.0 package. `YonedaSharedTrunkSensor(path, panel_ids).measure(model, tok)`
loads the frozen encoder and builds dual-channel tokens on the active
Rosetta panel. `AdaptiveRefreshPolicy(threshold).should_refresh(batch, state)`
uses only the Euclidean distance between shared codes. The clean first
batch and each triggered build reset the reference.

The study's `KeySketch` verifies `WoodburyGramAccumulator` on a 64-coordinate
block of the first edited layer (GPT-2 XL layer 13). This diagnostic does
not establish parity of the full projected solver.
