# weight-decoding

Fit a weighted ridge map, condition a weight autoencoder, or evaluate low-rank
adapter reconstruction errors. See `regression.ridge_dual`,
`conditioning.condition` and `adapter_losses.effective_update_mse_lowrank`.

Install with `python -m pip install -e .` from this directory. Run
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

## Replaying a generated chain

The coupled decoder above assembles the output model and its weight
gradients. When a model can also be evaluated one block at a time,
[streaming.py](src/weight_decoding/streaming.py) provides a separate
reference schedule. It requires deterministic blocks and independently
reproducible emissions.

```python
from weight_decoding.streaming import generated_chain_backward

optimizer.zero_grad(set_to_none=True)
z = encoder(readings)
loss = generated_chain_backward(
    z, inputs, chunks_per_block, emit, apply, objective, boundaries="bisect"
)
optimizer.step()
```

- `emit(z, i, c)` returns one chunk of output block i using a fresh graph.
  All trainable dependencies enter here or through z. Reuse parameter
  leaves, and recompute any intermediate that carries a gradient.
- `apply(i, state, weights)` returns the next state without side effects.
  Include every live dependency in the state. Pass a fixed input batch and
  a scalar objective on the final state. The function accumulates gradients
  and returns a detached loss.
- `all` saves every block input. `bisect` saves logarithmically many
  boundaries and replays to midpoints. Local storage still includes one
  block and its weight adjoints. A chunk can be generated three times
  before midpoint replay. Optimizer state, the code graph and permanently
  resident templates remain part of the memory budget.

`stream_panel` takes a lazy loader and advances all supplied inputs one
block at a time. `streamed_sum` accumulates independently accessible
weighted outputs. Both are inference-only. The [tests](tests/test_streaming.py)
check gradient equality against ordinary autograd, emission counts and
release of loaded tensors. They do not measure hardware peak memory.

The schedules use [reverse-mode checkpointing](https://doi.org/10.1145/347837.347846),
[recursive replay](https://arxiv.org/abs/1604.06174),
[chunked hypernetworks](https://arxiv.org/abs/1906.00695) and
[regeneration of weight matrices](https://arxiv.org/pdf/2612.12167#page=3).
