# behavioral-fingerprinting

Build fingerprints from concept logits or select input probes on training
responses. See `concepts.concept_fingerprint` and `descriptors.Descriptor`.

Install with `python -m pip install -e .` from this directory. Run
`python -m pytest -q tests`. Run
`python ../C_controlled_small_experiments/output_permutation.py` for the
reference condition. Pass `--config configs/output_permutation_per_class.json`
to change only `per_class`.

## Yoneda

`RosettaProbeBank` defines 128 visual concepts with caption and speech cue
identities, followed by 128 diagnostic prompts. The first 100 concepts span
all CIFAR-100 classes. Image rows are sampled without replacement within
training classes. Audio IDs are indices into the seeded pools prepared by
the empirical study. Speech cues are assigned by ID. They are not literal
descriptions of the pictures.

`scoring.score_sequences` sums the negative log likelihood of all continuation
tokens with a fixed context, then divides by the UTF-8 byte length. It rejects
unstable token boundaries. This removes token count from the denominator.
Tokenizer-dependent effects may remain. The 96 separate capability items
produce supervised outcomes and never provide encoder inputs.

```python
import torch
from behavioral_fingerprinting import DualChannelAnchorExtractor, load_yoneda_trunk

encoder = load_yoneda_trunk("yoneda_trunk_v1.safetensors")
ids = torch.arange(128)
# hidden contains one row of the model's responses per active concept.
tokens = DualChannelAnchorExtractor()(hidden, ids)
global_code, anchor_codes = encoder.encode(tokens[None], ids[None])
```

The first 48 coordinates project double-centered, unit-Frobenius Gram
profiles onto fixed cosine functions of anchor ID. This representation
accepts any hidden width and preserves orthogonal changes of basis. The next
seven coordinates measure spectral effective rank, norm variation, cosine
dispersion, log norm, relative norm, mean cosine and per-row cosine deviation.
The final nine contain target margin, predictive entropy, refusal and
reasoning-style contrasts, four byte losses and a presence flag. Supply
`byte_nll` of shape `[m, 4]` in active ID order for causal models. The
non-diagnostic rows are masked. Always rebuild tokens from active responses
when measuring a smaller panel.

`freeze_training_panels` uses training-family responses exclusively. Its
immutable results include the covering radius in standardized descriptor
space. Train a trunk with `fit_yoneda_trunk_train_only`, passing disjoint
family lists, and persist it with `save_yoneda_trunk`. Mode and bank identity
travel with the SafeTensors checkpoint. The study protocol is under
`../E_empirical_large_experiments/yoneda_atlas/`.

## Streaming probes

Use `ProbePyramidSpec().roots` to schedule 8, 128 and 2,048 roots with 32
branches each. These budgets cover routing, specialist screening and a full
fit. Call `score_tree` per microbatch on an evaluation-mode causal model
whose base model returns final hidden states and whose output head maps
those states directly to logits. Left-pad prefixes and pass the mask.
Right-pad branches and supply lengths. The result flattens root and branch
in that order. Discard each result after consuming it.

```python
from behavioral_fingerprinting import StreamingProbeAccumulator

stats = StreamingProbeAccumulator(128, targets=4, sketch=24, seed=71)
for inputs, targets in batches:
    stats.update(inputs, targets)
weights = stats.ridge(penalty=0.1)
values, directions = stats.spectrum(rank=8)
```

Accumulation uses FP64. The ridge intercept is zero. An optional
`update_anchor` stream supplies an uncentered second moment for the
`anchor_weight` penalty. The one-pass Nystrom estimate factors
`Z (Omega.T @ Z)^+ Z.T` with `Z = X.T @ X @ Omega`. It returns at most the
numerical rank recovered by the sketch. Accuracy depends on spectrum and
sketch width. Set `exact=False` to omit the feature Gram matrix when only
the sketch is needed. With fixed feature and target dimensions and a fixed
microbatch, memory is independent of the number of probes.
