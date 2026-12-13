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
