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

## Which prefixes does the fingerprint see?

A probe reads the next-token law at a prefix. A fixed continuation supplies
all its prefixes in advance. A rollout uses the subject's answer to choose
the next prefix. A bank constructed from other subjects can be scored in
one nonadaptive round once frozen.

```python
from random import Random

from behavioral_fingerprinting.trajectories import (
    binary_path_limit, fixed_panel, log_probability, path_prefixes,
    rollout, shared_prefixes,
)

# Each callable accepts a tuple of IDs and returns next-token probabilities.
static = fixed_panel(subject, path_prefixes(prompt, answer))
own = rollout(subject, prompt, len(answer), rng=Random(7))
bank = shared_prefixes(training_traces, budget=len(answer))
shared = fixed_panel(subject, bank)
path = own.generated
log_ratio = log_probability(subject, prompt, path) - log_probability(output, prompt, path)
```

Use fresh prompts and fresh sampled paths for evaluation. The expectation
of the log ratio over subject draws is forward sequence KL in nats for a
common vocabulary and stopping rule. Greedy decoding is the default when
no RNG is passed. Greedy paths alone cannot estimate that expectation.
A panel may make many scalar calls in the reference implementation. Its
round count measures how often previous answers are required.

[The three-bit experiment](../C_controlled_small_experiments/prefix_coverage.py)
enumerates all 128 deterministic binary tables. Run it from this directory
with `python ../C_controlled_small_experiments/prefix_coverage.py`.
[Independent tests](tests/test_trajectories.py) search adaptive protocols
by splitting the set of possible subjects after each panel.

A two-token counterexample helps interpret a null result. Let both subjects
start with 1 with probability 0.9. After 0 they agree. After 1 their
probabilities of 1 are 0.9 and 0.1. Scoring the prefixes of 00 gives
identical readings. The laws of complete words are 0.9 × 0.8 = 0.72 apart
in total variation. Any one law returned for both subjects must miss by at
least 0.36 on one of them, attained by the equal mixture. Scoring the
prefixes of 10 instead distinguishes them at exactly the same cost.
Adaptivity is one way to find an informative history.

For a deterministic binary subject with an unrestricted prefix table,
`binary_path_limit(6, [3, 3])` gives four compatible words in the worst
case and minimax total variation 3/4. Each round of q probes guarantees
floor(log₂(q + 1)) bits, up to the remaining horizon. For a fixed number of
rounds the cheapest exact schedule divides the bits as evenly as possible.
Covering k levels costs 2ᵏ − 1, so moving one level from a longer round
to a shorter one saves probes whenever the lengths differ by at least two.
Six bits therefore cost 63, 14, 9 or 6 probes in one, two, three or six
rounds. This worst case follows the complete-tree argument of
[Gerbner and Keszegh, Theorem 3](https://arxiv.org/pdf/1104.5098#page=7).
It gives no lower bound for a particular trained language model.
