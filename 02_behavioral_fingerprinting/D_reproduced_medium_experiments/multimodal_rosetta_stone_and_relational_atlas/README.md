# Multimodal Rosetta Stone and relational atlas

Can a change in a caption identify the matching change in a picture or sound?
We ask four frozen models to describe the same intervention in their own coordinates.
The only common vocabulary is a set of paired examples. All scores below use open
validation. The 96 confirmation pairs remain sealed.

## Open results

| Chart | Recall@5 | Alignment | Same-axis wins | Lower count gains of active (retrieval, alignment) |
| --- | ---: | ---: | ---: | ---: |
| Random relative coordinates | 16.09% | 64.38% | 61.72% | 155, 89 |
| Shared top-10 anchors | 20.31% | 70.78% | 71.09% | 135, 36 |
| Surface cosine | 0.00% | 0.00% | 0.00% | 232, 382 |
| Surface RBF | 6.41% | 34.06% | 33.59% | 186, 206 |
| Shuffled anchor correspondence | 7.34% | 54.84% | 55.47% | 207, 130 |
| Random paired differences | 50.31% | 83.12% | 71.41% | -21, -8 |
| Active paired differences | 51.88% | 85.62% | 74.69% | reference |

The [initial run](results/midpoint/summary.json) used the named frequency as
the midpoint of the tone sequence. Its active recall was 56.25%. The caption
describes a starting frequency, so we reran both open splits with the first
pulse starting there. The table uses that corrected convention. A spectral
test checks the first pulse for both directions and all eight pitch bands.

The full chart cleared the open comparisons with passive coordinates and surface
controls (A and B). Switching to differences accounts for most of the gain.
The paired comparison with random differences does not establish a selection
benefit. The first surface control collapsed under normalization and rounding.
We retained it and added a radial kernel on paired raw surface measurements
during development. It preserves variation in scalar magnitudes.

The largest gauge or rank discrepancy was 7.11e-15. Contrast C failed. The
512-wide audio encoder had rank 16.86, above both 768-wide encoders (vision
14.51, text 5.47). Width, architecture and training data are confounded.
These observations cannot establish a capacity law or semantic understanding.

## Reproduced measurements

The [reading guide](../../A_related_works/README.md) identifies the archived
papers. These are independent implementations of their statistics on a new
synthetic benchmark. No upstream code or published benchmark score is reused.
There is no published recall target for these triples.

- [Kornblith et al.](https://proceedings.mlr.press/v97/kornblith19a.html)
  compare centered Gram matrices by Frobenius cosine. We use linear and RBF
  kernels, with median nonzero Euclidean bandwidth on each side.
- [Moschella et al.](https://arxiv.org/abs/2209.15430) express a point by
  cosines to shared anchors. Average the two corresponding endpoint charts.
- [Huh et al.](https://arxiv.org/abs/2405.07987) measure the shared fraction
  of neighbors of paired samples. Compute native mutual kNN on normalized
  differences, excluding self. For retrieval, intersect top-10 passive anchor
  sets and divide by ten. This adaptation gives a query-candidate score.
- [Ho et al.](https://arxiv.org/abs/2006.11239) motivate a noise prediction
  objective. At scheduler index 200, corrupt each input with the same Gaussian
  draw (CPU seed 1201). Average squared residuals into 8 by 8 cells per channel.
  Their mean estimates a single unweighted denoising term.

[Checkpoint revisions and licenses](../../behavioral-fingerprinting/configs/multimodal_rosetta_atlas_ablation.json)
and [file hashes](results/snapshots.json) identify the inputs. Text uses the
last nonpadding hidden state, vision the class token and Whisper the first
50 encoder frames averaged over time. The ViT pooler is unused. Whisper
features are acoustic responses to synthesized tones, with no speech labels.

## Frozen protocol

Each concept specifies count, first timbre or color, pitch trajectory, last
mark occlusion, echo, pitch band and pace. A pair flips one of the first five
attributes. For example, a covered final mark becomes visible and its final
tone returns to full amplitude. The echo condition adds a delayed smaller mark
and a quieter pulse. This is a rendered interaction cue, not causal inference.
A reflected contrast panel fixes RGB means. Audio RMS is 0.1 and captions
have 109 ASCII characters. Token count, local contrast and pitch remain
potential shortcuts. The hostile control reads the RGB histograms, power
spectral centroid and character count only.

Draw a prefix without reusing either endpoint (seed 1747). The first 128
pairs and four fit models determine the panel. Validation uses 64 new pairs
and four different checkpoints. Confirmation reserves 96 further pairs and
four other checkpoints. The sampler also excludes all 16 public pitch-test
inputs from confirmation. Only the shared reference panel transfers. All
methods use 64 anchor pairs (128 endpoint observations) per target model,
plus the same queries. The two panels overlap in 29 pairs, so extraction
caches their 99-pair union. The active design additionally spends 256
observations per fit model on the initial search.

For each fit encoder, form the cosine Gram matrix of endpoint differences.
Subtract the across-model mean Gram, concatenate residual rows across models
and divide by the square root of the model count. Greedily maximize
log det(I + Z Z^T) on selected rows by conditional variance updates. A
candidate is informative when encoders disagree on its relations and the
selected panel does not already explain that disagreement. Target charts
contain cosines between query and anchor differences. Shuffle by rotating
one chart's columns by one.

Each cross-view pair contributes both directions. Exclude image versus
diffusion from primary counts since they share pixels. Retain it as a
diagnostic. Compare scores on an integer grid of millionths. Recall counts
a hit if at most five candidates tie or beat the match. Alignment counts a
strict win over the next candidate cyclically. The additional same-axis
diagnostic advances by five within each intervention group with wraparound.
The primary distractor usually differs in intervention type, making it easier.

Resample eight pitch-band families jointly across directions with replacement.
Take zero-based rank 99 of 10,000 paired integer count sums (seed 34881).
A and B require positive lower counts on both outcomes against each listed
baseline and unique active assignments on every cross-view pair. The minimum
open gap was 31 grid units. Forbid each matched edge in turn and independently
check the cheapest reassignment cycle at replay. Uniqueness need not imply
correctness. These are conditional bootstrap diagnostics on one panel.

For C, normalize the singular values of the cosine chart Jacobian at the first
query to unit energy. For unit query q and row-normalized anchors A, the
derivative is proportional to A(I - qq^T). Its participation ratio is the
reciprocal sum of fourth powers. Test scaled signed coordinate reversal, the
real denoiser's joint residual reversal and a planted conjugate denoiser.
Require drift below 1e-6, failure under the broken conjugacy, rank d - 1 on
isotropic width d, and nondecreasing rank across strictly increasing real
encoder widths. The denoising grid width is excluded from the width test.

## Verification and execution

Run from this directory with Python 3.12. Verification needs only the frozen
directory and the three referenced package files, preserving relative paths.

```sh
python -S score_frozen.py
sha256sum -c SHA256SUMS
(cd stage2_scorer && sha256sum -c SHA256SUMS_STAGE2)
pytest -q . ../../behavioral-fingerprinting/tests/test_multimodal_rosetta_atlas.py
python stage2_scorer/evaluate_heldout.py preflight
```

The last command needs Modal 1.7.0. It reloads the volume, checks hashes,
loads the eight open models and processors offline on CPU and checks for prior
attempts. For independent open reproduction in a disposable copy, install
the editable package and the versions in runtime.py, then run prefetch.py,
development.py and report.py in order with Python. The middle command uses
one L4. Its temporary pickle stays on the trusted driver. Compare the integer
grids and derived counts separately from timing and Modal input identifiers.

Only after explicit human approval, the confirm command requires the SHA-256
of stage2_scorer/scorer_binding.json via --claim-binding-sha256, a reference
of form human:<uuid> via --human-authorization and a fresh --export-dir.
A UUID identifies the approval record and is not a signature. The scorer
claims the shared dictionary key atomically, creates an exclusive lock, commits
and rereads it before constructing any reserved pair or running a reserved
encoder. An interrupted attempt consumes the reservation. The export command
can recover committed outputs without scoring again. Replay with
python -S score_frozen.py --export DIRECTORY --human-authorization REFERENCE.
The synthetic replay test constructs only artificial integer scores.
