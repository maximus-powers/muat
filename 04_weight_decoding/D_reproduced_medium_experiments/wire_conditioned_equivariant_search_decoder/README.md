# Can live wire measurements improve weight generation?

A donor supplies a target fingerprint. An editor receives the difference
from a user's current fingerprint. A compiler receives the target and a
fixed initialization for a chosen graph. The question is whether a short
trace of each wire helps a shared decoder reach the target on new inputs.

## Open validation

The wire stream reduced mean KL relative to the weight-only QR control
in all four settings. Its identification score saturated at eight of eight,
as did the polish-only control. All paired hit lower bounds were zero.
Ridge polish accounted for most of the reduction in absolute error.

Teacher forcing slightly beat live feedback on every graph. The Gram
feature helped on two of four S1 panels. Four sweeps achieved the lowest
mean KL everywhere, followed by best of four. Prefix search beat neither
matched control. These are exploratory results on the open split.

Mean forward KL on P_core in millionths of a nat per token. Lower is better. Each compilation column names the target graph.

| Generator | Schedule | Edit | Attention + SwiGLU | SSM | Unseen mix |
|---|---|---:|---:|---:|---:|
| Unedited | - | 579.164 | 721.040 | 727.793 | 850.379 |
| Prior and polish | - | 109.636 | 164.713 | 168.159 | 202.823 |
| Shuffled differential and polish | - | 602.815 | 750.252 | 762.707 | 909.934 |
| Shape-scale | S0 | 127.434 | 177.351 | 180.977 | 224.970 |
| Shape-scale | S1 | 127.434 | 177.351 | 180.977 | 224.970 |
| Shape-scale | S2 | 109.883 | 163.209 | 165.718 | 201.798 |
| Shape-scale with QR | S0 | 121.595 | 177.507 | 182.155 | 233.564 |
| Shape-scale with QR | S1 | 121.595 | 177.507 | 182.155 | 233.564 |
| Shape-scale with QR | S2 | 110.674 | 165.312 | 168.181 | 205.967 |
| Weights | S0 | 109.397 | 165.594 | 168.103 | 204.907 |
| Weights | S1 | 109.397 | 165.594 | 168.103 | 204.907 |
| Weights | S2 | 109.212 | 162.666 | 165.163 | 201.029 |
| Weights with QR | S0 | 109.778 | 165.224 | 167.684 | 205.077 |
| Weights with QR | S1 | 109.778 | 165.224 | 167.684 | 205.077 |
| Weights with QR | S2 | 107.907 | 162.468 | 165.202 | 201.625 |
| Wire without Gram | S0 | 102.166 | 154.667 | 145.736 | 174.445 |
| Wire without Gram | S1 | 102.402 | 154.999 | 146.742 | 176.069 |
| Wire without Gram | S2 | 98.979 | 149.527 | 146.151 | 175.967 |
| Wire | S0 | 103.564 | 156.414 | 144.655 | 173.994 |
| Wire | S1 | 103.786 | 156.730 | 145.917 | 175.872 |
| Wire | S2 | 98.939 | 151.325 | 145.375 | 175.838 |
| Wire | Teacher forcing | 103.564 | 156.414 | 144.655 | 173.994 |
| Wire | Four sweeps | 84.707 | 132.629 | 122.813 | 143.025 |
| Wire | Best of four | 97.676 | 148.392 | 144.300 | 175.121 |
| Wire without polish | S1 | 530.234 | 654.145 | 606.630 | 699.635 |
| Weights with QR without polish | S1 | 578.843 | 720.759 | 725.866 | 857.226 |

Peak allocated GPU memory was 73,821,184 bytes across the run. Maximum calibration ratio was 1.0007853. The zero edit was exact. Maximum twin parameter drift after polish was 7.3e-07 in FP32 and 9.99e-16 in FP64.

The [complete matrices](results/development.json) include all controls,
per-family ratios, assignments and gaps. The [decision summary](results/open_summary.json)
reports paired integer lower bounds. Each row of a cost matrix holds
forward KL from each donor to one generated student. A hit requires the
diagonal to be strictly smallest. Global identification also requires a
unique identity assignment and positive gaps in both parity strata,
with costs rounded after scaling by 10^9. The paired family count contrast
uses order statistic 99 (zero based) of 10,000 bootstrap sums, seed 34881.
A lower bound must exceed zero. The same eight families recur across
graphs, so the four rows are dependent.

## Scope and controls

These are small mechanism reproductions with freshly trained parameters.
The original benchmarks and published scores are not comparable to these KLs.
No external code, data splits or checkpoints were imported.

- [Knyazev et al.](https://arxiv.org/abs/2303.04143) predict weights for
  diverse ImageNet networks. Here a graph encoder pools neighboring block
  types, widths and positions and emits a shape-specific matrix scaled by
  inverse square root of fan-in. Compare native and positive-QR coordinates.
- [Navon et al.](https://arxiv.org/abs/2301.12780) characterize equivariant
  weight maps. [Lim et al.](https://arxiv.org/abs/2312.04501) represent
  architecture as a graph. One combined control pools edge weights over
  incident wires and broadcasts shared messages. The QR variant isolates
  the feature change in a common chart.
- The wire variant replaces pooled weight statistics with moments of the
  live block input H, correlations with the backprojected logit residual E,
  and H-transpose times G E, where G = H H-transpose / d. Thus G is 64 by 64
  and invariant under right orthogonal action. Removing G keeps the same
  parameter count. Only the residual block matrices and readout change.
- [Snell et al.](https://arxiv.org/abs/2408.03314) study inference-time
  search in language models. Here the unit of search is a network block.
  S0 batches emissions. S1 recomputes the actual student prefix and current
  residual. Teacher forcing uses the original states and residual, which
  should reproduce S0 up to batching error. S2 starts with eight gains and
  retains four paths. Each produces eight successors per remaining block.
  Reject candidates above the calibration cap and rank by selection KL with
  the unchanged suffix. A no-op is available and survivors can fill vacant
  beam slots. Four sequential sweeps and four independent restarts each
  use two proposals at the first layer and eight thereafter, greedily taking
  the best calibrated continuation. Restarts compete by final selection KL.
  These controls use seeded random gains versus a fixed tree grid. This
  difference limits attribution to pruning alone. PyTorch counts supported
  matrix FLOPs on the first family of each fixed shape. Every family checks
  the expansion count. These counts exclude unsupported operations such as
  decompositions and do not establish equal wall time.

## Protocol

The [configuration](../../weight-decoding/configs/wire_equivariant_decoder_ablation.json)
fixes 32 fitting families, 128 AdamW steps per variant and eight distinct
open validation families. A SHAKE projection gives two 12-dimensional
tokens per prompt. The networks use tied causal attention with a gated
feedforward path or a two-step linear recurrence. New mixed layouts have
no fitted donor. Teachers are seeded perturbations of a common prior.
The rotated user shares part of its donor's perturbation, so unedited and
polish-only controls matter. The test concerns these synthetic networks.
It cannot establish natural-language ability or full-scale memory use.

Regenerate the open decontamination certificate byte for byte. Check IDs,
hashes and normalized 8- and 13-character windows with the split contract.
Stage 1 uses opaque namespace commitments for the two reserved slots.
The scorer checks actual windows only after the irreversible claim.
Use P_fit (32 prompts, 64 measurements, maximum width 12) for synthesis,
G_cov for the covariance penalty, P_select for prefix ranking and G_cal
for retention. P_core supplies the open outcomes. Perplexity ratios equal
exp of forward KL under the original model's soft labels. The largest
calibrated update on a fixed grid up to 1.007 is retained, falling back
to identity. The separate confirmation cap is 1.010.

For nonsingular embedding transpose Q R with positive R diagonal, rotate
the residual stream by Q. Orthogonal twins now have the same section.
Solve the damped readout problem in a complete orthonormal probe frame
inside this section, then undo the rotation. Basis completion supplies
coordinates and cannot recover information absent from the probes.
Zero edit bypasses all arithmetic. Test the nonzero polished S1 edit on
rotated twins in both precisions. Raw controls omit gauge transport.

## Reproduction and custody

From this directory with the three editable domain packages installed,
use Python 3.12 and Modal 1.7.0. Run new development in a clean output
directory in an independent checkout. The writer refuses to overwrite
the original open record. Record resource times and rates for that run
before freezing. Retain the printed binding digest independently.

```sh
modal run develop.py
modal run stage2_scorer/evaluate_heldout.py --job durability
python freeze.py
python -S score_frozen.py
modal run stage2_scorer/evaluate_heldout.py --job preflight
pytest -q test_replay.py
```

The CPU reader reloads the volume, verifies all six checkpoints and checks
for any claim, lock or output. Confirmation requires separate human approval
for the exact binding and a human-issued UUID. The UUID is a recorded
authorization reference. Access control remains with the operator.
A successful atomic claim is consumed even if scoring later fails.
The scorer commits the exclusive lock before constructing any reserved
inputs or teachers. A fresh reader reloads and checks the export. For a
previously authorized export only, offline replay accepts `replay`,
`--directory` and `--human-authorization human:<uuid>`. The archive test uses
only synthetic numeric matrices and a temporary receipt.
