# Behavioral superposition load meter

Can a black-box measurement distinguish functional load from redundant parameters?
Here load means the number of excited gated channels with a nonzero output path
divided by residual width. This operational definition counts planted features.
It does not identify a unique decomposition of an arbitrary function.

## Development findings

On 20 validation teachers the combined estimate had squared log2-load
error 0.277, R-squared 0.861 and Spearman correlation 0.932. At loads
at least one, R-squared was 0.786 and correlation 0.873. The Jacobian
alone scored 0.317 MSE. The gaps and width alone scored 2.607 and 2.000.
PR scored 1.435 and the selected TopK 4 SAE at fourfold expansion scored
1.430. Numerical rank was always full. Combined prediction drift rounded
to zero and the largest twin logit discrepancy was 1.61e-14.

|True load|Combined log2|PR log2|SAE log2|Grid CV|Skill KL gain|
|---:|---:|---:|---:|---:|---:|
|0.5|-0.555|0.429|0.487|0.710|0.100|
|1|0.362|0.430|0.531|0.710|0.117|
|2|0.976|1.369|1.375|0.707|0.076|
|4|1.949|1.368|1.375|0.706|0.101|
|8|2.408|1.371|1.377|0.706|0.026|

The two bloated half-load controls had full rank but PR fractions 0.343
and 0.324. Removing clutter reduced their summed variances from 258 and
350 to about 17 and left behavioral predictions unchanged. Functionally
silent waste is unidentifiable from outputs here. Combined, PR and the
selected SAE all reached AUROC 1 for clean high versus scarred low loads.
Skill gain had only -0.096 rank correlation with the combined estimate.

|Checkpoint|Combined log2|Raw PR/d|Active SAE/d|Grid CV|Skill KL gain|
|---|---:|---:|---:|---:|---:|
|Pythia 160M step 1000|-0.960|0.00381|0.0586|1.398|1.009|
|Pythia 160M step 72000|-1.000|0.00250|0.0898|1.392|0|
|Pythia 160M final|-1.000|0.00283|0.0690|1.400|0.298|
|SmolLM2 135M|-1.000|0.00559|0.1042|1.380|0|
|Qwen2.5 0.5B|-1.000|0.00278|0.0592|1.399|0|
|Mamba 130M|-1.000|0.00266|0.0599|1.401|2.036|

Five estimates hit the calibration floor. This panel gives no reliable
density ordering across training or architectures. The SmolLM2 edit failed
the independent audit at 1.0123 and received zero credit. Two other fits
selected zero. The six-profile slack correlation of 0.417 depends on a
single untied load estimate.

[Measurements](results/measurements.json) contain individual curves, raw grid
cells, twin observations, ablations, skill scores and checkpoint revisions.
[Development statistics](results/development.json) include the selected models,
per-setting errors, correlations, gauge drift and matched controls.

## Teachers and queries

Two residual MLP blocks of width 16 each have 64 possible feed-forward channels.
A thresholded SiLU gate multiplies a linear value. Each block learns half of
the planted channels by 32 full-batch gradient steps on random sparse regression
targets. The other outgoing rows are zero. An excitation and output-path check
counts the active channels. Each split uses matched random seeds across loads
0.5, 1, 2, 4 and 8. There are eight fit and four validation seeds per load.
At the two lowest loads even seeds retain a dense earlier regression projected
into the new readout's nullspace. We also remove it from the same model and
match the bloated half-load model to a clean four-load teacher by seed.

The symmetry test permutes and rescales feed-forward value channels, rotates
residual coordinates, scales final channels from 0.1 to 10 and changes head
basis by an invertible matrix with its inverse on the output. Positive SiLU
gate scaling itself is not a symmetry. A separate noiseless channel probe
uses profile_silu_scale on the first block with the threshold disabled.
This diagnostic uses internals and never enters a behavioral estimate.

A fit-only logdet_panel selects 64 of 128 binary anchors. Each of 16 bit flips
provides a finite difference, stacked per anchor before taking covariance
participation ratio and singular-value rank at 5% of the maximum, divided by 16.
These are ranks of a collection of local responses. They can exceed the rank
of a single Jacobian. A GraphTokenHypernet learns from fit responses only,
using 120 updates through a ridge solve. From zero external base weights it
emits nested SiLU trunks at widths 4, 8, 12, 16, 24 and 32. analytic_readout
fits a zero head with penalty 1 on 256 new examples. The first normalized
MSE at most 0.35 on 192 fresh examples determines width, with a censor flag
above 32. The width-16 errors give the three gaps. Subtract clean synthesis
from a linear edit constrained to vanish at four protected anchors and from
a readout edit retaining the learned neural prior. Subtract the noiseless
oracle error of zero from clean synthesis. These are proxy editors under a
common readout budget. They never inspect a teacher's weights.

White-box methods use the same 1,024 final hidden activations. Gram rank
uses a relative eigenvalue cutoff of 1e-8. Tied unit-norm SAEs train for 64
Adam updates of 64 examples from 768 rows, with the last 256 reserved for
activity and reconstruction. Each expansion 2, 4, 8 and 16 crosses ReLU
penalties 0.001, 0.01 and 0.1 or TopK counts 2, 4 and 8. Count atoms firing
above 1e-6, mean nonzeros and exponential entropy of firing frequencies.
CV and range use active count divided by width. These short fits can
undertrain large dictionaries. This is a controlled comparison of estimators. No published SAE training
run was reproduced.

Standardize on fit teachers, then ridge-regress log2 load with an unpenalized
intercept. Select each penalty from 0.1, 1, 10 and 100 by validation MSE,
then the best SAE cell by the same rule. Clip all predictions to [-1, 3].
The combined model uses only the two rank statistics, three gaps, minimum
width ratio and censor flag. Validation is used for selection.

## Transfer and skill addition

The six [pinned revisions](checkpoints.json) use only synthetic development
prompts. Sixteen A/B choices replace the binary inputs. Eight next-token
logits give a common observable and the final hidden vector supplies the
white-box measurements at native width. The behavioral denominator stays
16 because the student models this interface. The transferred scale is
exploratory and cannot establish true checkpoint feature counts.

The causal intervention adds a rank-one update to the untied output map.
Its one nonzero row follows the difference of 64 positive and 64 negative
hidden means. The exact log-partition update evaluates the edited model
without modifying the input embeddings. The planted skill assigns class
zero to positive first bits. The text skill assigns red to north district
records, using south as the negative class. Choose a scale from zero and
powers of two from 1/8 to 16 maximizing fit gain subject to background
cross-entropy at most 1.01 times baseline on 64 calibration examples.
Audit independently on 64 more. Failures revert to baseline. Record accuracy
and reduction in KL from the one-hot target on 64 new positives. Background
labels are the original argmax or simple text completions. This measures
slack for one edit family and task. Correlations with each meter are secondary.

## Frozen confirmation protocol

Stage 2 remains sealed. One authorized attempt would score eight new matched
seeds across the five loads, including twins, ablations and the same adaptation
assay. No additional open checkpoint data enter confirmation.

- A averages squared log2 error minus the smaller of PR and selected SAE
  squared errors per teacher.
- B averages absolute twin prediction drift minus the smaller of PR drift
  and maximum SAE deviation from the selected original across settings and twins.
- C subtracts PR AUROC from combined AUROC for clean loads at least 4
  versus scarred loads at most 1. Ties receive half credit.

Resample seed clusters within parity, keeping all five loads and all methods
paired. Use 10,000 draws with seed 302191 and one-sided nearest-rank percentile
bounds at familywise 0.05 divided by three. A and B require negative upper
bounds and C a positive lower bound. The eight clusters limit precision.

## Reproduction and custody

Use the three editable workspace packages, Python 3.12, PyTorch 2.8.0,
Transformers 4.57.6, safetensors, SciPy, accelerate, einops and Modal 1.7.0.
Run `python evaluate.py` on an L40S with the refinement volume mounted.
The fitted prior lives only on the volume under the study name, keyed by
SHA-256. The CPU [durability receipt](results/durability.json) records a
commit, an independent reload, cleanup and another independent reload.
The maintainers generated the [manifest](results/dev_freeze_manifest.json)
and [binding](stage2_scorer/scorer_binding.json) with `python -S freeze.py`.
Verify a copied study directory with `python -S score_frozen.py`.

The mounted scorer requires the exact binding SHA-256 and a separate human
authorization reference. The reference records approval and is not a
cryptographic signature. A conditional dictionary insertion and exclusive
volume lock precede cohort creation. A failure consumes the attempt.
After authorized scoring, copy all four result files from the volume to
the study results directory for `python -S score_frozen.py replay --verify`.
Replay checks frozen observations and statistics without retraining.
