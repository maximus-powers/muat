# Development protocol

## Receiver and task

The unit of observation is a 32-byte causal query. The teacher is trained
from scratch with a 512-entry vocabulary (256 byte codes and 256 unused
output slots). Every KL uses the complete 512-way distribution on the final
position. Exact accuracy uses the unrestricted argmax. Byte perplexity is
exp(mean prose NLL). Half the evaluation mass is prose and the other half
is split equally between four deterministic, single-byte tasks. They ask
for the final closing bracket at depth three, addition modulo four, the
third symbol of a repeated four-symbol string and selection by index in a
three-value SQL-like table. These are short templated skills. A random
hexadecimal prefix makes full input identity distinct. The underlying small
arithmetic and template spaces recur across splits.

| Rung | Width | Blocks | Circuit | Total |
| --- | ---: | ---: | ---: | ---: |
| 1M | 160 | 3 | 926,240 | 1,095,200 |
| 10M | 320 | 8 | 9,854,080 | 10,192,000 |
| 35M | 512 | 11 | 34,654,720 | 35,195,392 |

The pre-normalized Transformer has head width 32, learned absolute positions,
causal softmax attention and a GELU feedforward layer of width 4d. Circuit
counts exclude token and position embeddings and the vocabulary readout.
Counts describe the matching backbone before the extra closed-form readout.

Python 3.12.16 standard-library docstrings provide prose. Relative module
paths are assigned by SHA-256 modulo five before reading contents. Partitions
0 through 3 supply training (65,536), competence (4,096), probes (65,536)
and validation (4,096). The remaining partition is reserved. The generator
normalizes whitespace, samples UTF-8 byte windows and rejects duplicate
inputs. SHA-256 commitments cover each ordered sequence of row hashes.
Shared prefixes and overlapping windows within a partition are possible.

Teacher seed is 8800 + nominal rung in millions. Each AdamW step uses 256
queries, final-label loss and 0.6 times causal next-byte loss. Check every
250 steps up to 3,000. Within each valid alphabet require accuracy over both
uniform and training unigram by 20 points on circuits and 4 on prose.
Require NLL at least 0.1 below unigram. All three passed at step 250.
The development seed for data is 7100 + partition. No external checkpoint
or remote model code is used. Only the teacher sees training labels.

## Observation and compilation

The zero base has an exactly zero output head. A fixed frame seeded by
10000 times width plus depth supplies orthogonal matrices and shape-seeded
biases. Student functions see the frame and response bank only. Each
scalar probe returns four fixed-choice centered logits at the last byte,
with choices drawn from the task alphabet or a seeded prose alphabet.
Dense probes give centered top-64 trajectories with token indices at all
32 positions. There are 3 and 2,016 continuous degrees of freedom respectively.
Indices carry additional discrete information. The nominal counts ignore
correlations between repeated prefixes and quantization.

For active acquisition, take 32,768 trunks. Attach eight same-family
counterfactual suffixes per 16-byte prefix and select two distinct branches
with the largest squared change in the frame's linear readout Jacobian
between the trunk and leaf. Candidates may splice unrelated prose. No
teacher call is used in selection. Comparisons thus mix selection and input
distribution. Participation rank is trace(G)^2 / trace(G^2) on features.

Both compilers reuse the exact same CPU-resident bank. GPU batches have at
most 256 probes during measurement and accumulation or 128 during optimization.
At 35M peak allocated bytes in dense compilation stayed at 1,793,953,792
from 256 to 65,536. Host memory scales linearly. The six nested budgets
begin at 64 and grow fourfold. Missing dense logits are imputed two below
the retained minimum. The linear fit zero-fills unobserved scalar coordinates.
The scalar optimizer conditions only on the four returned choices.

The closed-form variable projection eliminates two linear readouts on
frozen middle and final features plus an intercept. It uses two cyclic
block ridge sweeps from streamed FP64 Gram and cross-products. The ridge
penalty is 0.05 times row count, with tiny intercept stabilization. Project
onto the right singular subspace of the whitened cross-product at ranks
16, 64, 256 or full (512). The sweeps approximate the joint ridge optimum.
Shuffled controls permute whole responses within each budget increment.
The marginal averages reconstructed probe probabilities over returned positions.

Direct KL optimization trains the entire scratch Transformer with AdamW at
0.0006 for max(1, floor(8192/P)) shuffled passes. Neither the number of
updates nor acquisition FLOPs are held fixed across budgets. Direct loss
gives an achieved upper bound on attainable error for that information.
The rank sweep diagnoses representation limits and the compiler gap mixes
selection, representation and optimization. None separately identifies a
fundamental observation error. The approach draws on [reduced rank ridge
regression](https://pmc.ncbi.nlm.nih.gov/articles/PMC3444519/) and
[distillation](https://arxiv.org/abs/1503.02531).

## Fit and confirmation

Fit KL = c0 + A N^alpha / (P b)^beta + B N^gamma / R^delta by nonlinear
least squares on all 216 closed-form validation cells. Before the seven
parameter fit, estimate the active multiplier by exponentiating the paired
mean active minus random KL divided by the pooled dense slope against
log P. The fully crossed grid controls for size and rank in this contrast.
Multiply the dense bandwidth by that estimate for active probes. Use three
starting slopes, positive amplitudes, a nonnegative floor, scale exponents
in [-3,3] and decay exponents in [0.001,3]. Retain the joint sensitivity
fit with multiplier in [0.125,8]. The calibration choice is exploratory
and followed inspection of the joint fit.

The threshold rounds up (A N^alpha / (epsilon - c0 - B N^gamma / R^delta))
raised to 1/beta, divided by b. A nonpositive denominator gives no solution.
For fixed channel and size use the compute proxy C = P R. Minimizing the
two terms gives continuous R = (delta B N^gamma (C b)^beta /
(beta A N^alpha))^(1/(beta+delta)). The manifest enumerates the four ranks
with P = floor(C/R) instead. The sealed active frontier selects R = 16,
with P = 256, 4096, 65536 and 2097152 as C rises from 4096 to 33554432.
This is a model-based proxy inspired by [compute-optimal training](https://arxiv.org/abs/2203.15556).
It excludes feature extraction, cubic solves and candidate generation.
Bounded rank exponents make these extrapolations fragile.

Refit both calibration and law leaving one scale out each time. Intervals
use each channel's empirical 95th percentile absolute omission residual,
clipped at zero below. Three scales and dependent cells preclude a coverage
guarantee. Freeze the full-rank active minus scalar KL at 65,536 and the
out-of-sample R-squared over 60 cells with no refitting. No validation
result measures that confirmation accuracy.

Development used an NVIDIA L40S, CUDA 12.8 and PyTorch 2.8.0+cu128.
See the manifest for package versions. Use the study directory under
/vol/refinement_state for teacher safetensors and incremental reports.
