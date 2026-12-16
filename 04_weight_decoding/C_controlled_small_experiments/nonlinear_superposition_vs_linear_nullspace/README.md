# Nonlinear superposition and linear edits under full-rank background variation

Can a generator learn useful gate directions from behavioral observations when
the number of sparse tasks exceeds the residual width? This controlled study
compares three ways to produce the same two-token attention and SwiGLU block.
It does not identify a cause for a ceiling in a different model.

## Development findings

On [16 validation teachers](results/validation.md), clean generation had the
lowest average MSE among the three primary methods at each task count. The
margin over the selected linear edit was only 0.00044 at M/d = 1. At M/d = 4
the rank-one edit changed the background much less than the clean generator
(0.00045 versus 0.01922 fresh drift). At M/d = 1, 64 AdamW steps from
scratch also beat clean generation. These are comparisons on selection data.

The clean gates had root mean square off-diagonal cosine from 0.246 to 0.257.
Independent isotropic directions in 16 dimensions have population RMS cosine
0.25. At 64 tasks the nearest gate was distinct for 41.5 tasks on average.
These measurements alone give no evidence of exceptionally orthogonal gates
or of causal routing through those gates. The [paired observations](results/validation_paired_vectors.json)
retain each rank, base, teacher, control and scale diagnostic. See the
[summary](results/validation_summary.json) for task, background and total MSE,
forward KL between output softmax distributions and gate measurements.

## Teacher family and observations

The residual width d is 16. One bidirectional attention head processes pairs
of tokens and adds a residual. A 64-channel SwiGLU adds the second residual.
Both pre-normalizations share a trainable RMSNorm gain. All seven matrices
and the gain train by full-parameter SGD. Each teacher starts independently,
uses its own 1,024-token training panel and takes 120 momentum steps on
32 sampled pairs per step. The three independently optimized retained models
A, B and C in each cell use the population amplitude with no teacher code.
Their functions can differ as well as their coordinates.

Each of the eight (M,s) cells has a fixed dictionary of M random unit keys
and value vectors. M is 8, 16, 32 or 64. A task contributes its value times
the squared positive part of (input-key cosine - 0.35)/0.65. A four-dimensional
normal teacher code changes each amplitude through a fixed cell-specific
projection and a tanh. The target law adds these contributions to the input.
The observations come from the resulting SGD model.

Half of every panel consists of independent standard normal tokens with
population covariance I. The other half starts with independent Bernoulli
masks at s = 0.02 or 0.05, conditional on at least one active key. Normalize
the sum of active keys to length four and add Gaussian noise of standard
deviation 0.18. Keep the quarter of candidate pairs with greatest squared
disagreement between the unit-amplitude law and identity. Thus s describes
the proposal distribution. Conditioning and selection change realized
sparsity. The screening rule uses no teacher observations.

The 128-token probe P is fixed within a cell. Fingerprints are output minus
input on P. Each teacher has 256 separate fresh tokens. Fit teachers supply
the fresh-input training objective. Validation and confirmatory teachers
supply only probes to compilers. The [manifest](results/dev_freeze_manifest.json)
records the seed ranges. In grid order add 1,000 per cell and 10 per teacher
to the split origin. Offsets 0 through 4 control initialization, SGD data,
code, minibatches and fresh inputs. Dictionary and probe seeds start at 100
and 500. There are eight fit, two validation and four reserved teachers per
cell. The split generalizes across teachers in known dictionaries.

## Compilers and budgets

- **Linear-GSVD-VarPro** freezes attention, normalization, up and gate weights.
  For isotropic output noise the task Fisher for a down column is the task
  feature second moment. The installed weight-decoding GSVD solver compares
  it with the background second moment plus 0.0001 I. For each leading basis
  U, solve for C in the update UC by least squares on both probe streams with
  penalty 0.001 times squared update norm. A scalar multiplier and bisection
  enforce a background MSE ceiling equal to clean drift from the same base on
  P. This matches the allowed drift. Actual drift can be smaller and fresh
  drift can exceed the ceiling. Choose the lowest validation MSE over four
  bases and seven ranks separately per M. The full 64-direction solve spans
  all down edits. Every update is folded into the deployed dense matrix.
- **Meta-Neural-Delta-Editor** adds a learned prior and a code-dependent
  correction to the retained weights. Inputs concatenate target and retained
  fingerprints. The ten bases comprise a scaled semi-orthogonal block, three
  independently trained blocks and two transformations of each trained block.
  Multiplying gate by 16 and dividing down by 16 tests approximate positive
  tail invariance. Scaling up instead cancels exactly. Across validation bases
  the former changed outputs by mean MSE 0.00398 and the latter by zero.
- **Clean-Slate-Hypernet** starts at zero retained weights and takes two
  copies of the target fingerprint. Both generators use a 64-unit SiLU layer,
  a 32-unit tanh code z and a bias-free projection. Every Q, K, V, O, gate,
  up, down and RMSNorm slice c has its own learned prior plus a linear map
  of z. For each pair of teachers in a cell, the same base is used for both.
  Add 0.25 times the positive part of 0.005 plus correct minus swapped
  task MSE to the balanced fresh loss. The margin discourages collapse.
  Controls substitute the global fit-mean fingerprint or swap assignments
  within fixed adjacent pairs on a common probe.

Both generators have 399,984 parameters. They see the same batches, base
schedule, 32 background and 32 task tokens per teacher per update and the
same positive and negative forward and backward graphs. AdamW uses learning
rate 0.001 and weight decay 0.001. Select one common checkpoint at 200 or
400 updates by equal weighting of clean and mean delta validation MSE.
The selected 400 updates cost 32,289,587,200 matrix-product FLOPs each.
Both generators produce 4,112 deployed scalars, as does the folded linear
edit. Deployment costs 8,320 matrix-product FLOPs per token. Compiler fitting
costs differ. The linear solver has no meta-training and receives the clean
probe drift as its budget.

For reproducible compute accounting, each multiply-add counts as two FLOPs.
A generator pass costs 791,552 FLOPs. Backpropagation adds two matrix
products per product except for the fixed encoder input, which needs only
one. Scratch AdamW uses the same initial block as the clean prior, learning
rate 0.01, weight decay 0.001 and the entire probe panel. One step costs
3,194,880 matrix-product FLOPs. One generator pass therefore costs exactly
791552/3194880 steps under this convention. The 0, 4, 16 and 64 step curve
compares prediction errors. This ratio excludes teacher queries, scalar
operations, optimizer updates and elapsed time.

## What the mathematics permits

The references below use the labels in [Paper 1](../../../05_papers/paper1_muat/).
They motivate measurements and do not establish a performance ordering.

- Appendix B Proposition \ref{prop:subspace} gives, for linear U from K to
  N dimensions with K <= N, some standard basis vector with
  \|e_j - U c\|^2 >= 1 - K/N for every c. This is a worst-case distance.
  A behavioral lower bound requires additional sensitivity assumptions.
  Full-rank continuous input covariance rules out a cost-free nonzero
  linear input change in population mean square. It supplies no uniform
  lower bound for arbitrary nonlinear features.
- Section \ref{sec:quadratic} Theorem \ref{thm:three}, Theorem \ref{thm:readings}
  and Corollary \ref{cor:adapter} concern continuous selection for projection
  families, the extra readings available to the selector and generated
  factors under a norm cap. Their width thresholds apply to those families.
- Section \ref{sec:edit} Proposition \ref{prop:copy-edit} separates copy and
  edit costs for the two-ray and bilinear subjects under bounded probe error.
  Section \ref{sec:mean} Theorem \ref{thm:mean} bounds mean error for a
  fixed sensitivity budget on the projection family. Neither result implies
  that an SGD base necessarily makes editing harder.
- Appendix B Proposition \ref{prop:pair} shows an ordering obstruction and
  a failure of weight averaging. Eq. \eqref{eq:silutail} bounds the SiLU
  scale discrepancy for x >= 0 and a > 0 by 4 exp(-b x/2)/b with b = min(a,1).
  The gate transformation can still change behavior away from that tail.

## Verification

Run from this directory with the installed weight-decoding package and the
shared CPU environment. The frozen record needs only the standard library.

```sh
python -S score_frozen.py
ruff check .
ruff format --check .
mypy --strict .
python -m pytest -q
```

For a new development run, development.py fits and selects both generators,
validate.py emits validation records, and freeze.py binds the files. Running
these writers replaces development artifacts. The fitted state stays outside
Git. The [single-use scorer](stage2_scorer/README.md) has its own binding.
Stage 2 remains sealed.
