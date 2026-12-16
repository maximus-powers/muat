# Can a ridge solve improve a generated receiver?

On 16 validation teachers, three sweeps of block updates reduced mean logit
MSE from 0.03263 to 0.02366. The median update took 8.07 ms on CPU. Four
AdamW steps reached 0.02092 in 2.37 ms including generation. The best analytic
choice by MSE therefore lost on both time and error to four replay steps.
With a smaller compute budget, one sweep on shared probes reached 0.02467
at 2.96 million modeled FLOPs. Using the unconditioned generator with the
same disjoint three sweeps gave 0.30055 MSE. Replacing only nonlinear
feature weights by their mean-response counterparts gave 0.29329. See the [full ladder](results/validation.md)
and [machine-readable frontiers](results/validation_summary.json).

These are development results. Stage 2 remains sealed.

## What the receiver sees

Each teacher has two residual blocks, one attention head, width eight and
four tokens. Each branch normalizes its input to norm sqrt(8). Attention
uses all tokens. The second branch uses SwiGLU. Final residual coordinates
are logits, so the final down projection is the trainable readout.
Weights combine a common random draw, a skill draw and independent teacher
noise with coefficients 0.68, 0.52 and 0.08. Four attention skills and four
SwiGLU skills yield 12 off-diagonal training combinations. Seeds 1000-1063
and 2000-2015 give 64 fit and 16 validation teachers with separate noise.

A fixed panel of 32 Gaussian sequences supplies the ordered response vector.
With zero external base weights, the generator emits all 896 parameters in
one pass. Each coordinate is a learned common prior plus a neural correction
from responses centered on their fit-only mean. Two hidden layers of width
64 feed the joint output. No teacher parameters enter the generator.
Training uses 1,800 AdamW updates with 12 distinct fit teachers and 12 fresh
sequences per update. The loss adds 0.15 times the positive part of
0.12 plus matched MSE minus cyclically mismatched MSE to matched MSE.
A single generator seed limits conclusions about training variability.

The shared arm reuses the 32 encoding sequences for fitting. The disjoint
arm uses 32 more. Both select on eight separate gate sequences, for 40 and
72 unique sequences respectively. This comparison follows the question in
[query_pool_decoupling](../query_pool_decoupling/README.md). It changes
the unique query budget as well as overlap. The disjoint three-sweep arm
beat shared on 9 of 16 teachers. The difference in mean MSE was only
-0.000225. Choosing the smaller error on this panel can be optimistic.

## Analytic and gradient updates

For a feature matrix A and current logit residual R, solve

    (A^T A / n + lambda I) Delta = A^T R / n.

The implementation uses the installed weight-decoding Tikhonov solver in
float64 for lambda in {0.001, 0.01, 0.1, 1}. It evaluates each candidate in
the actual float32 network. Keep the best strict decrease on the gate panel,
including the unchanged weights as an option. Only the final down update
is exact conditional least squares for the full network. For earlier
projections we hold downstream residual contributions fixed in the local
solve, then recompute features after each decision. Each sweep visits the
attention output and down matrices in both blocks in forward order. The gate
guarantees monotonicity on its own panel only. Repeated selection can still
overfit. No evaluation queries enter the solve.

Mean-response and shuffled-response controls test conditioning. The matched
Random-Feature-Analytic-Readout control uses the unconditioned generator at
the fit mean with the same solver. Its features are learned. A further
mean-nonlinear ablation replaces just Q, K, V, gate and up while retaining
conditioned output projections. The matched control alone cannot identify
which generated matrices explain the difference.

Replay and random scratch use all 64 encoding and disjoint fit sequences
with full-batch AdamW at learning rates 0.003 and 0.025 respectively.
Both optimize all matrices. K_eq is the first observed scratch checkpoint
at or below the target mean MSE. Values above 256 are censored.
Each teacher has 512 independent evaluation sequences with seed 20000 plus
its teacher seed. MSE averages over logits, tokens and sequences. Forward
KL averages teacher-to-receiver divergence over tokens and sequences.

Time uses a warmed CPU, three intra-op threads and one inter-op thread.
We time one adaptation per arm per teacher, excluding teacher responses,
evaluation and checkpoint loading. Small timing differences can reflect
scheduling and fixed arm order. Modeled FLOPs count two operations per
multiply-add, three forward costs per gradient step, and both Gram products
plus an approximate dense LU factorization and solve per candidate.
All gate evaluations count. Elementwise operations, optimizer arithmetic,
memory traffic and teacher queries are excluded. These counts are estimates.

## Relation to Paper 1

[Section \ref{sec:quadratic} Theorem \ref{thm:three}](../../../05_papers/paper1_muat/quadratic.tex)
separates observation, representation and continuous selection errors for
rank-one projectors with uncertain gain on unit inputs and capped sums of
squares. Corollary \ref{cor:adapter} treats the operator-capped factored
linear output. Neither result implies a gain here. [Appendix \ref{app:probes}](../../../05_papers/paper1_muat/probes.tex)
motivates accounting for probe access. Section \ref{sec:working} separates
persistent storage and live workspace. The package's
[rematerialized_sharding](../../weight-decoding/src/weight_decoding/rematerialized_sharding.py)
illustrates that distinction. This small receiver materializes all weights.

## Reproduction

Run from this directory using the pinned local environment. The package-free
verifier needs only the archived study and Python's standard library.

```sh
export PATH=/Users/max/muat/.local_agent_state/closeout-env/bin:$PATH
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 VECLIB_MAXIMUM_THREADS=3 OPENBLAS_NUM_THREADS=3
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
python -S score_frozen.py
python -m pytest -q
python development.py validate
```

The last command compares losses and gate trajectories using the local
checkpoint. For a fresh development reproduction, run `python model.py`
first in an isolated workspace with the same environment. Keep the
authoritative checkpoint intact. The development freeze records its file
and tensor digests. The original freeze used `python development.py freeze`
after validation. Replacing any commitment would require a new independent
review before scoring. See the [single-use protocol](stage2_scorer/README.md).
