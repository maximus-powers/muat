# Active boundary probes and gauge canonicalization

Can a probe panel cover weak directions and recover a teacher after its
SiLU gates change scale? This controlled study separates reconstruction of
the original teacher from prediction of the function actually queried.

## Validation findings

At 128 queries under combined rescaling, LogDet had the lowest validation
MSE with behavioral scale estimation (2.278e-7). Random dense gave 2.344e-6,
variance greedy 9.726e-7 and the boundary panel 1.428e-6. On the boundary
panel, ignoring scale gave 0.014962. Balanced and behavioral corrections
agreed to the displayed precision. At this budget all methods identified
all 16 teachers. Identification was too easy to distinguish methods.

Greedy concentrated 9.72% of fit response energy in the top mode versus
7.45% for random. Its mean smallest per-channel design eigenvalue was
0.0325 versus 0.0203 for random and 0.0430 for LogDet. Greedy still beat
random on combined MSE. These observations do not establish starvation
of tail directions. Replacing a quarter of the LogDet panel with paired
boundary probes cost accuracy. Unpaired fitting also recovered scale in
this noiseless family.

The [validation table](results/validation.md) shows all five parameterizations.
The [summary](results/validation_summary.json) covers 240 cells across four
budgets. The [paired measurements](results/validation_paired_vectors.json)
retain 3,840 teacher observations. The [freeze](results/dev_freeze_manifest.json)
locks LogDet for A. Stage 2 remains sealed.

## Prior evidence and scope

In [zero-base probe scaling](../../../04_weight_decoding/E_empirical_large_experiments/zero_base_probe_scaling_law/README.md),
random dense beat active closed-form KL at 65,536 sequences. The active
selector ranked eight suffixes by squared anchor Jacobian change and kept
two. Here Gaussian vectors replace byte sequences and fit response variance
replaces the anchor score. We preserve the two-of-eight selection rule and
zero trunk readout. This is a controlled analogue. The original KL gap
alone does not identify its cause.

In [co-scaling](../../../04_weight_decoding/C_controlled_small_experiments/coscaling_and_symmetry_stress_matrix/results/heldout.md),
combined behavioral minus raw MSE was +0.033261. The permutation, adapter
basis change and RMSNorm rescaling there preserve the function. The SiLU
perturbation here tests a separate possible failure mechanism. It cannot
explain that historical result by itself.

[Paper 1](../../../05_papers/paper1_muat/) motivates the controls.

- Eq. \eqref{eq:silutail} bounds positive-tail discrepancies for SiLU at
  fixed positive scale. The following GELU calculation gives the analogous
  loss of scale information. Neither gives global scale invariance.
- Section \ref{sec:quadratic} Theorem \ref{thm:readings} gives r_min(m)
  for continuous readings and sums of squares on the rank-one spherical
  problem with n >= 2 and r >= 1. Its thresholds do not set our probe budget.
- Section \ref{sec:mean} Theorem \ref{thm:mean} gives order L^(-r) mean
  error at fixed n and 1 <= r < n for L >= 4 in that sensitivity model.
  We measure two input distributions separately.
- Appendix B Proposition \ref{prop:pair} rules out continuous invariant
  ordering of arbitrary planar pairs. Our channels have observable output
  coordinates, so this experiment does not require such an ordering.

## Teacher, observations and interventions

The input has independent standard normal gate coordinates t in R^16 and
value coordinates v in R^32. Two additive residual SwiGLU blocks read this
fixed context and write disjoint groups of eight logits into a zero state.
For channel j the logit is

    y_j = SiLU(a_j t_j) (v u_j) / a_j.

The private value rows u_j have independent normal entries with standard
deviations proportional to (1 + k)^(-0.65), k starting at zero, normalized
to unit expected squared norm. The public gate directions and separate
output channels make this an identifiable, restricted inverse problem.
It omits cross-block feedback, observation noise and unknown output mixing.

Identity uses unit scales. Compact permutes channels within each block,
carries their outgoing rows and factors the value projection through a
random orthogonal Q and its transpose. Quarter and four add constant scales
0.25 and 4 to the compact action. Combined uses independent log-uniform
scales on [0.25,4] with the first two channels set to the endpoints.
Scaling the gate and inversely scaling the outgoing row changes the
function. At 128 boundary-panel probes, teacher drift MSE versus identity
was 0.02520 at quarter, 0.01969 at four and 0.01002 combined. Corresponding
behavioral decoder drift was 2.01e-7, 1.30e-6 and 2.50e-7.

## Acquisition and decoding

The 32 fit teachers determine features Phi by centering responses across
teachers at each candidate and dividing by sqrt(32). Probe panels are fixed
before validation. One query returns the same 16 logits in each arm.
Nested prefixes give 64, 128, 256 and 512 calls. Fit-only search costs
additional computation. No evaluation teacher supplies candidate scores.

1. Random-Dense draws independent isotropic Gaussians.
2. Variance-Greedy-Active takes the two largest squared Phi norms among
   eight continuations of each four-coordinate prefix, in group order.
   The prefix alone has zero value input and zero response.
3. LogDet-Leverage-Diversified greedily maximizes the gain in
   log det(I + Phi' Phi / 0.01) over the same 2,048 candidates. The
   installed behavioral-fingerprinting selector pivots 256 rows at a time.
   Whitening the remainder by the updated precision preserves the objective.
4. Boundary-Curvature-Plus-LogDet retains six of every eight LogDet rows
   and uses two calls for opposite gates of magnitude 0.125 with shared v.

All receivers fit each value row by ridge with penalty 0.02 on the summed
squared error, using the scale estimate in the design. Uncanonicalized
assumes one. Balanced-Norm-Canonicalization alone receives the weight
reference sqrt(gate norm / outgoing norm). The behavioral estimator takes
only P and its responses. For fixed v, f''(0) / f'(+infinity) = a/2 when
the value projection is nonzero. With signed step h the odd difference is
h times the limiting slope. The even sum uses the known f(0) = 0. Their
ratio is tanh(a h / 2), inverted per pair and aggregated by the median.
Without pairs we profile that same curvature parameter over 17 log-spaced
values and take four projected Gauss-Newton updates. Near-exact recovery
depends on the specified model and FP64 observations.

## Evaluation and frozen decisions

Disjoint sets have 32 fit, 16 validation and 32 confirmation teachers.
Each teacher has 256 independent Gaussian tests and 256 boundary tests
with gate coordinates uniform on [-0.5,0.5]. The same rows pair all arms.
Canonical predictions use unit scales. Observed predictions restore the
estimated scales. Both have per-coordinate MSE and forward softmax KL in
nats. Drift compares each teacher or canonical reconstruction with its
identity counterpart. Relative code error divides value-row MSE by mean
squared true coefficients. Identification chooses the nearest canonical
teacher by logit MSE on a separate 64-input enrollment panel. Neither
enrollment nor test responses enter acquisition or fitting.

Both primaries use combined canonical MSE at 128 queries, equally weighted
over distributions. A selects the lower validation mean of the two
diversified behavioral arms, with LogDet first on ties. It must beat each
behavioral baseline separately. B compares boundary behavioral with
boundary uncanonicalized. All other outcomes are descriptive. The
[scorer protocol](stage2_scorer/README.md) specifies the paired tests.

## Reproduction

Run from this directory in the frozen environment. Recompute development
with `python evaluate.py` only in a reproduction copy. It writes the four
development records. The following checks leave them unchanged.

```sh
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 VECLIB_MAXIMUM_THREADS=3 OPENBLAS_NUM_THREADS=3
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export RUFF_NO_CACHE=true MYPY_CACHE_DIR=/dev/null
ruff check .
ruff format --check .
mypy --strict .
python -m pytest -q
python -S score_frozen.py
shasum -a 256 -c SHA256SUMS
(cd stage2_scorer && shasum -a 256 -c SHA256SUMS_STAGE2)
```
