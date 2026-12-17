# Weight decoding and editing

Import `WeightDecoding` for gauge canonicalization and paired channel synthesis. Import `WeightEditing` for the protected cascade. Both libraries build alongside `BehavioralRefinement`.

SymmetryCollapse formalizes ambiguity under parameter symmetries. MuatSynthesis uses witnesses and hypotheses about behavior charts to obtain conditional decoding statements. The experiment packages measure reconstruction on particular checkpoint families.

AdditiveSuperposition formalizes positive controls and interaction counterexamples for edits. ComputeLeverage decomposes subspace editing error and states a break-even law under explicit hypotheses. The empirical covariance experiment tests one particular projector.

Run `lake build` here with Lean 4.16.0. Import `BehavioralRefinement` and open
`Muat.BehavioralRefinement` for the refinement results below. The package uses the
[shared foundations](../../01_foundations/B_theory/) through a Lake path dependency.

[Paper 1](../../05_papers/paper1_muat/main.pdf) asks when observations support a
continuous choice of executable weights. These results examine what a receiver
can do after some weights have already been written. Bounds on a probe panel
alone give no guarantee on unseen inputs.

## What does a probe frame preserve?

The following results in `Muat.WeightDecoding` describe the exact arithmetic
behind `any_architecture_probe_observability_decoder`.

[Coordinates](WeightDecoding/Coordinates.lean) folds an RMSNorm gain into
the next linear map. With positive epsilon the denominator is positive.
Unit-gain normalization commutes with every orthogonal change of basis.
[ResidualGauge](WeightDecoding/ResidualGauge.lean) applies the same basis
change to the embedding and each block output, and its transpose to the
block inputs and readout. Every residual state rotates and every output
stays fixed, even for reflections.

[ProbeSection](WeightDecoding/ProbeSection.lean) forms a cross-matrix from
probe states and fixed observation weights. More generally, assume
$C(Qw)=QC(w)$ and supply a factorization $C(w)=UR$ with orthogonal $U$ and
upper triangular $R$ with positive diagonal.
[QR uniqueness](WeightDecoding/OrthogonalQR.lean) forces the new factors
to be $QU$ and $R$. The canonical weights $U^T w$ are constant on the orbit
and preserve the readout. Their cross-matrix is $R$, so repeating the
section leaves them unchanged. The saved $U$ reconstructs the native weights
exactly. Adding the same differential in canonical coordinates gives the
same edited behavior in every frame. A zero edit restores every weight.

[BlockGauge](WeightDecoding/BlockGauge.lean) balances a nonzero SwiGLU
channel pair and fixes its sign using a nonzero linear anchor. Reciprocal
rescaling preserves the block sum. Planar RoPE rotations commute and
compose by angle addition.

For a fixed mode ordering, `truncate` contracts squared Euclidean norm,
undoes isometric zero padding and composes across nested widths. These
theorems leave probe rank, numerical conditioning and prediction error
after truncation to be checked for each decoder.

## How much does another block buy?

[GreedyResolution](BehavioralRefinement/GreedyResolution.lean) treats behavior
as a vector in a real inner product space. For residual $r=z-f$ and atom $g$,
`closed_loop_optimal_step_drop` gives the exact squared error reduction
$\langle r,g\rangle^2/\|g\|^2$ using the optimal scalar step. A zero atom leaves
the iterate unchanged. `closed_loop_residual_step_nonincreasing` and
`closed_loop_prefix_monotonicity` compare one step and any two ordered prefixes.

For convex updates, start at $f_0=0$ and move a fraction $2/(t+2)$ toward $g_t$.
Each atom must satisfy $\|g_t\|\le B$ and
$\langle z-f_t,g_t\rangle\ge\langle z-f_t,z\rangle$. This is a selection
hypothesis. A supremum over an infinite dictionary can go unattained.

`greedy_convex_step` and `anytime_greedy_convex_rate` bound
$(k-1)\|z-f_k\|^2+2\|f_k\|^2$ by $2B^2$. With the first step checked separately,
`anytime_greedy_resolution_rate` gives $\|z-f_k\|^2\le4B^2/k$ for every
$k\ge1$ on the same run. The convex schedule need not improve at each step.

## What does the written weight reveal?

[WeightConditioning](BehavioralRefinement/WeightConditioning.lean) uses one
probe. The hidden feature $w=\pm1$ gives the same reading $w^2-1=0$ and
residual $z$ for either sign (`first_step_indistinguishable`). The next weight
$v$ adds $vw$ to the reading. By `residual_only_step2_lower_bound` and
`open_loop_and_residual_only_obstruction`, every decoder seeing only the target
and residual has worst-case absolute error at least $|z|$. Emitting zero attains
that bound, which is positive for nonzero targets.

`weight_conditioned_step2_exact` proves the continuous rule $v=w\Delta y$
fits both signs exactly. `weight_conditioned_exact_recovery` gives the same
decoder for both zero-error [weight certificates](../../01_foundations/B_theory/ClassicalGeometry/SynthesisKit.lean).
