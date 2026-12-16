# Behavioral refinement

Run `lake build` here with Lean 4.16.0. Import `BehavioralRefinement` and open
`Muat.BehavioralRefinement` for the declarations below. The package uses the
[shared foundations](../../01_foundations/B_theory/) through a Lake path dependency.

[Paper 1](../../05_papers/paper1_muat/main.pdf) asks when observations support a
continuous choice of executable weights. These results examine what a receiver
can do after some weights have already been written. Bounds on a probe panel
alone give no guarantee on unseen inputs.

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

## When can a composed target help?

[SuperSubjectAndSecant](BehavioralRefinement/SuperSubjectAndSecant.lean) gives
two conditional tests. In `subspace_pareto_beats_best_single_subject`, each of
$M$ domains has a minimizing specialist. Each subject trails a specialist by
at least $\delta$ somewhere. If the compiled loss on every domain is at most
the specialist loss plus $\varepsilon$ and $M\varepsilon<\delta$, the compiled
sum is strictly lower than every subject's sum. Individual domains may regress.

For endpoints $A,B$ and any target $z$, including a curved continuation, set
$d=B-A$ and $p=\langle d,z-B\rangle$. By `secant_error_decomposition`, moving
from $B$ to $B+(\gamma-1)d$ changes squared error by
$(\gamma-1)^2\|d\|^2-2(\gamma-1)p$. For $p>0$,
`secant_extrapolation_window_and_divergence` proves strict improvement between
$1$ and $1+2p/\|d\|^2$, equality at the upper endpoint and degradation beyond.
`secant_excess_error` and `secant_extrapolation_gain_and_curvature_cliff`
give the unique optimum $1+p/\|d\|^2$. For any $A\ne B$,
`secant_error_diverges` proves squared error tends to infinity as $\gamma$
increases without bound.
