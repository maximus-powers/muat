# When can a composed target help?

Run `lake build` with Lean 4.16.0. Import `BehavioralAlgebra` and open
`Muat.BehavioralRefinement`. The only local dependency is the
[shared foundations](../../01_foundations/B_theory/).


[SuperSubjectAndSecant](BehavioralAlgebra/SuperSubjectAndSecant.lean) gives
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
