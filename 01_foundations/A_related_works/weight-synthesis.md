# From a measurement to executable weights

Start with a proposed guarantee. Specify a task family, the readings actually supplied to the decoder, the requested behavior, a receiving program, and the norm and domain on which it will be judged. [Paper 1](../../05_papers/paper1_muat/main.pdf) calls the best uniform errors at the three stages observation, representation and selection. The [mathematical companion](../../05_papers/paper1_muat/companion.pdf) gives the additional constructions and proof index.

## 1. What can the readings support?

[Traub, Wasilkowski and Woźniakowski, §2](https://mice.cs.columbia.edu/getTechreport.php?format=pdf&techreportID=966) describe the radius of information. Keep all targets compatible with a reading and find the smallest enclosing radius. On a compact continuous family in the coordinate maximum norm, half the largest within-reading diameter is exact. A continuous behavioral answer at the endpoint follows from [Katětov–Tong insertion](https://arxiv.org/abs/2001.08800) on the product of readings and test inputs. A different output geometry can change that constant.

If predictions must be stable, use the translated [McShane](https://doi.org/10.1090/S0002-9904-1934-05978-0) and [Whitney](https://doi.org/10.2307/1989708) extension envelopes. The [finite design tool](../../tooling/metrics/README.md) checks every pair against the requested tolerance, slope and probe uncertainty. The [Lean results](../B_theory/ClassicalGeometry/OptimalRecovery.lean) include the optimal slope-constrained error and a pair attaining the bound. Keep the units fixed. Interpret a violation as a lower bound only when the design rows and allowed perturbations are actually possible.

[Sarangi et al., Finite Probes Suffice](https://arxiv.org/abs/2609.33901) study identification and universality of probe-based neural functionals. If the project permits hidden activations, compare that access with output probes at matched budgets. Document the additional access. For editing, first try pairs which agree everywhere except in a coordinate supplied by the request. A panel adequate for the edit can be inadequate for a copy.

## 2. What can the receiver express?

[Chen and Chen](https://doi.org/10.1109/72.392253) and [DeepONet](https://doi.org/10.1038/s42256-021-00302-5) develop operator approximation from finite samples. [HyperDeepONet, §§3.3 and 4.1](https://arxiv.org/pdf/2312.15949) interprets branch outputs as final-layer weights and extends generation to deeper layers. Use the final-layer construction as a baseline. Hold the feature bank fixed when testing receiver capacity. A theorem allowing the bank to grow with accuracy cannot certify a chosen finite width.

For a fixed panel, find one weight choice serving all targets at each reading. Per-subject fits at the same reading can understate the required error. With an affine head and convex constraints, [continuous selection](../B_theory/ClassicalGeometry/ContinuousSelection.lean) preserves the infimum. The proof only needs convexity of the strict feasible sets and a compact task space. At zero error, the argument gives approximations at every positive tolerance.

## 3. Can a single generator deliver those weights?

[DeVore, Howard and Micchelli](https://doi.org/10.1007/BF01171759) separate approximation from continuous parameter assignment. [Cohen et al.](https://arxiv.org/abs/2009.09907) bound sensitivity on the encoding and reconstruction maps. [Kainen, Kůrková and Vogt](https://doi.org/10.1016/S0925-2312(99)00111-3) study best neural approximation. [Dym, Lawrence and Siegel](https://proceedings.mlr.press/v235/dym24a.html) explain obstructions to continuous canonicalization. Test any claimed obstruction against approximate choices of weights and against alternative parameterizations of the same behavior.

The closest projection result is [Jenkinson Alvarez, Appendix L.3, Proposition 27](https://arxiv.org/pdf/2610.13881#page=32). It permits arbitrary continuous codes for the vector action Px and gives the same noiseless width threshold. Encoding H(P)x and decoding H(P)ᵀz transfers its lower bound to the scalar quadratic receiver by the symmetric operator norm identity. Credit this result when using the example. The [formalization](../B_theory/QuadraticWidth/README.md) adds a noisy scalar gain and an output cap and computes all three optima. It imports the [HamSandwich Borsuk–Ulam theorem](https://github.com/akopjan/HamSandwich/tree/76202dbbb6610ffcebbccfbf7a56f833a4c2a376) at the recorded Apache-2.0 revision.

[Akopyan, Hubard and Karasev, §2](https://arxiv.org/pdf/1612.06926#page=3) use great spheres to study zeros of odd maps. Paper 1 combines this idea with a Lipschitz estimate to bound the fraction of tasks near failure. Its mean law holds for fixed dimensions, uniform directions, and a worst-input loss within each task. It does not predict mean squared error on arbitrary data.

## A controlled comparison

For a [low-rank adapter](https://arxiv.org/abs/2106.09685), start with the projection family and identical sign-invariant readings. Evaluate the update in operator norm.

| Change one variable | Prediction at exact gain one and cap one |
| --- | --- |
| Fit a separate factor per projector | One row can be exact per task. This is an existence control. |
| Generate continuous factors with fewer rows than input coordinates | Worst-case error is at least one. Increasing generator capacity cannot remove it. |
| Generate the full projector or pad it to sufficient width | An explicit continuous exact solution exists. |
| Supply an oriented direction instead of the projector | One generated row can be exact. This changes the information given to the generator. |

For the explicit normalized one-row construction in three dimensions, test the plane perpendicular to the selected coordinate as well as random directions. On a learned generator, estimate loss directly and report how directions were chosen. A finite maximum lower-bounds the uniform error. A large observed Jacobian can refute a proposed Lipschitz bound, while a small sampled Jacobian cannot certify a global one. Separate the sensitivity of the weights from that of the realized behavior.

For an empirical reproduction, record the upstream revision and license, data split, checkpoint, budget, evaluation rule and published score. Reproduce that baseline before an ablation. The analytic controls above are predictions for specified receivers and observations. They are independent of how often an optimizer discovers the illustrated weights.
