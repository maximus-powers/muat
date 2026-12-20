# From a measurement to executable weights

Start with a proposed guarantee. Specify a task family, the readings actually supplied to the decoder, the requested behavior, a receiving program, and the norm and domain on which it will be judged. Section 2 of [The Behavioral Fingerprint](../../05_papers/behavioral-fingerprint-v2/main.pdf) calls the best uniform errors at the three stages observation, representation and selection. Appendix A gives explicit weights for the copy and edit examples. Appendix B covers probe rounds and working memory.

## 1. What can the readings support?

[Traub, Wasilkowski and Woźniakowski, §2](https://mice.cs.columbia.edu/getTechreport.php?format=pdf&techreportID=966) describe the radius of information. Keep all targets compatible with a reading and find the smallest enclosing radius. On a compact continuous family in the coordinate maximum norm, half the largest within-reading diameter is exact. A continuous behavioral answer at the endpoint follows from [Katětov–Tong insertion](https://arxiv.org/abs/2001.08800) on the product of readings and test inputs. A different output geometry can change that constant.

If predictions must be stable, use the translated [McShane](https://doi.org/10.1090/S0002-9904-1934-05978-0) and [Whitney](https://doi.org/10.2307/1989708) extension envelopes. The [finite design tool](../../tooling/metrics/README.md) checks every pair against the requested tolerance, slope and probe uncertainty. The [Lean results](../B_theory/ClassicalGeometry/OptimalRecovery.lean) include the optimal slope-constrained error and a pair attaining the bound. Keep the units fixed. Interpret a violation as a lower bound only when the design rows and allowed perturbations are actually possible.

[Sarangi et al., Finite Probes Suffice](https://arxiv.org/abs/2609.33901) study identification and universality of probe-based neural functionals. If the project permits hidden activations, compare that access with output probes at matched budgets. Document the additional access. For editing, first try pairs which agree everywhere except in a coordinate supplied by the request. Section 4.5 shows how a panel adequate for the edit can be inadequate for a copy.

## 2. What can the receiver express?

[Chen and Chen](https://doi.org/10.1109/72.392253) and [DeepONet](https://doi.org/10.1038/s42256-021-00302-5) develop operator approximation from finite samples. [HyperDeepONet, §§3.3 and 4.1](https://arxiv.org/pdf/2312.15949) interprets branch outputs as final-layer weights and extends generation to deeper layers. Use the final-layer construction as a baseline. Hold the feature bank fixed when testing receiver capacity. A theorem allowing the bank to grow with accuracy cannot certify a chosen finite width.

For a fixed panel, find one weight choice serving all targets at each reading. Per-subject fits at the same reading can understate the required error. With an affine head and convex constraints, [continuous selection](../B_theory/ClassicalGeometry/ContinuousSelection.lean) preserves the infimum. The proof only needs convexity of the strict feasible sets and a compact task space. At zero error, the argument gives approximations at every positive tolerance.

## 3. Can a single generator deliver those weights?

[DeVore, Howard and Micchelli](https://doi.org/10.1007/BF01171759) separate approximation from continuous parameter assignment. [Cohen et al.](https://arxiv.org/abs/2009.09907) bound sensitivity on the encoding and reconstruction maps. [Kainen, Kůrková and Vogt](https://doi.org/10.1016/S0925-2312(99)00111-3) study best neural approximation. [Dym, Lawrence and Siegel](https://proceedings.mlr.press/v235/dym24a.html) explain obstructions to continuous canonicalization. Test any claimed obstruction against approximate choices of weights and against alternative parameterizations of the same behavior.

The closest projection result is [Jenkinson Alvarez, Appendix L.3, Proposition 27](https://arxiv.org/pdf/2610.13881#page=32). It permits arbitrary continuous codes for the vector action Px and gives the same noiseless width threshold. Encoding H(P)x and decoding H(P)ᵀz transfers its lower bound to the scalar quadratic receiver by the symmetric operator norm identity. Credit this result when using the example. Theorem 4 in Section 7 adds a noisy scalar gain and an output cap and computes all three optima. Its [formalization](../B_theory/QuadraticWidth/README.md) imports the [HamSandwich Borsuk–Ulam theorem](https://github.com/akopjan/math/tree/6c5739ee1dabf38d7e78e65fd31a6dc8c636856e/HamSandwich) at the recorded Apache-2.0 revision. The [Lean supplements](../../05_papers/behavioral-fingerprint-v2/proofs/README.md) cover the effect of extra readings in Section 7.2.

[Akopyan, Hubard and Karasev, §2](https://arxiv.org/pdf/1612.06926#page=3) use great spheres to study zeros of odd maps. Section 8 combines this idea with a Lipschitz estimate to bound the fraction of tasks near failure. Its mean law holds for fixed dimensions, uniform directions, and a worst-input loss within each task. It does not predict mean squared error on arbitrary data.

## What must an output family be able to do?

[Paper 1, Theorem 1](../../05_papers/behavioral-fingerprint-v2/main.pdf) asks whether a family adds error beyond the information available in the readings. For each finite list of desired behaviors, vary every convex combination. One output architecture must supply a continuous choice of weights for this entire simplex to the requested accuracy. The architecture may depend on the list and the tolerance. The worst error over these tests equals the worst excess over free behavioral prediction. The [Lean statement](../B_theory/ClassicalGeometry/Mixture.lean) compares strict bounds with an arbitrary error allowance.

This uses the classical idea of approximating a compact set by blends of finitely many points. Compare [Zappala on Leray–Schauder methods](https://arxiv.org/abs/2406.12264). The additional question is whether those blends can be supplied as executable weights through the prescribed family. A parallel bank with a generated linear output layer can do this whenever the individual models are dense. Even a surjective weight map may fail. Section 3 gives an example where every pair works and three targets already impose a positive error.

## What size can be certified?

For linear measurements on a Euclidean ball, [Parrott](https://doi.org/10.1016/0022-1236(78)90060-5) and [Davis, Kahan and Weinberger](https://doi.org/10.1137/0719029) give the completion principle. The linear optimum including the prescribed output span follows from [Sou and Rantzer, Proposition 3.1 and Theorem 3.1](https://lucris.lub.lu.se/ws/portalfiles/portal/2260898/2293516.pdf#page=7). See also [Wei and Shen](https://doi.org/10.1137/110851134) for minimum-rank solutions and [Kacham and Woodruff, Corollary 5](https://proceedings.mlr.press/v134/kacham21a/kacham21a.pdf#page=8) for the unrestricted-span form. Section 5 gives an attaining construction and uses Borsuk–Ulam to rule out improvement by continuous nonlinear coding.

The mixture argument uses [Bajmóczy and Bárány](https://doi.org/10.1007/BF01896131) and [Guilbault](https://doi.org/10.1007/s00454-009-9153-7) on disjoint faces. A collision forces a lower bound. The matching affine construction when one coordinate is missing makes that bound an exact cost. The [Lean equivalences](../B_theory/ClassicalGeometry/Mixture.lean) cover a fixed list and arbitrary lists. The dimension and sign results are analytic.

Section 6 turns a continuous weight question into a finite sign problem. [Asano](https://dspace.jaist.ac.jp/dspace/bitstream/10119/4685/1/677.pdf#page=4) discusses minimum-diameter bipartitions and [Harary](https://doi.org/10.1307/mmj/1028989917) characterizes balance in signed graphs. [Hoppe et al., §3.3](https://hhoppe.com/recon.pdf#page=3) use tree propagation to orient normals in surface reconstruction. For our complete graph and worst-pair objective the tree gives an optimum. [Corollary 6 of Jiang and Polyanskii](https://doi.org/10.1007/s00039-017-0427-6) also supplies the extremal upper bound. The connection to weight generation uses the variance of the signed average for sufficiency and a forced zero on a mixture edge for necessity.

For a new study, [test the actual probe catalog](../../tooling/metrics/README.md). When data are available, compare a lower bound against the error of a particular admissible construction. The [support example](../../tooling/metrics/pilot-geometry.md) shows how an affine bridge can certify its own required code dimension for mixtures. Always specify whether the domain includes isolated cases, their mixtures, a full ball or only a population distribution.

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
