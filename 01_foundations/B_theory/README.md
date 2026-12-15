# Formal results

The shared package builds the five original libraries and MuatExtensions with the repository’s pinned Lean 4.16.0 and mathlib revisions. MuatSynthesis imports each of the four preceding libraries. Keeping them together preserves that dependency graph and the original theorem names.

Run `lake build` here with elan. The package uses the toolchain specified in `lean-toolchain`.

[Classical measurement geometry](ClassicalGeometry/README.md) collects the classical sources and precise hypotheses for orbit-invariant probes, finite observation budgets, Hilbert features, pullback geometry and alignment of spectral frames. Import `ClassicalGeometry` for these results and the two-probe synthesis theorems for tanh, SiLU, exact Gaussian GELU and scalar two-token attention. The compact-family theorem constructs a finite receiver dictionary for each tolerance. The structural laws give explicit bounds for minimal receivers, noisy readings, low-rank recovery and independent blocks. The [earlier correspondence index](../../05_papers/paper1_muat/Correspondence.lean) checks declarations from the foundations and three domain examples.

The [probe nerve](ClassicalGeometry/ProbeNerve.lean) compares observation by all incoming arrows with a restricted family of probes, and gives the universal descent property of realization-equivalence classes. For finite scalar measurements, [metric envelopes](ClassicalGeometry/MetricEnvelopes.lean) compute the full feasible interval and its exact pointwise minimax radius. [Vector synthesis](ClassicalGeometry/VectorFamily.lean) uses a shared panel and receiving bank across finitely many output coordinates. [Composition, interpolation and resource bounds](ClassicalGeometry/SynthesisLaws.lean) gives a sharp two-stage error law, the minimum-norm fit to linear measurements, and a ledger stating separate hypotheses for bits, receiving dimension and decoder gates.

## Before training a decoder

- [Optimal recovery](ClassicalGeometry/OptimalRecovery.lean) characterizes the least uniform error at a fixed sensitivity. Run the [finite design check](../../tooling/metrics/README.md) for bounded probe uncertainty.
- [Continuous selection](ClassicalGeometry/ContinuousSelection.lean) turns strict feasibility on every observation fiber into a single continuous choice when the feasible weight sets are convex.
- [Finite mixtures](ClassicalGeometry/Mixture.lean) proves two exact criteria. For a fixed list, the error of generating its mixtures is the sharp extra allowance over free mixing on any compact task problem. Testing all finite lists gives the corresponding criterion relative to unrestricted prediction.
- [Quadratic width](QuadraticWidth/README.md) computes all three sharp thresholds and bounds the loss near a zero on a spherical section. This separate Lean 4.28 package imports a pinned Borsuk–Ulam proof. The [four supplements](../../05_papers/paper1_muat/proofs/README.md) use the same toolchain for the extra readings in Section 7.2.
- The [reading guide](../A_related_works/weight-synthesis.md) distinguishes the inherited results from the comparisons in [Paper 1](../../05_papers/paper1_muat/main.pdf).

## Certifying a receiver

Import the synthesis kit and give the decoder its observation type. A weight
certificate supplies a continuous choice of weights, a uniform residual and a
receiver modulus. The same decoder then works at every subject and input.

```lean
import ClassicalGeometry.SynthesisKit

open Muat.ClassicalGeometry

example {J Z W X : Type*} [TopologicalSpace Z] [PseudoMetricSpace W]
    {p : SynthesisProblem J Z W X} {a t : ℝ} (c : WeightCertificate p a)
    {D : Set (Z → W)} (dense : UniformDecoderDense D) (ht : 0 < t) :
    ∃ H ∈ D, ∀ j x, |p.realize (H (p.observe j)) x - p.target j x| ≤ a + t/2 := by
  obtain ⟨H, hH, bound, _⟩ := c.synthesize dense ht
  exact ⟨H, hH, bound⟩
```

Use `WeightCertificate.ofExact` for an exact selector, `ofLipschitzTube` for
a receiver with a Lipschitz neighborhood of positive radius, or `ofBasisHead`
for a finite dictionary with known output residual. The downstream
[decoding example](../../03_weight_decoding/B_theory/WeightDecoding/Examples.lean)
certifies two output channels sharing one scalar weight.

[Optimal recovery](ClassicalGeometry/OptimalRecovery.lean) characterizes fixed-panel prediction with a prescribed Lipschitz constant. For a compact source and a growing dense receiver dictionary, strict synthesis accuracy is equivalent to a strict bound on target diameters within observation fibers.
