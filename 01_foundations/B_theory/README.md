# Formal results

The shared package builds the five original libraries and MuatExtensions with the repository’s pinned Lean 4.16.0 and mathlib revisions. MuatSynthesis imports each of the four preceding libraries. Keeping them together preserves that dependency graph and the original theorem names.

Run `lake build` here with elan. The package uses the toolchain specified in `lean-toolchain`.

[Classical measurement geometry](ClassicalGeometry/README.md) collects the classical sources and precise hypotheses for orbit-invariant probes, finite observation budgets, Hilbert features, pullback geometry and alignment of spectral frames. Import `ClassicalGeometry` to use the four modules together.
