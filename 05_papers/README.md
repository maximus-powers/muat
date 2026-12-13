# Papers

| Paper | Scope | Status |
| --- | --- | --- |
| 1. A Meta Universal Approximation Theorem | A constructive approximation theorem for two families, with proofs and counterexamples | [Manuscript](paper1_muat/main.tex) · [PDF](paper1_muat/main.pdf) · [Lean correspondence](paper1_muat/Correspondence.lean) |
| 2. Implemented system | Behavioral fingerprinting, weight decoding, and weight editing | Planned for `paper2_system/` after the Wave 3 weight-decoding study |
| 3. Workshop overview | Four-page overview of the theory and system | Planned for `paper3_workshop/` after the same study |

The [foundations reading guide](../01_foundations/A_related_works/README.md) traces the sources for Paper 1. The [formal geometry index](../01_foundations/B_theory/ClassicalGeometry/README.md) links the exact hypotheses for finite measurement, pullback kernels and spectral alignment. The manuscript's appendix identifies the corresponding Lean declarations.

To rebuild Paper 1 in `paper1_muat/`, run `pdflatex -halt-on-error main.tex`,
then `biber main`, followed by two more pdfLaTeX passes.
From `01_foundations/B_theory/`, run `lake build`, then
`lake env lean ../../05_papers/paper1_muat/Correspondence.lean` to check the
manuscript's correspondence with the pinned Lean libraries.

## Earlier manuscripts

The five earlier LaTeX manuscripts retain their original mathematical claims.

- [01 probe tomography](01_probe_tomography/main.tex)
- [02 symmetry collapse](02_symmetry_collapse/main.tex)
- [03 additive superposition](03_additive_superposition/main.tex)
- [04 compute leverage](04_compute_leverage/main.tex)
- [05 muat synthesis](05_muat_synthesis/main.tex)
