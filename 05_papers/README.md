# Papers

| Paper | Scope | Status |
| --- | --- | --- |
| 1. From Observations to Weights: A Meta Universal Approximation Theorem | Compact-family weight synthesis, sharp recovery, code dimension and continuous factor selection | [Manuscript](https://github.com/maximus-powers/muat/blob/01af34c8daac80251c586d98ab74377e76d3f3ce/05_papers/paper1_muat/main.tex) · [PDF](https://github.com/maximus-powers/muat/blob/01af34c8daac80251c586d98ab74377e76d3f3ce/05_papers/paper1_muat/main.pdf) · [Lean correspondence](https://github.com/maximus-powers/muat/blob/01af34c8daac80251c586d98ab74377e76d3f3ce/05_papers/paper1_muat/Correspondence.lean) |
| 2. What Can a Model Fingerprint Reconstruct? | Family transfer, executable weights, single-pass fidelity and editing | [Working draft](paper2_system/main.pdf) · [Manuscript](paper2_system/main.tex) · [Evidence and research guides](paper2_system/README.md) |
| 3. Workshop overview | Four-page overview of the theory and system | Planned for `paper3_workshop/` after the same study |

Paper 2 cites the 24-page Paper 1 at `01af34c8`, linked above. Section, theorem and equation numbers refer to that revision. The [foundations reading guide](../01_foundations/A_related_works/README.md) traces the sources for Paper 1. The [formal geometry index](../01_foundations/B_theory/ClassicalGeometry/README.md) links the exact hypotheses for finite measurement, pullback kernels and spectral alignment.

To rebuild the cited manuscript, use `05_papers/paper1_muat/` at `01af34c8`.
Run `pdflatex -halt-on-error main.tex`,
then `biber main`, followed by two more pdfLaTeX passes.

The [legacy Lean correspondence index](paper1_muat/Correspondence.lean) on
this branch covers the earlier five-section manuscript and three domain
examples. To check that local index, build the four packages from the
repository root and use their compiled libraries.

```sh
for pkg in 0[1-4]_*/B_theory; do (cd "$pkg" && lake build) || exit 1; done
(
  cd 01_foundations/B_theory || exit 1
  lake env bash -c '
    for lib in ../../0[2-4]_*/B_theory/.lake/build/lib; do LEAN_PATH="$lib:$LEAN_PATH"; done
    export LEAN_PATH
    lean ../../05_papers/paper1_muat/Correspondence.lean
  '
)
```

## Earlier manuscripts

The five earlier LaTeX manuscripts retain their original mathematical claims.

- [01 probe tomography](01_probe_tomography/main.tex)
- [02 symmetry collapse](02_symmetry_collapse/main.tex)
- [03 additive superposition](03_additive_superposition/main.tex)
- [04 compute leverage](04_compute_leverage/main.tex)
- [05 muat synthesis](05_muat_synthesis/main.tex)
