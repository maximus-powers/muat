# Papers

| Paper | Scope | Status |
| --- | --- | --- |
| 1. From Observations to Weights: A Meta Universal Approximation Theorem | Compact-family weight synthesis, sharp fixed-panel recovery and two explicit decoder constructions | [Manuscript](paper1_muat/main.tex) · [PDF](paper1_muat/main.pdf) · [Lean correspondence](paper1_muat/Correspondence.lean) |
| 2. What Can a Model Fingerprint Reconstruct? | Family transfer, executable weights, single-pass fidelity and editing | [Working draft](paper2_system/main.pdf) · [Manuscript](paper2_system/main.tex) · [Evidence and research guides](paper2_system/README.md) |
| 3. Workshop overview | Four-page overview of the theory and system | Planned for `paper3_workshop/` after the same study |

The [foundations reading guide](../01_foundations/A_related_works/README.md) traces the sources for Paper 1. The [formal geometry index](../01_foundations/B_theory/ClassicalGeometry/README.md) links the exact hypotheses for finite measurement, pullback kernels and spectral alignment. The manuscript's appendix identifies the corresponding Lean declarations.

To rebuild Paper 1 in `paper1_muat/`, run `pdflatex -halt-on-error main.tex`,
then `biber main`, followed by two more pdfLaTeX passes.
The correspondence index includes the three domain examples. From the repository
root, build the four pinned packages and check the index with their compiled libraries.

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
