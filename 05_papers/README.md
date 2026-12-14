# Papers

| Paper | Scope | Status |
| --- | --- | --- |
| 1. From Observations to Weights | A Meta Universal Approximation Theorem, exact dimension and probe requirements, and limits of continuous weight selection | [Paper](paper1_muat/main.pdf) · [Source](paper1_muat/main.tex) · [Mathematical companion](paper1_muat/companion.pdf) · [Companion source](paper1_muat/companion.tex) |
| 2. Implemented system | Behavioral fingerprinting, weight decoding, and weight editing | Planned for `paper2_system/` after the Wave 3 weight-decoding study |
| 3. Workshop overview | Four-page overview of the theory and system | Planned for `paper3_workshop/` after the same study |

## Paper 1

Start with the half-turn on page 1. Section 3 characterizes universal continuous weight generation through finite mixtures. Sections 4 and 5 determine what the observations can support. Section 6 computes exact size requirements for a Euclidean ball and gives a dimension test for mixtures, including the exact error of dropping one coordinate when the readings determine the proportions. Section 7 computes the exact cost of mixing squared linear forms and gives a maximum spanning tree algorithm. Sections 8 and 9 compare the continuous factor obstruction with its mean error. Section 10 shows why editing and copying can require different probes.

The [reading guide](../01_foundations/A_related_works/weight-synthesis.md) identifies prior work. The [design checks](../tooling/metrics/README.md) and [pilot calculation](../tooling/metrics/pilot-geometry.md) are separate from the mathematical claims in the paper. The companion has its own theorem numbering and a Lean index.

Build both documents in `paper1_muat/` with pdfLaTeX and Biber. The timestamp pins PDF metadata for a rebuild with matching TeX packages.

```sh
export SOURCE_DATE_EPOCH=1797206400 FORCE_SOURCE_DATE=1
for paper in main companion; do
  pdflatex -halt-on-error "$paper.tex" &&
  biber "$paper" &&
  pdflatex -halt-on-error "$paper.tex" &&
  pdflatex -halt-on-error "$paper.tex" || exit 1
done
```

The [quadratic proof](../01_foundations/B_theory/QuadraticWidth/README.md) has a separate Lean 4.28 toolchain. From the repository root run the following.

```sh
(cd 01_foundations/B_theory/QuadraticWidth && lake exe cache get && lake build QuadraticWidth && lake env lean Audit.lean)
```

The [Lean 4.16 correspondence file](paper1_muat/Correspondence.lean) audits the 167 public declarations in Appendix C. Its one private multiplication lemma is checked through the synthesis proof. The index includes the three domain examples. From the repository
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
