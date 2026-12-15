# Papers

| Paper | Scope | Status |
| --- | --- | --- |
| 1. The Behavioral Fingerprint — A Meta Universal Approximation Theorem | What probes reveal and when a hypernetwork can continuously generate weights | [Paper, 32 pages](paper1_muat/main.pdf) · [Source](paper1_muat/main.tex) · [Lean supplements](paper1_muat/proofs/README.md) |
| 2. What Can a Model Fingerprint Reconstruct? | Family transfer, executable weights, single-pass fidelity and editing | [Working draft](paper2_system/main.pdf) · [Manuscript](paper2_system/main.tex) · [Evidence and research guides](paper2_system/README.md) |
| 3. Workshop overview | Four-page overview of the theory and system | Planned for `paper3_workshop/` |

Paper 2 cites the [32-page version of Paper 1](https://github.com/maximus-powers/muat/blob/65c780d1eea76788a20a2559dbb6cd8545dd34c5/05_papers/paper1_muat/main.pdf) at `65c780d1` (manuscript commit `8c73f45c`). All section, result and equation numbers for Paper 1 refer to that version.

## Paper 1

Start with the half-turn on page 1. Two readings determine every output of a squared linear form with a unit weight vector in the plane. Can a hypernetwork choose a weight vector continuously as the line rotates?

- Section 2 separates observation, representation and selection error. For the compact problems defined there, Theorem 1 in Section 3 gives a criterion for matching the observation error. For every finite list of behaviors and every positive tolerance, one model in the family must admit a continuous choice of weights that approximates every blend within that tolerance.
- Section 4 asks what a fingerprint must distinguish. Section 4.5 compares copying and editing from the same probes. Appendix A gives weights for the two edits and the constrained copy.
- Section 5 gives exact probe and weight requirements on a Euclidean ball and computes the cost of one missing coordinate for mixtures when the readings determine the proportions. Section 6 gives the optimal sign choices for mixing squared linear forms.
- Section 7 asks how many rows a continuous factor needs and how extra readings change that number. Section 8 compares worst-case and average error for uniformly distributed directions.
- Section 9 covers related work and the scope of the Lean proofs. Section 10 gives checks to run before training. Appendix B counts probe rounds and working memory.

The [reading guide](../01_foundations/A_related_works/weight-synthesis.md) identifies prior work. The [design checks](../tooling/metrics/README.md) and [pilot calculation](../tooling/metrics/pilot-geometry.md) are separate from the mathematical claims in the paper.

### Build the paper

Run from the repository root with latexmk, pdfLaTeX and Biber. The timestamp fixes the PDF metadata for a rebuild with matching TeX packages.

```sh
cd 05_papers/paper1_muat
SOURCE_DATE_EPOCH=1797206400 FORCE_SOURCE_DATE=1 TZ=UTC \
  latexmk -norc -pdf \
  -pdflatex="pdflatex -no-shell-escape -interaction=nonstopmode -file-line-error -halt-on-error %O %S" \
  main.tex
```

### Check the proofs

The [quadratic factor proof](../01_foundations/B_theory/QuadraticWidth/README.md) and the [four supplements for Section 7.2](paper1_muat/proofs/README.md) use Lean 4.28.0. The supplements share the quadratic proof’s pinned dependencies. The [foundations](../01_foundations/B_theory/README.md) contain the Lean 4.16.0 results on finite mixtures, recovery and continuous selection.

The [earlier correspondence index](paper1_muat/Correspondence.lean) checks declarations from the foundations and three domain examples. To check that index, run the following from the repository root with the four Lean 4.16.0 packages.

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
