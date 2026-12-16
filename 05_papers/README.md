# Papers

| Paper | Scope | Status |
| --- | --- | --- |
| 1. The Behavioral Fingerprint — A Meta Universal Approximation Theorem | When a network constructed from probe readings can match the best prediction from those readings | [Paper, 53 pages](paper1_muat/main.pdf) · [Source](paper1_muat/main.tex) · [Lean supplements](paper1_muat/proofs/README.md) |
| 2. Implemented system | Behavioral fingerprinting, weight decoding, and weight editing | Planned for `paper2_system/` after the Wave 3 weight-decoding study |
| 3. Workshop overview | Four-page overview of the theory and system | Planned for `paper3_workshop/` after the same study |

## Paper 1

Start with the half-turn on page 1. Two readings of a squared linear form with a unit weight vector in the plane preserve the uniform distance between any two such models. Can a hypernetwork choose a weight vector continuously as the line rotates?

- Section 2 separates observation, representation and selection error. For the compact problems defined there, Theorem 1 in Section 3 gives a criterion for matching the observation error. For every finite list of behaviors and every positive tolerance, one model in the family must admit a continuous choice of weights that approximates every blend within that tolerance. Page 4 states the uniform guarantee and page 6 gives its neural form, with fixed hidden features and generated output coefficients.
- Section 4 separates the prediction error from the extra error of constructing one model. Lemma 1 measures the latter by the distance to the entire set of optimal predictions under coordinate maximum loss. For a retained model, Section 4.3 bounds how much continuity can cost for small weight updates. Section 4.4 asks when agreement in behavior forces agreement in geometry and what that geometry lets us predict. With bounded features, no intercept and fixed positive ridge regularization on a mean loss, agreement on every single-example fit controls the discrepancy on arbitrary common samples. This section also measures how much cross-modal alignment a requested score needs. Section 4.5 compares copying and editing from the same probes. Appendix A gives weights for the two edits and the constrained copy.
- Section 5 gives exact probe and weight requirements on a Euclidean ball and computes the cost of one missing coordinate for mixtures when the readings determine the proportions. Section 6 gives the optimal sign choices for mixing squared linear forms.
- Section 7 shows when a fingerprint can replace the subject for subsequent requests, then prices extra readings in rows of a continuous factor. For a family of lines the same measurement count controls interpretation, the number of rows needed to construct a model, and switching among alternative rules. For absolute projections on the unit ball, two ReLU units suffice for each individual line in dimension n. As the line varies over all directions, a continuous choice from its projector needs n + 1 units even with biases. Three rotating ReLU units illustrate a separate obstruction from neuron permutations. A fourth unit removes it. For several moving subspaces, the required coordinate counts add even if a single nonlinear encoder sees all the inputs before the readout is requested.
- Section 8 asks what a finite test can reveal about a continuous rule. Fix a common sensitivity before choosing the tests and Theorem 7 recovers selection error. Allow that sensitivity to depend on the test and the same optimization recovers representation error. Corollary 7 computes the exact loss on the equally spaced lines from the opening example. Theorem 8 shows what sharing a code buys for independent uniform subspaces. With the same total number of real coordinates, joint encoding can improve the exponent of the mean error under a sensitivity limit. The average is over subspaces and the error is uniform in inputs and queries.
- Section 9 covers related work and the scope of the Lean proofs. Section 10 gives checks to run before training. Appendix B counts probe rounds and working memory. Appendix C proves the collision used for multiple subspaces.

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

The [quadratic factor proof](../01_foundations/B_theory/QuadraticWidth/README.md) and the [five supplements for Section 7.2](paper1_muat/proofs/README.md) use Lean 4.28.0. The supplements share the quadratic proof’s pinned dependencies. The [foundations](../01_foundations/B_theory/README.md) contain the Lean 4.16.0 results on finite mixtures, recovery and continuous selection.

The paper gives analytic proofs for the single-task identity, feature geometry, retained updates, ReLU networks, finite tests, and joint codes. The Lean supplements cover earlier results listed in Section 9.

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
