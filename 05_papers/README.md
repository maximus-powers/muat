# Papers

| Paper | Scope | Status |
| --- | --- | --- |
| 1. The Behavioral Fingerprint — A Meta Universal Approximation Theorem (`v2` core arc) | Consolidated core-arc manuscript: reversing approximation, three errors, finite mixtures, probe/storage/indexing geometry, reverse Platonic readout transfer, editing, and width–probe exchange laws | [Paper, 33 pages](behavioral-fingerprint-v2/main.pdf) · [Source](behavioral-fingerprint-v2/main.tex) · [Lean supplements](behavioral-fingerprint-v2/proofs/README.md) |
| 1a. The Behavioral Fingerprint (`v1` extended 75-page draft) | Extended 75-page draft preserving all 37 formal statements, Appendices A–D, and 118 references | [Paper, 75 pages](behavioral-fingerprint-v1/main.pdf) · [Source](behavioral-fingerprint-v1/main.tex) · [Lean supplements](behavioral-fingerprint-v1/proofs/README.md) |
| 1b. Joint Codes, Moving Matrices, and Rate-Distortion on Grassmannians | Companion draft: variable-rank moving matrices, basis-panel Gram certification, multi-block code pooling, and finite-bit Grassmannian messages (`02_behavioral_fingerprinting`, `03_weight_decoding`) | [Draft, 6 pages](subspace-code-pooling/main.pdf) · [Source](subspace-code-pooling/main.tex) |
| 1c. Equivariant Width, Erasure-Resilient Switching, and Undecidability | Companion draft: $G \le S_m$ Babson–Kozlov permutation width, erasure-resilient parallel branches and switching, retraction barriers, and two-probe undecidability (`01_foundations`, `03_weight_decoding`) | [Draft, 6 pages](topological-selection-barriers/main.pdf) · [Source](topological-selection-barriers/main.tex) |
| 1d. Metric Entropy, Adaptive Probing, and Working-Memory Schedules | Companion draft: doubling-space noisy fingerprint length, o-minimal Jacobian response rank, deferred model selection, sequential prefix-tree rounds, and bisection replay (`02_behavioral_fingerprinting`, `04_weight_editing`) | [Draft, 5 pages](noisy-storage-and-probing/main.pdf) · [Source](noisy-storage-and-probing/main.tex) |
| 2. Implemented system | Behavioral fingerprinting, weight decoding, and weight editing | Planned for `paper2_system/` after the Wave 3 weight-decoding study |
| 3. Workshop overview | Four-page overview of the theory and system | Planned for `paper3_workshop/` after the same study |

The earlier 32-page baseline remains at [`paper1_muat/`](paper1_muat/main.pdf) so existing cross-references and [`Correspondence.lean`](paper1_muat/Correspondence.lean) continue to resolve.

## Paper 1 (`behavioral-fingerprint-v2`)

Start with the two-page overview (*When the models become the data*) and the half-turn on page 3. Two readings determine every output and hidden inner product of a squared linear form in the plane, while preserving behavioral distances isometrically. Can a hypernetwork choose weights for a single square continuously as the line rotates?

- **Sections 1–2** reverse representation learning from data to models, connect finite probe panels to the Yoneda restriction, construct the quotient behavioral weight space $S_P(\Theta)$ across architectures and matched modalities, and separate observation, representation, and selection error ($E_{\mathrm{obs}} \le E_{\mathrm{rep}} \le E_{\mathrm{sel}}$).
- **Section 3** proves the Meta Universal Approximation Theorem (Theorem 1), derives its neural hypernetwork realization, and proves the exact signed-cycle cost of mixing squares (Theorem 2, $\cos^2(\frac{\pi}{2m})$), separating $(0, \tfrac12, \tfrac34)$ on three planar lines.
- **Section 4** develops noisy probe set-cover (Proposition 1), single-task excess (Lemma 1), fingerprint substitution for nonexpanding future uses (Proposition 2), exact spectral ball sizing (Theorem 3), noisy storage length on convex hulls (Theorem 4), deferred linear queries (Proposition 4), and $2(\delta+\rho)$ reference-fingerprint indexing and cross-modal calibration.
- **Section 5** approaches the Platonic Representation Hypothesis from behavior back to Gram geometry (Lemma 2), proving equivalence with Hausdorff transfer of bounded linear readouts (Lemma 3) and single-example ridge fits (Lemma 4) while isolating hidden internal interventions.
- **Section 6 and Appendix A** compare standalone synthesis with retained-base editing ($Mt^2/2$ update continuity bound, Lemma 5; probe reversal on two rays) and construct explicit $O(m^{-2})$ ReLU spline hypernetworks for two-probe edits (Proposition 6).
- **Section 7** establishes exchange laws between information and architecture via the Schwarz double-cover genus $k$: factor and LoRA thresholds (Theorem 5, Corollary 5), when extra probes replace rows and why the first scalar or any function of existing probes saves none (Theorem 6), $1 + \dim Y$ parallel branches (Proposition 7), $Nr + (m-1)_+ \ge k$ chart switching (Lemma 6), sharp ReLU width $k+1$ (Corollary 6), and cyclic neuron-order spare units (Lemma 7).
- **Sections 8–10** prove mean-error decay $L^{-r}$ and why random finite benchmarks miss topological failures (Theorem 7), characterize what finite tests certify before versus after bounding weight sensitivity (Theorem 8), review related work and Lean verification scope, and give pre-training design checks.

The [reading guide](../01_foundations/A_related_works/weight-synthesis.md) identifies prior work. The [design checks](../tooling/metrics/README.md) and [pilot calculation](../tooling/metrics/pilot-geometry.md) are separate from the mathematical claims in the paper.

### Build the manuscripts

```sh
cd 05_papers/behavioral-fingerprint-v2
bash build.sh
python3 examples.py
```

Each companion draft (`subspace-code-pooling/`, `topological-selection-barriers/`, `noisy-storage-and-probing/`) builds with `bash build.sh` in its directory, and `behavioral-fingerprint-v1/` additionally verifies `sha256sum -c SHA256SUMS`.

### Check the proofs

The [quadratic factor proof](../01_foundations/B_theory/QuadraticWidth/README.md) and the [five supplements](behavioral-fingerprint-v2/proofs/README.md) use Lean 4.28.0. The [foundations](../01_foundations/B_theory/README.md) contain the Lean 4.16.0 results on finite mixtures, recovery and continuous selection.

```sh
(
  set -e
  cd 01_foundations/B_theory/QuadraticWidth
  lake exe cache get
  lake build QuadraticWidth
  lake env sh -eu <<'LEAN'
proofs="$PWD/../../../05_papers/behavioral-fingerprint-v2/proofs"
build="$PWD/.lake/build/paper1"
mkdir -p "$build"
export LEAN_PATH="$build:$LEAN_PATH"
for module in ScalarWidth SmoothWidth Comparison Substitution NoiseWidth
do
  lean -j1 -DwarningAsError=true -R "$proofs" -o "$build/$module.olean" "$proofs/$module.lean"
done
LEAN
)
```

To check the [earlier correspondence index](paper1_muat/Correspondence.lean) with the four Lean 4.16.0 packages:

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
