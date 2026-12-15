# Lean supplements for The Behavioral Fingerprint

Section 7.2 of [the paper](../main.pdf) asks how much extra readings can reduce the error of a continuous weight generator. The four files use Lean 4.28.0 and the dependencies pinned by [QuadraticWidth](../../../01_foundations/B_theory/QuadraticWidth/README.md).

| File | What Lean checks |
| --- | --- |
| [ScalarWidth.lean](ScalarWidth.lean) | The obstruction on attainable readings and the exact row threshold in Theorem 5 for 1 ≤ m ≤ n, using a separate construction. |
| [SmoothWidth.lean](SmoothWidth.lean) | Continuity and exactness of the division-free construction with the rows permuted. |
| [Comparison.lean](Comparison.lean) | The largest reduction in selection error over all output models when the richer fingerprint determines the original one. |
| [NoiseWidth.lean](NoiseWidth.lean) | The row threshold for noisy activations in singular coordinates. Only gains strictly above the noise radius count. |

The singular value decomposition, intervention error calculation and smoothness argument are analytic steps in the paper. Section 9 lists the scope of the formal proofs.

## Check all four files

Run the following block from the repository root with elan and Lake installed. The first build needs network access to fetch the pinned dependencies and mathlib cache. The [manifest](../../../01_foundations/B_theory/QuadraticWidth/lake-manifest.json) fixes the revisions of mathlib and HamSandwich.

```sh
(
  set -e
  cd 01_foundations/B_theory/QuadraticWidth
  lake exe cache get
  lake build QuadraticWidth
  lake env sh -eu <<'LEAN'
proofs="$PWD/../../../05_papers/paper1_muat/proofs"
build="$PWD/.lake/build/paper1"
mkdir -p "$build"
export LEAN_PATH="$build:$LEAN_PATH"
for module in ScalarWidth SmoothWidth Comparison NoiseWidth
do
  lean -j1 -DwarningAsError=true -R "$proofs" -o "$build/$module.olean" "$proofs/$module.lean"
done
LEAN
)
```

The loop writes compiled modules under `.lake/build/paper1/`. It builds `ScalarWidth` first so that both `SmoothWidth` and `NoiseWidth` can import it. The files print the axiom dependencies of selected theorems during compilation.
