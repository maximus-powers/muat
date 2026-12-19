# Lean supplements for The Behavioral Fingerprint

Sections 4.2 and 7.2 of [the paper](../main.pdf) ask how much a fingerprint can replace and what extra readings can save. The five files use Lean 4.28.0 and the dependencies pinned by [QuadraticWidth](../../../01_foundations/B_theory/QuadraticWidth/README.md).

| File | What Lean checks |
| --- | --- |
| [ScalarWidth.lean](ScalarWidth.lean) | The obstruction on attainable readings and the exact row threshold in Theorem 6 for 1 ≤ m ≤ n, using a separate construction. |
| [SmoothWidth.lean](SmoothWidth.lean) | Continuity and exactness of the division-free construction with the rows permuted. |
| [Comparison.lean](Comparison.lean) | The largest reduction in selection error over all output models when the richer fingerprint determines the original one. |
| [Substitution.lean](Substitution.lean) | Proposition 2 for representation and selection. It bounds the increase in uniform error for each nonexpanding target and output model and proves equality for the within-family copy. |
| [NoiseWidth.lean](NoiseWidth.lean) | The row threshold for noisy activations in singular coordinates. Only gains strictly above the noise radius count. |

In `Substitution.lean`, `c = false` allows arbitrary assignments and `c = true` requires continuous rules. The propositions `increase_le_copy` and `increase_eq_copy` give the upper bound and the attaining instance with infima over admissible uniform upper bounds. The free-observation case uses the paper’s maximum-norm recovery theorem. That case, the extension at zero infimum to arbitrary continuous transformations of the profile, the singular value decomposition, the intervention error calculation and smoothness are analytic arguments. Section 10 lists the scope of the formal proofs. The neighborhood result in Claim 10.1 is proved in the manuscript.

## Check all five files

Run the following block from the repository root with elan and Lake installed. The first build needs network access to fetch the pinned dependencies and mathlib cache. The [manifest](../../../01_foundations/B_theory/QuadraticWidth/lake-manifest.json) fixes the revisions of mathlib and HamSandwich.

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

The loop writes compiled modules under `.lake/build/paper1/`. It builds `ScalarWidth` first so that both `SmoothWidth` and `NoiseWidth` can import it. It builds `Comparison` before `Substitution`. For the latter, the following commands give a fresh import and report the dependencies of the main results when run from the same Lake environment with the build folder on `LEAN_PATH`.

```lean
import Substitution
#print axioms Muat.Substitution.increase_le_copy
#print axioms Muat.Substitution.increase_eq_copy
```
