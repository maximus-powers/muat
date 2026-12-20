# Formal Lean Proofs for *The Behavioral Fingerprint*

This directory is the verification hub for [*The Behavioral Fingerprint: A Meta Universal Approximation Theorem*](../main.pdf). The machine-checked results span two Lean 4 packages:

1. **General-architecture framework ([`01_foundations/B_theory/ClassicalGeometry/`](../../../01_foundations/B_theory/ClassicalGeometry/README.md))** — Lean 4.16.0 (`mathlib` only).
2. **Substitution, comparison, multi-row width, and activation-width proofs ([`01_foundations/B_theory/QuadraticWidth/`](../../../01_foundations/B_theory/QuadraticWidth/README.md) + the six files in this directory)** — Lean 4.28.0 (`mathlib` + [`HamSandwich`](https://github.com/akopjan/math/tree/6c5739ee1dabf38d7e78e65fd31a6dc8c636856e/HamSandwich) at revision `6c5739ee1dabf38d7e78e65fd31a6dc8c636856e`, Apache-2.0).

All audited theorems compile with zero `sorry`s and depend only on Lean's three standard axioms (`propext`, `Classical.choice`, `Quot.sound`).

## Table 1: General-architecture theorems (`ClassicalGeometry`, Lean 4.16.0)

All declarations live in namespace `Muat.ClassicalGeometry` under [`01_foundations/B_theory/`](../../../01_foundations/B_theory/README.md).

| Paper section | Lean module(s) | Key verified declarations |
| --- | --- | --- |
| Sec. 2 (Behavioral quotient & finite-panel Yoneda restriction) | [ProbeNerve.lean](../../../01_foundations/B_theory/ClassicalGeometry/ProbeNerve.lean) | `probe_nerve_factor_iff`, `probe_nerve_iso_factor_iff`, `behavioral_quotient_descent`, `behavioral_class_eq_iff` |
| Sec. 3, Prop. 1 (Optimal slope-constrained recovery & Kan envelopes) | [OptimalRecovery.lean](../../../01_foundations/B_theory/ClassicalGeometry/OptimalRecovery.lean), [MetricEnvelopes.lean](../../../01_foundations/B_theory/ClassicalGeometry/MetricEnvelopes.lean) | `optimal_lipschitz_radius`, `exists_lipschitz_predictor_iff`, `fixed_panel_synthesis_iff`, `kan_midpoint_minimax_optimal` |
| Sec. 3, Cor. 1 (Finite-panel sufficiency on compact families) | [FinitePanel.lean](../../../01_foundations/B_theory/ClassicalGeometry/FinitePanel.lean), [CompactFamily.lean](../../../01_foundations/B_theory/ClassicalGeometry/CompactFamily.lean) | `compact_family_finite_panel`, `compact_metric_family_finite_panel`, `general_compact_muat` |
| Sec. 4.2 (Metric anchor indexing, spectral bridges & pullback geometry) | [Probes.lean](../../../01_foundations/B_theory/ClassicalGeometry/Probes.lean), [Bridge.lean](../../../01_foundations/B_theory/ClassicalGeometry/Bridge.lean), [Pullback.lean](../../../01_foundations/B_theory/ClassicalGeometry/Pullback.lean) | `net_probe_resolution`, `noisy_net_fiber_diameter`, `gh_of_aligned_anchors`, `spectralBridge_orthogonal_pullback`, `pullback_null_iff` |
| Sec. 6, Thm. 3 / MUAT (Finite-mixture equivalence & decoder transfer) | [Mixture.lean](../../../01_foundations/B_theory/ClassicalGeometry/Mixture.lean), [DecoderTransfer.lean](../../../01_foundations/B_theory/ClassicalGeometry/DecoderTransfer.lean) | `finite_mixtures_iff`, `fixed_mixture_iff`, `two_probe_decoder_synthesis`, `uniform_decoder_pullback` |
| Sec. 2 & 6.1 (Planar quadratic monodromy & exact bypass) | [QuadraticGauge.lean](../../../01_foundations/B_theory/ClassicalGeometry/QuadraticGauge.lean) | `quadratic_three_probe_identifiability`, `quadratic_circle_monodromy_obstruction`, `quadratic_three_unit_exact_bypass` |
| Sec. 6 (Smooth scalar activations & two-token attention synthesis) | [SmoothSynthesis.lean](../../../01_foundations/B_theory/ClassicalGeometry/SmoothSynthesis.lean), [TanhReadout.lean](../../../01_foundations/B_theory/ClassicalGeometry/TanhReadout.lean), [SiluReadout.lean](../../../01_foundations/B_theory/ClassicalGeometry/SiluReadout.lean), [GeluReadout.lean](../../../01_foundations/B_theory/ClassicalGeometry/GeluReadout.lean), [AttentionSynthesis.lean](../../../01_foundations/B_theory/ClassicalGeometry/AttentionSynthesis.lean) | `tanh_two_probe_synthesis`, `silu_two_probe_synthesis`, `gelu_two_probe_synthesis`, `softmax_attention_two_probe_synthesis` |
| Sec. 7.1, Prop. 5 (Continuous selection on convex strict error sets) | [ContinuousSelection.lean](../../../01_foundations/B_theory/ClassicalGeometry/ContinuousSelection.lean) | `convex_selection_iff`, `affine_selection_iff` |

## Table 2: Substitution, comparison, width, and activation bounds (`QuadraticWidth` + `proofs/`, Lean 4.28.0)

Pinned by [`01_foundations/B_theory/QuadraticWidth/lake-manifest.json`](../../../01_foundations/B_theory/QuadraticWidth/lake-manifest.json) with `HamSandwich` from [`akopjan/math`](https://github.com/akopjan/math/tree/6c5739ee1dabf38d7e78e65fd31a6dc8c636856e/HamSandwich) (rev `6c5739ee1dabf38d7e78e65fd31a6dc8c636856e`).

| Paper section | Lean file(s) | What Lean verifies | Key declarations |
| --- | --- | --- | --- |
| Sec. 4.1, Prop. 2 | [Substitution.lean](Substitution.lean) | Representation (`c = false`) and selection (`c = true`) substitution bounds for nonexpanding targets and equality for the within-family copy. | `Muat.Substitution.increase_le_copy`, `Muat.Substitution.increase_eq_copy` |
| Sec. 8.1, Thm. 5 & Sec. 9.1 | [Bounds.lean](../../../01_foundations/B_theory/QuadraticWidth/QuadraticWidth/Bounds.lean), [QuadraticWidth.lean](../../../01_foundations/B_theory/QuadraticWidth/QuadraticWidth.lean), [Audit.lean](../../../01_foundations/B_theory/QuadraticWidth/Audit.lean) | Sharp observation, representation, and continuous-selection radii for `r` bias-free squares with noisy gain and output cap, plus great-sphere zero and Lipschitz cap estimates (`killed_on_slice`, `small_output_near_zero`). | `Muat.QuadraticWidth.observation_radius`, `representation_radius`, `selection_radius`, `killed_on_slice`, `small_output_near_zero` |
| Sec. 8.2, Claim 8.2 | [Comparison.lean](Comparison.lean) | Largest reduction in continuous selection error over all output models when a richer fingerprint continuously determines the coarser one. | `Muat.Comparison.comparison`, `d_zero_of_section` |
| Sec. 8.2, Thm. 6 | [ScalarWidth.lean](ScalarWidth.lean), [SmoothWidth.lean](SmoothWidth.lean) | Exact row threshold `n - m + 1` for `1 ≤ m ≤ n` continuous scalar side readings (`ScalarWidth.lean`) and continuity/exactness of the division-free factor (`SmoothWidth.lean`). | `Muat.QuadraticWidth.SideInformation.exact_threshold`, `SmoothWidth.D_exact` |
| Sec. 8.2, Claim 8.4 | [NoiseWidth.lean](NoiseWidth.lean) | Exact row threshold for noisy linear activations `A u + e` in singular coordinates: only singular values strictly above the noise radius `η` save rows. | `Muat.QuadraticWidth.SideInformation.Noise.exact_threshold_ball`, `singular_threshold` |
| Sec. 8.3, Cor. 6 & FFN/GELU bounds | [ActivationWidth.lean](ActivationWidth.lean) | Corollary 6 lower bound (`1/2`) for any nondecreasing activation with `h ≤ n` units + biases and constant `1/2` attainment; exact ReLU realization (`0` error) for `h ≥ n + 1`; Transformer FFN block lower bound (`1/2`) for arbitrary coordinatewise activations with affine skip and `h < n`; exact Gaussian GELU uniform approximation to any `ε > 0` for `h ≥ n + 1`. | `Muat.ActivationWidth.monotone_width_lower`, `monotone_width_const_half`, `relu_width_exact`, `ffn_width_lower`, `gelu_width_approx` |

## Scope of formalization vs. paper-only analytic proofs

The formal proofs above cover the foundational behavioral-quotient, optimal-recovery, finite-panel, MUAT mixture, continuous-selection, substitution, comparison, quadratic-width, extra/noisy reading, and ReLU/monotone/GELU/FFN width theorems. The following manuscript results remain analytic paper proofs and are **not** formalized in Lean:

- **Theorems:** Theorem 1 (exact spectral ball sizing, Sec. 4.1), Theorem 2 (noisy storage length on convex hulls, Sec. 4.1), Theorem 4 (signed spanning-tree square mixing `cos²(π / 2m)`, Sec. 6.2), Theorem 7 (mean error integration `L⁻ʳ` over random lines, Sec. 9.1; only the local spherical-slice and Lipschitz cap estimates are in `QuadraticWidth.lean`), and Theorem 8 (quantifier order in finite testing, Sec. 9.2).
- **Lemmas:** Lemmas 1–7 (single-task excess, profile equivalence, Hausdorff transfer, single-example ridge equivalence, retained-base `Mt²/2` continuity, chart switching `Nr + (m-1)₊ ≥ k`, and three moving ReLU units).
- **Propositions:** Propositions 3, 4, 6, and 7 (disjoint mixtures, deferred linear queries, two-probe ReLU spline hypernetworks, and `1 + dim Y` parallel branches).
- **Corollaries & Claims:** Corollaries 2–5 (including the vector LoRA adapter corollary in Sec. 8.1), Claim 10.1 (weight-library blending across neighboring fingerprints), the free-observation case of Proposition 2, the general Schwarz-genus reduction on arbitrary compact bases `Y`, and multi-layer / attention-path depth extensions noted at the end of Section 8.3.

## Reproducing the full verification

Run the end-to-end verification script from the repository root (requires `elan` / `lake` and network access on first run to download the pinned `mathlib` caches for Lean 4.16.0 and 4.28.0):

```sh
bash 05_papers/behavioral-fingerprint-v2/proofs/verify.sh
```

`verify.sh` builds `ClassicalGeometry` (Lean 4.16.0), builds `QuadraticWidth` and runs `Audit.lean` (Lean 4.28.0), compiles all six supplement files with `-DwarningAsError=true`, and programmatically verifies that every audited theorem uses zero `sorry`s and only `propext`, `Classical.choice`, and `Quot.sound`.

### Manual Lean 4.28 check for all six supplement files

```sh
(
  set -e
  cd 01_foundations/B_theory/QuadraticWidth
  lake exe cache get
  lake build QuadraticWidth
  lake env lean Audit.lean
  lake env sh -eu <<'LEAN'
proofs="$PWD/../../../05_papers/behavioral-fingerprint-v2/proofs"
build="$PWD/.lake/build/paper1"
mkdir -p "$build"
export LEAN_PATH="$build:$LEAN_PATH"
for module in ScalarWidth SmoothWidth Comparison Substitution NoiseWidth ActivationWidth
do
  lean -j1 -DwarningAsError=true -R "$proofs" -o "$build/$module.olean" "$proofs/$module.lean"
done
LEAN
)
```

`ScalarWidth` is built before `SmoothWidth` and `NoiseWidth`, and `Comparison` before `Substitution`; `ActivationWidth` imports `QuadraticWidth` and Mathlib's real Gaussian distribution directly.
