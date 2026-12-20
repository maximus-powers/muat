# Lean 4 Proof Hub for *The Behavioral Fingerprint*

This directory is the Paper-to-Lean proof map for [*The Behavioral Fingerprint: A Meta Universal Approximation Theorem*](../main.pdf). The machine-checked results span two Lake packages in this repository:

1. **General-architecture framework (`01_foundations/B_theory/ClassicalGeometry/`)** — Lean 4.16.0 (`mathlib` only), covering probe nerves, optimal recovery envelopes, finite panels, metric probe geometry, MUAT mixture characterization, quadratic gauges, smooth/attention readouts, and continuous selection.
2. **Substitution, comparison, and multi-row width bounds (`01_foundations/B_theory/QuadraticWidth/` + this directory)** — Lean 4.28.0 (`mathlib` + [`HamSandwich`](https://github.com/akopjan/math/tree/6c5739ee1dabf38d7e78e65fd31a6dc8c636856e/HamSandwich) at `akopjan/math` rev `6c5739ee1dabf38d7e78e65fd31a6dc8c636856e`, Apache-2.0), covering fingerprint substitution, the three sharp factor errors, comparison bounds, scalar/smooth side-information width thresholds, and noisy singular-coordinate thresholds.

Run the full automated build and `#print axioms` audit across both toolchains with [`verify.sh`](verify.sh).

---

## 1. General-Architecture Theorems (`ClassicalGeometry`, Lean 4.16.0)

Package: [`01_foundations/B_theory/`](../../../01_foundations/B_theory/README.md) ([`ClassicalGeometry/README.md`](../../../01_foundations/B_theory/ClassicalGeometry/README.md)). All declarations live in namespace `Muat.ClassicalGeometry`.

| Paper section | Lean module(s) | Key declarations |
| --- | --- | --- |
| **Sec. 2** — Behavioral quotient, probe nerve, and Yoneda restriction | [`ProbeNerve.lean`](../../../01_foundations/B_theory/ClassicalGeometry/ProbeNerve.lean) | `behavioral_quotient_descent`, `behavioral_readout_unique`, `probe_nerve_factor_iff`, `probe_nerve_faithful_iff`, `yoneda_identity_bijection` |
| **Sec. 3, Prop. 1** — Pairwise recovery and minimax envelopes | [`OptimalRecovery.lean`](../../../01_foundations/B_theory/ClassicalGeometry/OptimalRecovery.lean), [`MetricEnvelopes.lean`](../../../01_foundations/B_theory/ClassicalGeometry/MetricEnvelopes.lean) | `exists_lipschitz_predictor_iff`, `optimal_lipschitz_radius`, `fixed_panel_synthesis_iff`, `kan_envelopes_bracket`, `kan_midpoint_minimax_optimal` |
| **Sec. 3, Cor. 1** — Finite-panel sufficiency on compact families | [`FinitePanel.lean`](../../../01_foundations/B_theory/ClassicalGeometry/FinitePanel.lean), [`CompactFamily.lean`](../../../01_foundations/B_theory/ClassicalGeometry/CompactFamily.lean) | `compact_metric_family_finite_panel`, `compact_family_finite_panel` |
| **Sec. 4.2** — Net resolution, noisy fibers, anchor alignment, and binary transcripts | [`Probes.lean`](../../../01_foundations/B_theory/ClassicalGeometry/Probes.lean), [`Bridge.lean`](../../../01_foundations/B_theory/ClassicalGeometry/Bridge.lean), [`Pullback.lean`](../../../01_foundations/B_theory/ClassicalGeometry/Pullback.lean) | `net_probe_resolution`, `noisy_net_fiber_diameter`, `gh_of_aligned_anchors`, `binary_transcript_capacity` |
| **Sec. 6, Thm. 3 (MUAT)** — Finite-mixture equivalence and decoder transfer | [`Mixture.lean`](../../../01_foundations/B_theory/ClassicalGeometry/Mixture.lean), [`DecoderTransfer.lean`](../../../01_foundations/B_theory/ClassicalGeometry/DecoderTransfer.lean) | `fixed_mixture_iff`, `finite_mixtures_iff` |
| **Sec. 2 & 6.1** — Quadratic gauge identifiability, half-turn monodromy, and three-unit bypass | [`QuadraticGauge.lean`](../../../01_foundations/B_theory/ClassicalGeometry/QuadraticGauge.lean) | `quadratic_three_probe_identifiability`, `quadratic_circle_monodromy_obstruction`, `quadratic_three_unit_exact_bypass` |
| **Sec. 6** — Smooth activation and two-token attention synthesis | [`SmoothSynthesis.lean`](../../../01_foundations/B_theory/ClassicalGeometry/SmoothSynthesis.lean), [`TanhReadout.lean`](../../../01_foundations/B_theory/ClassicalGeometry/TanhReadout.lean), [`SiluReadout.lean`](../../../01_foundations/B_theory/ClassicalGeometry/SiluReadout.lean), [`GeluReadout.lean`](../../../01_foundations/B_theory/ClassicalGeometry/GeluReadout.lean), [`AttentionSynthesis.lean`](../../../01_foundations/B_theory/ClassicalGeometry/AttentionSynthesis.lean) | `tanh_two_probe_synthesis`, `silu_two_probe_synthesis`, `gelu_two_probe_synthesis`, `softmax_attention_two_probe_synthesis` |
| **Sec. 7.1, Prop. 5** — Convex and affine continuous selection | [`ContinuousSelection.lean`](../../../01_foundations/B_theory/ClassicalGeometry/ContinuousSelection.lean) | `convex_selection_iff`, `affine_selection_iff` |

---

## 2. Substitution, Comparison, and Multi-Row Width Bounds (`QuadraticWidth` + Supplements, Lean 4.28.0)

Package: [`01_foundations/B_theory/QuadraticWidth/`](../../../01_foundations/B_theory/QuadraticWidth/README.md) ([`lake-manifest.json`](../../../01_foundations/B_theory/QuadraticWidth/lake-manifest.json) pins `mathlib` and [`HamSandwich`](https://github.com/akopjan/math/tree/6c5739ee1dabf38d7e78e65fd31a6dc8c636856e/HamSandwich) at `akopjan/math` rev `6c5739ee1dabf38d7e78e65fd31a6dc8c636856e`).

| Paper section | Lean file(s) | Key declarations |
| --- | --- | --- |
| **Sec. 4.1, Prop. 2** — Fingerprint substitution (representation and selection) | [`Substitution.lean`](Substitution.lean) | `Muat.Substitution.increase_le_copy`, `Muat.Substitution.increase_eq_copy` |
| **Sec. 8.1, Thm. 5** — Three sharp errors for a quadratic factor and local slice estimates | [`QuadraticWidth/Bounds.lean`](../../../01_foundations/B_theory/QuadraticWidth/QuadraticWidth/Bounds.lean), [`QuadraticWidth.lean`](../../../01_foundations/B_theory/QuadraticWidth/QuadraticWidth.lean), [`Audit.lean`](../../../01_foundations/B_theory/QuadraticWidth/Audit.lean) | `Muat.QuadraticWidth.observation_radius`, `representation_radius`, `selection_radius`, `killed_on_slice`, `small_output_near_zero` |
| **Sec. 8.2, Claim 8.2** — Largest selection-error saving from a richer fingerprint | [`Comparison.lean`](Comparison.lean) | `Muat.Comparison.model_gap_le`, `model_gap_eq`, `target_gap_le`, `target_gap_eq`, `comparison` |
| **Sec. 8.2, Thm. 6** — Scalar side-information width threshold and division-free construction | [`ScalarWidth.lean`](ScalarWidth.lean), [`SmoothWidth.lean`](SmoothWidth.lean) | `Muat.QuadraticWidth.SideInformation.antipodal_zero`, `killed_direction_with_scalars`, `unit_error`, `exact_threshold`; `SmoothWidth.continuous_D`, `D_exact` |
| **Sec. 8.2, Claim 8.4** — Noisy activations in singular coordinates | [`NoiseWidth.lean`](NoiseWidth.lean) | `Muat.QuadraticWidth.SideInformation.Noise.exact_threshold_ball`, `singular_threshold`, `orthogonal_iff` |

In [`Substitution.lean`](Substitution.lean), `c = false` allows arbitrary weight assignments (representation) and `c = true` requires continuous rules (selection). The declarations `increase_le_copy` and `increase_eq_copy` prove the upper bound and attaining within-family copy instance for infima over admissible uniform error bounds.

---

## 3. Paper-Only Analytic Proofs (Not Formalized in Lean)

The following results in [`main.pdf`](../main.pdf) are proved analytically in the manuscript and are outside the current Lean formalization scope:

- **Theorems 1, 2, 4, 7, 8** (spectral ball sizing, noisy storage length on convex hulls, signed spanning tree orientation $\cos^2(\frac{\pi}{2m})$, mean error $L^{-r}$ over random tasks, and quantifier order in finite testing).
- **Lemmas 1–7** (single-task excess, profile equivalence, Hausdorff transfer of bounded linear readouts, single-example ridge equivalence, retained-base $Mt^2/2$ update continuity, and Section 8.3 chart-switching / cyclic neuron-order / ReLU, GELU, and Transformer FFN width bounds).
- **Propositions 3, 4, 6, 7** (disjoint mixtures, deferred linear queries, two-probe reconstruction vs. edit spline hypernetworks, and $1 + \dim Y$ parallel branches).
- **Corollaries 2–6** (including LoRA factor updates in Corollary 5 and sharp ReLU width $k + 1$ in Corollary 6).
- **Claim 10.1** (blending weights across neighboring fingerprints), as well as the free-observation maximum-norm recovery extension, singular value decomposition, intervention error calculation, and smoothness arguments noted in Section 10.

---

## 4. Verification Instructions

### Automated full check (recommended)

From the repository root (with `elan` and `lake` installed; first run downloads the pinned mathlib caches for Lean 4.16.0 and Lean 4.28.0):

```sh
bash 05_papers/behavioral-fingerprint-v2/proofs/verify.sh
```

`verify.sh` builds `ClassicalGeometry` (Lean 4.16.0), builds `QuadraticWidth` and runs `Audit.lean` (Lean 4.28.0), compiles all five Lean 4.28.0 supplements with `-DwarningAsError=true`, runs `#print axioms` on all tracked theorems, and fails if `sorryAx` or any non-standard axiom outside `{propext, Classical.choice, Quot.sound}` appears.

### Manual Lean 4.28.0 supplement check

To compile just the five supplement files manually from the repository root:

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

`ScalarWidth` is compiled before `SmoothWidth` and `NoiseWidth`, and `Comparison` before `Substitution`. With `$PWD/.lake/build/paper1` on `LEAN_PATH` inside `lake env`, any supplement module can be imported directly to inspect axioms:

```lean
import Substitution
#print axioms Muat.Substitution.increase_le_copy
#print axioms Muat.Substitution.increase_eq_copy
```
