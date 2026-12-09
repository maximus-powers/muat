import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Module.LinearMap.Defs
import Mathlib.Algebra.Module.Pi
import Mathlib.Data.Real.Basic
import Mathlib.Data.Real.Sqrt
import Mathlib.Data.Set.Basic
import Mathlib.Topology.MetricSpace.Pseudo.Defs
import ProbeTomography.Spec

noncomputable section

namespace Muat.ComputeLeverage

open scoped BigOperators
open Muat.ProbeTomography

def l2DistSq {N : ℕ} (u w : Fin N → ℝ) : ℝ :=
  ∑ i : Fin N, (u i - w i) ^ 2

def l2Dist {N : ℕ} (u w : Fin N → ℝ) : ℝ :=
  Real.sqrt (l2DistSq u w)

def stdBasisVec {N : ℕ} (j : Fin N) : Fin N → ℝ :=
  fun i => if i = j then 1 else 0

def firstOrderProbeMetricSq {M k : ℕ} (wProbe : Fin M → ℝ) (J : Fin M → Fin k → ℝ)
    (v : Fin k → ℝ) : ℝ :=
  ∑ m : Fin M, wProbe m * (∑ i : Fin k, J m i * v i) ^ 2

abbrev SubspaceBreakEvenLawStmt : Prop :=
  (∀ {N K : ℕ} (θ₀ : Fin N → ℝ) (U : (Fin K → ℝ) →ₗ[ℝ] (Fin N → ℝ))
    (ψ : (Fin K → ℝ) → (Fin K → ℝ)),
    ψ 0 = 0 →
    (fun i => θ₀ i + U (ψ 0) i) = θ₀) ∧
  (∀ (A b c Nruns : ℝ),
    0 < A → 0 < Nruns →
    (A + Nruns * c < Nruns * b ↔ (0 < b - c ∧ A / (b - c) < Nruns)))

abbrev SubspaceNoiseAndProbeMetricStmt : Prop :=
  (∀ {k N : ℕ}, k ≤ N →
    ∀ (V : Fin k → Fin N → ℝ) (σ : ℝ),
    (∀ i j : Fin k, dotVec (V i) (V j) = if i = j then 1 else 0) →
    (∑ i : Fin k, ∑ n : Fin N, (V i n) ^ 2 * σ ^ 2) = (k : ℝ) * σ ^ 2 ∧
    (k : ℝ) * σ ^ 2 ≤ (N : ℝ) * σ ^ 2) ∧
  (∀ {M k : ℕ} (wProbe : Fin M → ℝ) (J : Fin M → Fin k → ℝ) (v : Fin k → ℝ)
    (ρ γ H errOffFirst errActual : ℝ),
    0 ≤ ρ → 0 < γ → 0 ≤ H →
    firstOrderProbeMetricSq wProbe J v ≤ ρ ^ 2 →
    γ * errOffFirst ≤ Real.sqrt (firstOrderProbeMetricSq wProbe J v) →
    errActual ≤ errOffFirst + ((1 : ℝ) / 2) * H * (∑ i : Fin k, (v i) ^ 2) →
    errActual ≤ ρ / γ + ((1 : ℝ) / 2) * H * (∑ i : Fin k, (v i) ^ 2))

abbrev SubspaceApproximationFloorStmt : Prop :=
  (∀ {K' N : ℕ}, K' < N →
    ∀ U : (Fin K' → ℝ) →ₗ[ℝ] (Fin N → ℝ),
      ∃ v : Fin N → ℝ,
        (∑ i : Fin N, (v i) ^ 2) = 1 ∧
        ∀ c : Fin K' → ℝ, 1 ≤ l2Dist v (U c)) ∧
  (∀ {N : ℕ}, 2 ≤ N →
    ∀ j : Fin N,
      ∃ w : Fin N → ℝ,
        (∑ i : Fin N, w i) = 0 ∧
        l2DistSq (stdBasisVec j) w = 1 / (N : ℝ)) ∧
  (∀ {K' N : ℕ}, 0 < N → K' ≤ N →
    ∀ U : (Fin K' → ℝ) →ₗ[ℝ] (Fin N → ℝ),
      ∃ j : Fin N, ∀ c : Fin K' → ℝ,
        1 - (K' : ℝ) / (N : ℝ) ≤ l2DistSq (stdBasisVec j) (U c)) ∧
  (∀ {N : ℕ} {Behav : Type} [PseudoMetricSpace Behav]
    (RB : (Fin N → ℝ) → Behav) (θ₀ : Fin N → ℝ)
    (Vset Wadm : Set (Fin N → ℝ)) (B α : ℝ),
    Wadm.Nonempty → 0 ≤ B → 0 ≤ α →
    (∃ v ∈ Vset, ∀ w ∈ Wadm, B ≤ l2Dist v w) →
    (∀ v ∈ Vset, ∀ w ∈ Wadm, α * l2Dist v w ≤ dist (RB (θ₀ + v)) (RB (θ₀ + w))) →
    ∃ v ∈ Vset, ∀ w ∈ Wadm, α * B ≤ dist (RB (θ₀ + v)) (RB (θ₀ + w)))

end Muat.ComputeLeverage
