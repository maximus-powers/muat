import Mathlib.Data.Fintype.Pi
import MuatExtensions.Spec

noncomputable section

namespace Muat.Extensions

open scoped BigOperators

def midpointInteractionPred (p : ℝ × ℝ) : ℝ :=
  (1 : ℝ) / 2 + ((1 : ℝ) / 4) * (p.1 - p.2)

abbrev FiniteWithReplacementNoHitProbStmt : Prop :=
  ∀ {U : Type} [DecidableEq U] (pool motif : Finset U) (M : ℕ),
    motif ⊆ pool →
    0 < pool.card →
    let allTuples : Finset (Fin M → U) := Fintype.piFinset (fun _ : Fin M => pool)
    let missTuples : Finset (Fin M → U) :=
      allTuples.filter (fun t => ∀ m : Fin M, t m ∉ motif)
    missTuples.card = (pool.card - motif.card) ^ M ∧
    (missTuples.card : ℝ) / (allTuples.card : ℝ) =
      ((1 : ℝ) - (motif.card : ℝ) / (pool.card : ℝ)) ^ M

abbrev MidpointInteractionFloorSharpnessStmt : Prop :=
  (∀ (s u v : ℝ), (s = 1 ∨ s = -1) → 0 ≤ u → u ≤ 1 → 0 ≤ v → v ≤ 1 →
    0 ≤ coupledInteractionProb s u v ∧ coupledInteractionProb s u v ≤ 1) ∧
  max |midpointInteractionPred (1, 1) - coupledInteractionProb 1 1 1|
      |midpointInteractionPred (1, 1) - coupledInteractionProb (-1) 1 1| =
    (1 : ℝ) / 4 ∧
  max
    (((1 : ℝ) / 4) * ∑ k : Fin 4,
      |midpointInteractionPred (c1CornerGrid k) -
        coupledInteractionProb 1 (c1CornerGrid k).1 (c1CornerGrid k).2|)
    (((1 : ℝ) / 4) * ∑ k : Fin 4,
      |midpointInteractionPred (c1CornerGrid k) -
        coupledInteractionProb (-1) (c1CornerGrid k).1 (c1CornerGrid k).2|) =
    (49 : ℝ) / 256

abbrev TiedOrbitEquivariantSelectorAllOrNoneStmt : Prop :=
  ∀ {H : ℕ} (O : Finset (Fin H)) (score : Fin H → ℝ)
    (sel : (Fin H → ℝ) → Finset (Fin H)),
    (∀ i ∈ O, ∀ j ∈ O, score i = score j) →
    (∀ σ : Equiv.Perm (Fin H),
      (∀ k : Fin H, score (σ k) = score k) →
      ∀ i : Fin H, σ i ∈ sel score ↔ i ∈ sel score) →
    ((O ⊆ sel score ∨ Disjoint (sel score) O) ∧
     (O.card = 3 → (sel score ∩ O).card ≠ 2))

abbrev OneForwardQuerySingletonCollisionStmt : Prop :=
  ∀ {d : ℕ} (_hd : 2 ≤ d) (i₀ : Fin d) (q : Fin d → ℝ),
    ∃ (j₁ j₂ : Fin d) (c₁ c₂ : ℝ),
      j₁ ≠ j₂ ∧ (c₁ ≠ 0 ∨ c₂ ≠ 0) ∧
      (fun i : Fin d => ∑ j : Fin d, singletonMat i₀ j₁ c₁ i j * q j) =
        (fun i : Fin d => ∑ j : Fin d, singletonMat i₀ j₂ c₂ i j * q j)

end Muat.Extensions

end
