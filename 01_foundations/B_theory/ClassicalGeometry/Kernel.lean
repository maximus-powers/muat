import Mathlib.Analysis.InnerProductSpace.Projection
import Mathlib.Tactic

namespace Muat.ClassicalGeometry
open scoped BigOperators InnerProductSpace

section Hilbert
variable {E I : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Evaluation of a finite representer uses just its feature Gram matrix. -/
theorem representer_evaluation (s : Finset I) (φ : I → E) (c : I → ℝ) (p : I) :
    ⟪∑ i ∈ s, c i • φ i, φ p⟫_ℝ = ∑ i ∈ s, c i * ⟪φ i, φ p⟫_ℝ := by
  simp only [sum_inner, real_inner_smul_left]

theorem gram_energy (s : Finset I) (φ : I → E) (c : I → ℝ) :
    (∑ j ∈ s, c j * ∑ i ∈ s, c i * ⟪φ i, φ j⟫_ℝ) = ‖∑ i ∈ s, c i • φ i‖ ^ 2 := by
  rw [← real_inner_self_eq_norm_sq, inner_sum]
  simp only [real_inner_smul_right, representer_evaluation]

/-- Projection preserves all measurements in a feature subspace without increasing norm.
For a finite feature span, every admissible interpolant therefore has a representer
in the span of at most the same norm. -/
theorem projection_preserves_data (K : Submodule ℝ E) [HasOrthogonalProjection K] (w : E) :
    (∀ p : K, ⟪(orthogonalProjection K w : E), (p : E)⟫_ℝ = ⟪w, (p : E)⟫_ℝ) ∧
      ‖orthogonalProjection K w‖ ≤ ‖w‖ := by
  constructor
  · intro p
    have h := orthogonalProjection_inner_eq_zero w p p.property
    rw [inner_sub_left] at h
    exact (sub_eq_zero.mp h).symm
  · calc
      _ ≤ ‖orthogonalProjection K‖ * ‖w‖ := (orthogonalProjection K).le_opNorm w
      _ ≤ 1 * ‖w‖ := mul_le_mul_of_nonneg_right (orthogonalProjection_norm_le K) (norm_nonneg _)
      _ = _ := one_mul _

end Hilbert

section RankOne
variable {V : Type*} [AddCommGroup V] [Module ℝ V]

/-- Sherman-Morrison at the identity, written as an inverse for application to a vector. -/
theorem rank_one_inverse_apply (v : V →ₗ[ℝ] ℝ) (u x : V) (h : 1 + v u ≠ 0) :
    let applyUpdate := fun z : V => z + v z • u
    let undoUpdate := fun z : V => z - (v z / (1 + v u)) • u
    applyUpdate (undoUpdate x) = x ∧ undoUpdate (applyUpdate x) = x := by
  dsimp only
  simp only [map_add, map_sub, map_smul, smul_eq_mul]
  have e : v x - v x / (1 + v u) * v u = v x / (1 + v u) := by field_simp; ring
  have f : (v x + v x * v u) / (1 + v u) = v x := by field_simp; ring
  rw [e, f]
  exact ⟨sub_add_cancel _ _, add_sub_cancel_right _ _⟩

end RankOne
end Muat.ClassicalGeometry
