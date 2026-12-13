import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.LinearAlgebra.Matrix.DotProduct
import Mathlib.Tactic

/-! Local geometry of a behavioral realization and orthogonal alignment of finite anchors. -/

namespace Muat.ClassicalGeometry

open Matrix
open scoped Matrix Topology

variable {p n : ℕ}
local notation "Mat" => fun m n : ℕ => Matrix (Fin m) (Fin n) ℝ

/-- The inner product after applying a Jacobian is the form represented by its Gram matrix. -/
theorem pullback_inner (J : Mat p n) (v w : Fin n → ℝ) :
    dotProduct v ((Jᵀ * J).mulVec w) = dotProduct (J.mulVec v) (J.mulVec w) := by
  rw [← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec, Matrix.vecMul_transpose]

/-- A behavioral pullback can be singular even when the ambient parameter metric is definite. -/
theorem pullback_null_iff (J : Mat p n) (v : Fin n → ℝ) :
    (Jᵀ * J).mulVec v = 0 ↔ J.mulVec v = 0 := by
  constructor
  · intro h
    apply dotProduct_self_eq_zero.mp
    rw [← pullback_inner, h]
    simp
  · intro h
    rw [← Matrix.mulVec_mulVec, h, Matrix.mulVec_zero]

/-- A tangent to a smooth curve along which the realization is locally constant is invisible. -/
theorem realization_gauge_tangent {E B : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup B] [NormedSpace ℝ B] {F : E → B} {J : E →L[ℝ] B}
    {γ : ℝ → E} {t : ℝ} {v : E} {b : B}
    (hf : HasFDerivAt F J (γ t)) (hc : HasDerivAt γ v t)
    (hg : F ∘ γ =ᶠ[𝓝 t] fun _ => b) : J v = 0 := by
  have hd := (hf.comp_hasDerivAt t hc).congr_of_eventuallyEq hg.symm
  exact hd.unique (hasDerivAt_const t b)

/-- The gauge directions exhaust the kernel if they span with a detectable transverse space. -/
theorem pullback_gauge_exact_of_transverse (J : Mat p n) (G T : Submodule ℝ (Fin n → ℝ))
    (hG : ∀ g ∈ G, J.mulVec g = 0)
    (hspan : ∀ v, ∃ g ∈ G, ∃ t ∈ T, v = g + t)
    (hT : ∀ t ∈ T, J.mulVec t = 0 → t = 0)
    (v : Fin n → ℝ) : (Jᵀ * J).mulVec v = 0 ↔ v ∈ G := by
  rw [pullback_null_iff]
  constructor
  · intro hv
    obtain ⟨g, hg, t, ht, rfl⟩ := hspan v
    have ht0 : J.mulVec t = 0 := by simpa [Matrix.mulVec_add, hG g hg] using hv
    simpa [hT t ht ht0] using hg
  · exact hG v

/-- The projection (x,y) ↦ x annihilates a unit parameter direction even with trivial gauge. -/
theorem projection_has_extra_null_direction :
    ∃ (J : Mat 1 2) (v : Fin 2 → ℝ), (Jᵀ * J).mulVec v = 0 ∧
      v ∉ (⊥ : Submodule ℝ (Fin 2 → ℝ)) ∧ dotProduct v v = 1 := by
  refine ⟨![![1,0]], ![0,1], (pullback_null_iff _ _).2 ?_, ?_, ?_⟩
  · ext i
    fin_cases i
    norm_num [Matrix.mulVec, dotProduct, Fin.sum_univ_two]
  · intro h
    have hv : (![0,1] : Fin 2 → ℝ) = 0 := h
    have := congrFun hv 1
    norm_num at this
  · norm_num [dotProduct, Fin.sum_univ_two]

/-- Orthogonal alignment of the columns preserves the inner products of every pair of rows. -/
theorem orthogonal_alignment_gram (X : Mat p n) (Q : Mat n n) (hQ : Q * Qᵀ = 1) :
    (X * Q) * (X * Q)ᵀ = X * Xᵀ := by
  rw [Matrix.transpose_mul]
  calc
    _ = X * (Q * Qᵀ) * Xᵀ := by simp only [Matrix.mul_assoc]
    _ = _ := by simp [hQ]

/-- The sum of the pairwise inner products of corresponding anchor rows. -/
def alignmentScore (X Y : Mat p n) : ℝ := ∑ i, dotProduct (X i) (Y i)

/-- The squared residual of aligning the columns of X with those of Y. -/
def alignmentResidual (X Y : Mat p n) (Q : Mat n n) : ℝ :=
  ∑ i, ∑ j, ((X * Q) i j - Y i j) ^ 2

/-- The orthogonal Procrustes objective is a constant minus twice the alignment score. -/
theorem procrustes_residual_identity (X Y : Mat p n) (Q : Mat n n) (hQ : Q * Qᵀ = 1) :
    alignmentResidual X Y Q =
      alignmentScore X X + alignmentScore Y Y - 2 * alignmentScore (X * Q) Y := by
  have hrow (i : Fin p) : dotProduct ((X * Q) i) ((X * Q) i) = dotProduct (X i) (X i) :=
    congrArg (fun A : Mat p p => A i i) (orthogonal_alignment_gram X Q hQ)
  unfold alignmentResidual alignmentScore
  rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  rw [← hrow]
  simp only [dotProduct, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro j _
  ring

/-- Among orthogonal maps, improvement in squared residual is equivalent to improvement
in anchor correlation. This compares arbitrary candidates without selecting an optimizer. -/
theorem procrustes_order_iff (X Y : Mat p n) (Q R : Mat n n)
    (hQ : Q * Qᵀ = 1) (hR : R * Rᵀ = 1) :
    alignmentResidual X Y Q ≤ alignmentResidual X Y R ↔
      alignmentScore (X * R) Y ≤ alignmentScore (X * Q) Y := by
  rw [procrustes_residual_identity _ _ _ hQ, procrustes_residual_identity _ _ _ hR]
  constructor <;> intro h <;> linarith

end Muat.ClassicalGeometry
