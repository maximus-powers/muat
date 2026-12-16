import ClassicalGeometry.Kernel

namespace Muat.BehavioralRefinement

open Filter
open scoped InnerProductSpace

/-- A gap on even one domain outweighs the entire compilation budget. -/
theorem subspace_pareto_beats_best_single_subject {M N : ℕ} [NeZero M] [NeZero N]
    (L : Fin N → Fin M → ℝ) (best : Fin M → Fin N) (compiled : Fin M → ℝ)
    (δ ε : ℝ)
    (specialist : ∀ i m, L (best m) m ≤ L i m)
    (gap : ∀ i, ∃ m, L (best m) m + δ ≤ L i m)
    (fit : ∀ m, compiled m ≤ L (best m) m + ε)
    (budget : M * ε < δ) :
    ∀ i, ∑ m, compiled m < ∑ m, L i m := by
  intro i
  obtain ⟨m, hm⟩ := gap i
  have totalGap : δ ≤ ∑ j, (L i j - L (best j) j) := by
    refine (le_sub_iff_add_le'.mpr hm).trans ?_
    exact Finset.single_le_sum (f := fun j => L i j - L (best j) j)
      (fun j _ => sub_nonneg.mpr (specialist i j)) (Finset.mem_univ m)
  have totalFit := Finset.sum_le_sum (s := Finset.univ) (fun j _ => fit j)
  rw [Finset.sum_sub_distrib] at totalGap
  rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul] at totalFit
  linarith

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

noncomputable section

/-- The parameter is one at the larger endpoint. -/
def secant (A B : E) (γ : ℝ) : E := B + (γ - 1) • (B - A)

def critical (A B z : E) : ℝ := 1 + 2 * ⟪B - A, z - B⟫_ℝ / ‖B - A‖ ^ 2

def optimum (A B z : E) : ℝ := 1 + ⟪z - B, B - A⟫_ℝ / ‖B - A‖ ^ 2

theorem secant_error_decomposition (A B z : E) (γ : ℝ) :
    ‖secant A B γ - z‖ ^ 2 =
      ‖B - z‖ ^ 2 - 2 * (γ - 1) * ⟪B - A, z - B⟫_ℝ + (γ - 1) ^ 2 * ‖B - A‖ ^ 2 := by
  rw [norm_sub_rev, secant, ← sub_sub, norm_sub_sq_real, real_inner_smul_right,
    norm_smul, mul_pow, Real.norm_eq_abs, sq_abs, norm_sub_rev z B, real_inner_comm]
  ring

private theorem secant_factor (A B z : E) (hne : B ≠ A) (γ : ℝ) :
    ‖secant A B γ - z‖ ^ 2 - ‖B - z‖ ^ 2 =
      (γ - 1) * (γ - critical A B z) * ‖B - A‖ ^ 2 := by
  have h : ‖B - A‖ ≠ 0 := norm_ne_zero_iff.mpr (sub_ne_zero.mpr hne)
  rw [secant_error_decomposition, critical]
  field_simp
  ring

/-- Completing the square measures the exact cost of missing the optimum. -/
theorem secant_excess_error (A B z : E) (hne : B ≠ A) (γ : ℝ) :
    ‖secant A B γ - z‖ ^ 2 = ‖secant A B (optimum A B z) - z‖ ^ 2 +
      (γ - optimum A B z) ^ 2 * ‖B - A‖ ^ 2 := by
  have h : ‖B - A‖ ≠ 0 := norm_ne_zero_iff.mpr (sub_ne_zero.mpr hne)
  rw [secant_error_decomposition, secant_error_decomposition, optimum,
    real_inner_comm (B - A) (z - B)]
  field_simp
  ring

/-- Distinct endpoints suffice for divergence, even without positive alignment. -/
theorem secant_error_diverges (A B z : E) (hne : B ≠ A) :
    Tendsto (fun γ => ‖secant A B γ - z‖ ^ 2) atTop atTop := by
  have h : 0 < ‖B - A‖ ^ 2 := pow_pos (norm_sub_pos_iff.mpr hne) _
  have shift : Tendsto (fun γ : ℝ => γ - optimum A B z) atTop atTop := by
    simpa only [sub_eq_add_neg] using
      tendsto_atTop_add_const_right (atTop : Filter ℝ) (-optimum A B z) tendsto_id
  have square : Tendsto (fun γ => (γ - optimum A B z) ^ 2) atTop atTop :=
    (tendsto_pow_atTop (by decide : 2 ≠ 0)).comp shift
  apply tendsto_atTop_mono _ (square.atTop_mul_const h)
  intro γ
  rw [secant_excess_error A B z hne]
  exact le_add_of_nonneg_left (sq_nonneg _)

/-- The target is arbitrary, so it may include any curvature residual. -/
theorem secant_extrapolation_window_and_divergence (A B z : E)
    (align : 0 < ⟪B - A, z - B⟫_ℝ) :
    1 < critical A B z ∧
    (∀ γ, 1 < γ → γ < critical A B z → ‖secant A B γ - z‖ ^ 2 < ‖B - z‖ ^ 2) ∧
    ‖secant A B (critical A B z) - z‖ ^ 2 = ‖B - z‖ ^ 2 ∧
    (∀ γ, critical A B z < γ → ‖B - z‖ ^ 2 < ‖secant A B γ - z‖ ^ 2) ∧
    Tendsto (fun γ => ‖secant A B γ - z‖ ^ 2) atTop atTop := by
  have hne : B ≠ A := by rintro rfl; simp at align
  have h : 0 < ‖B - A‖ ^ 2 := pow_pos (norm_sub_pos_iff.mpr hne) _
  have hc : 1 < critical A B z := lt_add_of_pos_right _ (div_pos (by positivity) h)
  refine ⟨hc, ?_, ?_, ?_, secant_error_diverges A B z hne⟩
  · intro γ h₁ h₂
    apply sub_neg.mp
    rw [secant_factor A B z hne]
    exact mul_neg_of_neg_of_pos (mul_neg_of_pos_of_neg (sub_pos.mpr h₁) (sub_neg.mpr h₂)) h
  · apply sub_eq_zero.mp
    rw [secant_factor A B z hne, sub_self, mul_zero, zero_mul]
  · intro γ hγ
    apply sub_pos.mp
    rw [secant_factor A B z hne]
    exact mul_pos (mul_pos (sub_pos.mpr (hc.trans hγ)) (sub_pos.mpr hγ)) h

/-- Positive alignment puts the unique global minimizer inside the gain interval. -/
theorem secant_extrapolation_gain_and_curvature_cliff (A B z : E)
    (align : 0 < ⟪B - A, z - B⟫_ℝ) :
    1 < optimum A B z ∧ optimum A B z < critical A B z ∧
    ‖secant A B (optimum A B z) - z‖ ^ 2 < ‖B - z‖ ^ 2 ∧
    (∀ γ, γ ≠ optimum A B z →
      ‖secant A B (optimum A B z) - z‖ ^ 2 < ‖secant A B γ - z‖ ^ 2) := by
  have hne : B ≠ A := by rintro rfl; simp at align
  have h : 0 < ‖B - A‖ ^ 2 := pow_pos (norm_sub_pos_iff.mpr hne) _
  have inside : 1 < optimum A B z ∧ optimum A B z < critical A B z := by
    rw [optimum, real_inner_comm (B - A) (z - B), critical, mul_div_assoc]
    constructor <;> linarith only [div_pos align h]
  have window := secant_extrapolation_window_and_divergence A B z align
  refine ⟨inside.1, inside.2, window.2.1 _ inside.1 inside.2, ?_⟩
  intro γ hγ
  rw [secant_excess_error A B z hne γ]
  exact lt_add_of_pos_right _ (mul_pos (sq_pos_of_ne_zero (sub_ne_zero.mpr hγ)) h)

end

end Muat.BehavioralRefinement
