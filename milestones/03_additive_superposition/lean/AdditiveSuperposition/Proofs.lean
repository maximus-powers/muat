import AdditiveSuperposition.Spec
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

namespace Muat.AdditiveSuperposition

open Muat.ProbeTomography

theorem separable_b2_linear_edit_positive_control : SeparableB2LinearEditPositiveControlStmt := by
  intro z q p
  simp only [sepB2Eval, bilinearSpec, bilinearL, Matrix.cons_val_zero, Matrix.cons_val_one,
    Matrix.head_cons]
  congr 1
  congr 1
  · congr 1; ring
  · congr 1; ring

theorem dual_mode_and_ordered_history : DualModeAndOrderedHistoryStmt := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro Θ Sig Behav R S θ₁ θ₂ h_fact h_ne h_req ⟨Dsig, h₁, h₂⟩
    have hS : S θ₁ = S θ₂ := h_fact θ₁ θ₂ h_req
    rw [hS] at h₁
    exact h_ne (h₁.symm.trans h₂)
  · intro n k delta h_zero θ
    funext i
    rw [h_zero θ]
    simp
  · refine ⟨by norm_num [editOpAddX, editOpAddXToY],
      by norm_num [editOpAddX, editOpAddXToY], ?_⟩
    intro h_eq
    have h2 : (editOpAddXToY (editOpAddX (0, 0))).2 = (editOpAddX (editOpAddXToY (0, 0))).2 :=
      congrArg Prod.snd h_eq
    norm_num [editOpAddX, editOpAddXToY] at h2
  · refine ⟨?_, by norm_num [editOpScale2, editOpScale3],
      by norm_num [editOpScale2, editOpScale3],
      by norm_num [editOpScale2, editOpScale3]⟩
    intro x
    simp [editOpScale2, editOpScale3]
    ring
  · intro δ₁ δ₂ z₀
    ring

theorem two_ray_single_subject_edit : TwoRaySingleSubjectEditStmt := by
  sorry

theorem bilinear_dense_single_subject_edit : BilinearDenseSingleSubjectEditStmt := by
  sorry

theorem axis_only_interaction_non_identifiability : AxisOnlyInteractionNonIdentifiabilityStmt := by
  sorry

theorem pre_tuning_jacobian_certificate : PreTuningJacobianCertificateStmt := by
  sorry

theorem optional_two_source_transplant : OptionalTwoSourceTransplantStmt := by
  sorry

end Muat.AdditiveSuperposition
