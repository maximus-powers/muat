import Mathlib.Tactic.FinCases
import Mathlib.Tactic.NormNum
import SymmetryCollapse.Spec

namespace Muat.SymmetryCollapse

open Muat.ProbeTomography

def cycle3Perm : Equiv.Perm (Fin 3) where
  toFun := ![1, 2, 0]
  invFun := ![2, 0, 1]
  left_inv := by intro i; fin_cases i <;> rfl
  right_inv := by intro i; fin_cases i <;> rfl

theorem pairwise_anchor_margin_refuted_d3 : PairwiseAnchorMarginRefutedD3Stmt := by
  refine ⟨![![0, 0], ![2, 0], ![1, 2]], ![![0, 0], ![1, -2], ![3, 0]], cycle3Perm, ?_, ?_, ?_⟩
  · intro h_eq
    have h0 : cycle3Perm 0 = (Equiv.refl (Fin 3)) 0 := congrArg (fun e => e 0) h_eq
    change (1 : Fin 3) = 0 at h0
    exact absurd h0 (by decide)
  · intro i j hij
    fin_cases i <;> fin_cases j
    all_goals
      try exact absurd hij (by decide)
    all_goals
      norm_num [dotVec, Fin.sum_univ_two, cycle3Perm]
  · intro i j hij
    fin_cases i <;> fin_cases j
    all_goals
      try exact absurd hij (by decide)
    all_goals
      norm_num [dotVec, Fin.sum_univ_two, cycle3Perm]

theorem voronoi_lap_uniqueness : VoronoiLAPUniquenessStmt := by
  sorry

theorem witness2_s2_collapse_and_gap4_lift : Witness2S2CollapseAndGap4LiftStmt := by
  sorry

theorem attention_head_gauge_scope : AttentionHeadGaugeScopeStmt := by
  sorry

theorem no_continuous_s2_quotient_section_2d : NoContinuousS2QuotientSection2DStmt := by
  sorry

end Muat.SymmetryCollapse
