import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring
import Mathlib.Topology.Order.IntermediateValue
import SymmetryCollapse.Spec

namespace Muat.SymmetryCollapse

open scoped BigOperators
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
  intro d p anchors δ hδ w π hw hπw
  by_contra h_ne
  have h_symm_ne : π.symm ≠ Equiv.refl (Fin d) := by
    intro h_eq
    apply h_ne
    have := congrArg Equiv.symm h_eq
    simpa using this
  have h1 := hw π h_ne
  have h2 := hπw π.symm h_symm_ne
  have h_neg :
      (∑ i : Fin d, dotVec (fun k => w (π i) k - w (π (π.symm i)) k) (anchors i)) =
      -(∑ i : Fin d, dotVec (fun k => w i k - w (π i) k) (anchors i)) := by
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl ?_
    intro i _
    simp only [Equiv.apply_symm_apply, dotVec, ← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl ?_
    intro k _
    ring
  linarith

private lemma midpoint_sq_sum_le (a b c : ℝ) :
    ((a + b) / 2 - a) ^ 2 + ((a + b) / 2 - b) ^ 2 ≤ (c - a) ^ 2 + (c - b) ^ 2 := by
  have hsq : 0 ≤ (c - (a + b) / 2) ^ 2 := sq_nonneg _
  nlinarith

theorem witness2_s2_collapse_and_gap4_lift : Witness2S2CollapseAndGap4LiftStmt := by
  intro z _hz
  dsimp only
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro p
    simp only [denseB1Eval, denseB1Lift, bilinearSpec, bilinearL, Fin.isValue,
      Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons,
      Matrix.cons_val_two, Matrix.cons_val_three, Matrix.cons_val_four, Matrix.tail_cons]
    congr 1
    congr 1
    · congr 1; ring
    · congr 1; ring
  · intro p
    simp only [denseB1Eval, denseB1Swap, denseB1Lift, bilinearSpec, bilinearL, Fin.isValue,
      Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons,
      Matrix.cons_val_two, Matrix.cons_val_three, Matrix.cons_val_four, Matrix.tail_cons]
    rw [add_comm (relu _)]
    congr 1
    congr 1
    · congr 1; ring
    · congr 1; ring
  · intro wCand
    simp_rw [← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun k _ => ?_
    exact midpoint_sq_sum_le (denseB1Lift z i k) (denseB1Swap (denseB1Lift z) i k) (wCand i k)
  · norm_num [denseB1Eval, denseB1Swap, denseB1Lift, matZero, relu]
  · norm_num [bilinearSpec, bilinearL, matZero, relu]
  · intro π h_ne
    have h01 : π 0 = 1 ∧ π 1 = 0 := by
      have h0 : π 0 = 0 ∨ π 0 = 1 := by
        generalize hx : π 0 = x
        fin_cases x <;> simp
      have h1 : π 1 = 0 ∨ π 1 = 1 := by
        generalize hx : π 1 = x
        fin_cases x <;> simp
      rcases h0 with h00 | h01
      · rcases h1 with h10 | h11
        · exfalso
          have := π.injective (h00.trans h10.symm)
          exact absurd this (by decide)
        · exfalso
          apply h_ne
          apply Equiv.ext
          intro x
          fin_cases x
          · exact h00
          · exact h11
      · rcases h1 with h10 | h11
        · exact ⟨h01, h10⟩
        · exfalso
          have := π.injective (h01.trans h11.symm)
          exact absurd this (by decide)
    rcases h01 with ⟨hπ0, hπ1⟩
    rw [Fin.sum_univ_two]
    simp only [hπ0, hπ1, dotVec, Fin.sum_univ_succ, Fin.sum_univ_zero,
      denseB1Lift, denseB1Anchors, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons]
    norm_num

theorem attention_head_gauge_scope : AttentionHeadGaugeScopeStmt := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro d WQ WK M Minv hM q k
    have hmat : (WQ * M) * (WK * Minv.transpose).transpose = WQ * WK.transpose := by
      rw [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.mul_assoc,
        ← Matrix.mul_assoc M Minv, hM, Matrix.one_mul]
    simp only [plainHeadLogit, hmat]
  · intro d R WQ WK M Minv hM hMR q k
    have hmat : (WQ * M) * R * (WK * Minv.transpose).transpose = WQ * R * WK.transpose := by
      rw [Matrix.transpose_mul, Matrix.transpose_transpose,
        Matrix.mul_assoc WQ M R, hMR, ← Matrix.mul_assoc WQ R M,
        Matrix.mul_assoc (WQ * R) M, ← Matrix.mul_assoc M Minv, hM, Matrix.one_mul]
    simp only [ropeHeadLogit, hmat]
  · dsimp only
    refine ⟨?_, ?_, ?_⟩
    · ext i j
      fin_cases i <;> fin_cases j <;> norm_num [Matrix.mul_apply, Fin.sum_univ_two]
    · norm_num [ropeHeadLogit, Matrix.mul_apply, Matrix.transpose_apply, Fin.sum_univ_two]
    · norm_num [ropeHeadLogit, Matrix.mul_apply, Matrix.transpose_apply, Fin.sum_univ_two]
  · intro d R WQ WK q k
    refine ⟨?_, ?_⟩
    · have hmat : (-WQ) * R * (-WK).transpose = WQ * R * WK.transpose := by
        simp [Matrix.transpose_neg, Matrix.neg_mul, Matrix.mul_neg]
      simp only [ropeHeadLogit, hmat]
    · ext i j
      simp

theorem no_continuous_s2_quotient_section_2d : NoContinuousS2QuotientSection2DStmt := by
  rintro ⟨sel, h_cont, h_sym, h_or⟩
  let u : ℝ → ℝ × ℝ := fun t => (1 - 2 * t, t * (1 - t))
  let p : ℝ → (ℝ × ℝ) × (ℝ × ℝ) := fun t => (u t, (-(u t).1, -(u t).2))
  let φ : ℝ → ℝ := fun t => (sel (p t)).1.1 * (u t).1 + (sel (p t)).1.2 * (u t).2
  have hu1 : Continuous (fun t : ℝ => 1 - 2 * t) :=
    continuous_const.sub (continuous_const.mul continuous_id)
  have hu2 : Continuous (fun t : ℝ => t * (1 - t)) :=
    continuous_id.mul (continuous_const.sub continuous_id)
  have hu_cont : Continuous u := hu1.prod_mk hu2
  have hp_cont : Continuous p :=
    hu_cont.prod_mk ((continuous_fst.comp hu_cont).neg.prod_mk (continuous_snd.comp hu_cont).neg)
  have hφ_cont : Continuous φ := by
    have hs1 : Continuous (fun t => (sel (p t)).1) := continuous_fst.comp (h_cont.comp hp_cont)
    exact ((continuous_fst.comp hs1).mul (continuous_fst.comp hu_cont)).add
      ((continuous_snd.comp hs1).mul (continuous_snd.comp hu_cont))
  have hN_pos : ∀ t : ℝ, 0 < (u t).1 ^ 2 + (u t).2 ^ 2 := by
    intro t
    by_cases ht : 1 - 2 * t = 0
    · have hhalf : t = (1 : ℝ) / 2 := by linarith
      dsimp [u]
      rw [hhalf]
      norm_num
    · have hsq : 0 < (1 - 2 * t) ^ 2 := sq_pos_of_ne_zero ht
      have hsq2 : 0 ≤ (t * (1 - t)) ^ 2 := sq_nonneg _
      dsimp [u]
      linarith
  have hφ_ne : ∀ t : ℝ, φ t ≠ 0 := by
    intro t
    have hpos := hN_pos t
    rcases h_or (u t) (-(u t).1, -(u t).2) with h1 | h2
    · have hval : φ t = (u t).1 ^ 2 + (u t).2 ^ 2 := by
        dsimp [φ, p]
        rw [h1]
        ring
      linarith
    · have hval : φ t = -((u t).1 ^ 2 + (u t).2 ^ 2) := by
        dsimp [φ, p]
        rw [h2]
        ring
      linarith
  have hp01 : sel (p 1) = sel (p 0) := by
    have hp0 : p 0 = ((1, 0), (-1, 0)) := by norm_num [p, u]
    have hp1 : p 1 = ((-1, 0), (1, 0)) := by norm_num [p, u]
    rw [hp1, hp0, h_sym (-1, 0) (1, 0)]
  have hφ1 : φ 1 = -φ 0 := by
    dsimp [φ]
    rw [hp01]
    have hu0 : u 0 = (1, 0) := by norm_num [u]
    have hu1 : u 1 = (-1, 0) := by norm_num [u]
    rw [hu0, hu1]
    ring
  rcases lt_or_gt_of_ne (hφ_ne 0) with hlt | hgt
  · have h1gt : 0 < φ 1 := by linarith
    have hmem : (0 : ℝ) ∈ Set.Icc (φ 0) (φ 1) := ⟨le_of_lt hlt, le_of_lt h1gt⟩
    obtain ⟨t₀, _, ht₀⟩ :=
      intermediate_value_Icc (by norm_num : (0 : ℝ) ≤ 1) hφ_cont.continuousOn hmem
    exact hφ_ne t₀ ht₀
  · have h1lt : φ 1 < 0 := by linarith
    have hmem : (0 : ℝ) ∈ Set.Icc (φ 1) (φ 0) := ⟨le_of_lt h1lt, le_of_lt hgt⟩
    obtain ⟨t₀, _, ht₀⟩ :=
      intermediate_value_Icc' (by norm_num : (0 : ℝ) ≤ 1) hφ_cont.continuousOn hmem
    exact hφ_ne t₀ ht₀

end Muat.SymmetryCollapse
