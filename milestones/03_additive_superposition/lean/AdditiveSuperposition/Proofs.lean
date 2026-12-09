import AdditiveSuperposition.Spec
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring
import ProbeTomography.Proofs
import SymmetryCollapse.Proofs

namespace Muat.AdditiveSuperposition

open scoped BigOperators
open Muat.ProbeTomography
open Muat.SymmetryCollapse

private lemma clip01_eq_self {x : ℝ} (hx0 : 0 ≤ x) (hx1 : x ≤ 1) : clip01 x = x := by
  dsimp [clip01]
  rw [min_eq_right hx1, max_eq_right hx0]

private lemma abs_clip01_sub_le' (s z : ℝ) (hz0 : 0 ≤ z) (hz1 : z ≤ 1) :
    |clip01 s - z| ≤ |s - z| := by
  dsimp [clip01]
  rcases lt_trichotomy s 0 with hs0 | rfl | hs_pos
  · rw [min_eq_right (by linarith), max_eq_left (le_of_lt hs0),
      abs_of_nonpos (by linarith), abs_of_neg (by linarith)]
    linarith
  · simp [abs_of_nonpos (by linarith : -z ≤ 0)]
  · by_cases hs1 : s ≤ 1
    · rw [min_eq_right hs1, max_eq_right (le_of_lt hs_pos)]
    · push_neg at hs1
      rw [min_eq_left (le_of_lt hs1), max_eq_right (by norm_num),
        abs_of_nonneg (by linarith), abs_of_pos (by linarith)]
      linarith

private lemma abs_relu_sub_relu_le' (a b : ℝ) : |relu a - relu b| ≤ |a - b| := by
  dsimp [relu]
  rw [abs_le]
  constructor
  · cases le_total 0 b with
    | inl hb =>
      rw [max_eq_right hb]
      have h1 : a ≤ max 0 a := le_max_right 0 a
      have h2 : -|a - b| ≤ a - b := neg_abs_le (a - b)
      linarith
    | inr hb =>
      rw [max_eq_left hb]
      have h1 : 0 ≤ max 0 a := le_max_left 0 a
      have h2 : 0 ≤ |a - b| := abs_nonneg (a - b)
      linarith
  · cases le_total 0 a with
    | inl ha =>
      rw [max_eq_right ha]
      have h1 : b ≤ max 0 b := le_max_right 0 b
      have h2 : a - b ≤ |a - b| := le_abs_self (a - b)
      linarith
    | inr ha =>
      rw [max_eq_left ha]
      have h1 : 0 ≤ max 0 b := le_max_left 0 b
      have h2 : 0 ≤ |a - b| := abs_nonneg (a - b)
      linarith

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
  refine ⟨?_, ?_, ?_⟩
  · intro z q hz hq0 hq1
    have hp : (twoRayProbes (twoRaySpec z)).2 = z.2 :=
      congrArg Prod.snd (two_ray_exact_geometry z z hz hz).1
    have hc : clip01 z.2 = z.2 := clip01_eq_self hz.2.2.1 hz.2.2.2
    have hw : twoRayEdit (twoRayProbes (twoRaySpec z)).2 q = twoRayCompiler (q, z.2) := by
      dsimp [twoRayEdit, twoRayCompiler]
      rw [hp, hc]
    have hqz : (q, z.2) ∈ UnitSquare := ⟨hq0, hq1, hz.2.2.1, hz.2.2.2⟩
    refine ⟨?_, ?_, ?_⟩
    · rw [hw]
      have hreal := (two_ray_exact_geometry (q, z.2) (q, z.2) hqz hqz).2.1
        (1, 0) (Or.inl ⟨by norm_num, by norm_num, rfl⟩)
      rw [hreal]
      exact congrArg Prod.fst (two_ray_exact_geometry (q, z.2) (q, z.2) hqz hqz).1
    · intro x hx
      rw [hw]
      exact (two_ray_exact_geometry (q, z.2) (q, z.2) hqz hqz).2.1 x (Or.inl hx)
    · intro x hx
      rw [hw]
      rw [(two_ray_exact_geometry (q, z.2) (q, z.2) hqz hqz).2.1 x (Or.inr hx)]
      rcases hx with ⟨hx1, _hx20, _hx21⟩
      dsimp [twoRaySpec]
      rw [hx1]
      ring_nf
  · intro z q s_v η hz hq0 _hq1 _hη hsv
    try dsimp only
    refine ⟨?_, ?_⟩
    · intro x ⟨_hx10, _hx11, hx2⟩
      dsimp [twoRayGraph, twoRayEdit, twoRaySpec]
      rw [hx2]
      congr 1
      ring
    · intro x ⟨hx1, hx20, hx21⟩
      dsimp [twoRayGraph, twoRayEdit, twoRaySpec]
      rw [hx1]
      have hpos : (1 : ℝ) + q ≠ 0 := by linarith
      have hsimpl : (1 + q) * (0 + (1 + clip01 s_v) / (1 + q) * x.2) - 1 =
          (1 + clip01 s_v) * x.2 - 1 := by
        field_simp [hpos]; try ring
      have hsimpl2 : (1 + z.1) * 0 + (1 + z.2) * x.2 - 1 = (1 + z.2) * x.2 - 1 := by ring
      rw [hsimpl, hsimpl2]
      refine le_trans (abs_relu_sub_relu_le' _ _) ?_
      have hdiff : ((1 + clip01 s_v) * x.2 - 1) - ((1 + z.2) * x.2 - 1) =
          (clip01 s_v - z.2) * x.2 := by ring
      rw [hdiff, abs_mul, abs_of_nonneg hx20]
      have hm1 : |clip01 s_v - z.2| * x.2 ≤ |clip01 s_v - z.2| * 1 :=
        mul_le_mul_of_nonneg_left hx21 (abs_nonneg _)
      have hm2 : |clip01 s_v - z.2| ≤ η :=
        le_trans (abs_clip01_sub_le' s_v z.2 hz.2.2.1 hz.2.2.2) hsv
      linarith
  · refine ⟨by norm_num [twoRayGraph, relu],
      by norm_num [twoRayGraph, relu],
      by norm_num [twoRayGraph, relu]⟩

theorem bilinear_dense_single_subject_edit : BilinearDenseSingleSubjectEditStmt := by
  refine ⟨?_, ?_, ?_⟩
  · intro z q hz hq0 hq1
    have hp : (bilinearProbes (bilinearSpec z)).2 = z.2 :=
      congrArg Prod.snd (bilinear_bi_lipschitz_and_noise z z hz hz).1
    have hqz : (q, z.2) ∈ UnitSquare := ⟨hq0, hq1, hz.2.2.1, hz.2.2.2⟩
    have heval := (witness2_s2_collapse_and_gap4_lift (q, z.2) hqz).1
    refine ⟨?_, ?_⟩
    · intro p _hp
      try dsimp only
      rw [hp]
      exact heval p
    · intro p ⟨_hpD, hp10, hp11⟩
      try dsimp only
      rw [hp, heval p]
      dsimp [bilinearSpec, bilinearL]
      rw [hp10, hp11]
      ring_nf
  · try dsimp only
    refine ⟨?_, ?_⟩
    · simp only [denseB1Eval, denseB1Lift, matUnit, relu, Fin.isValue,
        Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
        Matrix.cons_val_three, Matrix.cons_val_four, Matrix.head_cons, Matrix.tail_cons]
      norm_num
    · norm_num [bilinearSpec, bilinearL, matUnit, relu]
  · intro g h_ign
    let p₁ : Mat2 × ℝ := (matUnit 1 1, 0)
    let p₂ : Mat2 × ℝ := (matZero, 0)
    have hp₁ : p₁ ∈ BilinearDomain := by
      refine ⟨?_, by norm_num⟩
      intro i j; dsimp [p₁, matUnit]; split_ifs <;> norm_num
    have hp₂ : p₂ ∈ BilinearDomain := by
      refine ⟨?_, by norm_num⟩
      intro i j; dsimp [p₂, matZero]; norm_num
    have hgeq : g p₁ = g p₂ := by
      apply h_ign (matUnit 1 1) matZero 0
      intro i j hij
      dsimp [matUnit, matZero]
      split_ifs with h
      · exact absurd (Prod.ext h.1 h.2) hij
      · rfl
    have hb₁ : bilinearSpec (1, 1) p₁ = 1 := by
      norm_num [p₁, bilinearSpec, bilinearL, matUnit, relu]
    have hb₂ : bilinearSpec (1, 1) p₂ = 0 := by
      norm_num [p₂, bilinearSpec, bilinearL, matZero, relu]
    by_cases h1 : (1 : ℝ) / 2 ≤ |g p₁ - bilinearSpec (1, 1) p₁|
    · exact ⟨p₁, hp₁, h1⟩
    · push_neg at h1
      refine ⟨p₂, hp₂, ?_⟩
      rw [← hgeq]
      rw [hb₁] at h1
      rw [hb₂]
      have htri : (1 : ℝ) ≤ |g p₁ - 1| + |g p₁ - 0| := by
        linarith [neg_le_abs (g p₁ - 1), le_abs_self (g p₁ - 0)]
      linarith

theorem axis_only_interaction_non_identifiability : AxisOnlyInteractionNonIdentifiabilityStmt := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro z p hz0
    dsimp [bilinearSignedSpec]
    rcases hz0 with h1 | h2
    · rw [h1]; ring_nf
    · rw [h2]; ring_nf
  · intro z hz
    constructor
    · ext
      · simp only [bilinearProbes, bilinearSignedSpec, matUnit, relu, Fin.isValue]
        norm_num
        exact hz.1
      · simp only [bilinearProbes, bilinearSignedSpec, matUnit, relu, Fin.isValue]
        norm_num
        exact hz.2.2.1
    · ext
      · simp only [bilinearProbes, bilinearSignedSpec, matUnit, relu, Fin.isValue]
        norm_num
        exact hz.1
      · simp only [bilinearProbes, bilinearSignedSpec, matUnit, relu, Fin.isValue]
        norm_num
        exact hz.2.2.1
  · intro g
    let p : Mat2 × ℝ := (matUnit 1 1, 0)
    have hp : p ∈ BilinearDomain := by
      refine ⟨?_, by norm_num⟩
      intro i j; dsimp [p, matUnit]; split_ifs <;> norm_num
    have hbpos : bilinearSignedSpec 1 (1, 1) p = 1 := by
      norm_num [p, bilinearSignedSpec, matUnit, relu]
    have hbneg : bilinearSignedSpec (-1) (1, 1) p = 0 := by
      norm_num [p, bilinearSignedSpec, matUnit, relu]
    by_cases h1 : (1 : ℝ) / 2 ≤ |g p - bilinearSignedSpec 1 (1, 1) p|
    · exact Or.inl ⟨p, hp, h1⟩
    · push_neg at h1
      refine Or.inr ⟨p, hp, ?_⟩
      rw [hbpos] at h1
      rw [hbneg]
      have htri : (1 : ℝ) ≤ |g p - 1| + |g p - 0| := by
        linarith [neg_le_abs (g p - 1), le_abs_self (g p - 0)]
      linarith
  · try dsimp only
    refine ⟨?_, ?_, ?_⟩
    · norm_num [bilinearSignedSpec, matUnit, relu]
    · norm_num [bilinearSignedSpec, matUnit, relu]
    · norm_num [bilinearSignedSpec, matUnit, relu]

theorem pre_tuning_jacobian_certificate : PreTuningJacobianCertificateStmt := by
  refine ⟨?_, ?_, ?_⟩
  · intro k Jtarget gProt z₀ v φ' H α _hH _hα hJ hderiv hφ0 hlip
    refine ⟨hJ, ?_⟩
    let φ : ℝ → ℝ := fun s => gProt (fun i => z₀ i + s * v i)
    let V : ℝ := ∑ i : Fin k, (v i) ^ 2
    have hq_deriv : ∀ t : ℝ, HasDerivAt (fun s : ℝ => ((1 : ℝ) / 2) * H * V * s ^ 2) (H * V * t) t := by
      intro t
      have hmul : HasDerivAt (fun s : ℝ => s * s) (1 * t + t * 1) t :=
        (hasDerivAt_id t).mul (hasDerivAt_id t)
      have hsq : HasDerivAt (fun s : ℝ => s ^ 2) (2 * t) t := by
        convert hmul using 1
        · funext s; ring
        · ring
      have hcm := hsq.const_mul (((1 : ℝ) / 2) * H * V)
      convert hcm using 1
      ring
    let ψpos : ℝ → ℝ := fun s => φ s - ((1 : ℝ) / 2) * H * V * s ^ 2
    let ψneg : ℝ → ℝ := fun s => -φ s - ((1 : ℝ) / 2) * H * V * s ^ 2
    have hψpos_d : ∀ t ∈ Set.Icc (0 : ℝ) 1, HasDerivAt ψpos (φ' t - H * V * t) t :=
      fun t ht => (hderiv t ht).sub (hq_deriv t)
    have hψneg_d : ∀ t ∈ Set.Icc (0 : ℝ) 1, HasDerivAt ψneg (-φ' t - H * V * t) t :=
      fun t ht => (hderiv t ht).neg.sub (hq_deriv t)
    have hψpos_c : ContinuousOn ψpos (Set.Icc 0 1) :=
      fun t ht => (hψpos_d t ht).continuousAt.continuousWithinAt
    have hψneg_c : ContinuousOn ψneg (Set.Icc 0 1) :=
      fun t ht => (hψneg_d t ht).continuousAt.continuousWithinAt
    obtain ⟨c₁, hc₁, hslope₁⟩ := exists_hasDerivAt_eq_slope ψpos (fun t => φ' t - H * V * t)
      (by norm_num : (0 : ℝ) < 1) hψpos_c (fun t ht => hψpos_d t ⟨le_of_lt ht.1, le_of_lt ht.2⟩)
    obtain ⟨c₂, hc₂, hslope₂⟩ := exists_hasDerivAt_eq_slope ψneg (fun t => -φ' t - H * V * t)
      (by norm_num : (0 : ℝ) < 1) hψneg_c (fun t ht => hψneg_d t ⟨le_of_lt ht.1, le_of_lt ht.2⟩)
    have hlip₁ := hlip c₁ ⟨le_of_lt hc₁.1, le_of_lt hc₁.2⟩
    have hlip₂ := hlip c₂ ⟨le_of_lt hc₂.1, le_of_lt hc₂.2⟩
    rw [hφ0, sub_zero] at hlip₁ hlip₂
    have hb₁ : φ' c₁ ≤ H * V * c₁ := by
      have := le_abs_self (φ' c₁)
      linarith
    have hb₂ : -φ' c₂ ≤ H * V * c₂ := by
      have := neg_le_abs (φ' c₂)
      linarith
    have hφ1 : φ 1 = gProt (fun i => z₀ i + v i) := by
      dsimp [φ]; congr 1; funext i; ring
    have hφ_zero : φ 0 = gProt z₀ := by
      dsimp [φ]; congr 1; funext i; ring
    have hpos_bound : φ 1 - φ 0 ≤ ((1 : ℝ) / 2) * H * V := by
      dsimp [ψpos] at hslope₁
      linarith
    have hneg_bound : -(φ 1 - φ 0) ≤ ((1 : ℝ) / 2) * H * V := by
      dsimp [ψneg] at hslope₂
      linarith
    rw [← hφ1, ← hφ_zero, abs_le]
    exact ⟨by linarith, hpos_bound⟩
  · intro z₀ α hz₀ hα hzα1
    refine ⟨?_, ?_, ?_⟩
    · intro x ⟨hx1, _hx20, _hx21⟩ t ⟨ht0, _ht1⟩
      have hopen : IsOpen {s : ℝ | 0 < 1 + z₀.1 + s * α} :=
        isOpen_lt continuous_const (continuous_const.add (continuous_id.mul continuous_const))
      have hmem : t ∈ {s : ℝ | 0 < 1 + z₀.1 + s * α} := by
        change 0 < 1 + z₀.1 + t * α
        have : 0 ≤ t * α := mul_nonneg ht0 (le_of_lt hα)
        have := hz₀.1
        linarith
      have hev : (fun s : ℝ => twoRayGraph (twoRayCompiler (z₀.1 + s * α, z₀.2)) x) =ᶠ[nhds t]
          (fun _ : ℝ => relu ((1 + z₀.2) * x.2 - 1)) := by
        refine Filter.eventually_of_mem (hopen.mem_nhds hmem) ?_
        intro s hs
        change 0 < 1 + z₀.1 + s * α at hs
        have hne : 1 + (z₀.1 + s * α) ≠ 0 := by linarith
        dsimp [twoRayGraph, twoRayCompiler]
        rw [hx1]
        congr 1
        field_simp [hne]
        try ring
      exact (hasDerivAt_const t (relu ((1 + z₀.2) * x.2 - 1))).congr_of_eventuallyEq hev
    · dsimp [twoRayGraph, twoRayCompiler, relu]
      have h1 : (1 + (z₀.1 + α)) * (1 + (1 + z₀.2) / (1 + (z₀.1 + α)) * 0) - 1 = z₀.1 + α := by ring
      have h2 : (1 + z₀.1) * (1 + (1 + z₀.2) / (1 + z₀.1) * 0) - 1 = z₀.1 := by ring
      rw [h1, h2, max_eq_right (by linarith [hz₀.1]), max_eq_right hz₀.1]
      ring
    · intro x ⟨hx1, _hx20, _hx21⟩
      have hne1 : 1 + (z₀.1 + α) ≠ 0 := by linarith [hz₀.1]
      have hne0 : 1 + z₀.1 ≠ 0 := by linarith [hz₀.1]
      have heq : twoRayGraph (twoRayCompiler (z₀.1 + α, z₀.2)) x =
          twoRayGraph (twoRayCompiler z₀) x := by
        dsimp [twoRayGraph, twoRayCompiler]
        rw [hx1]
        congr 1
        field_simp [hne1, hne0]
        try ring
      rw [heq, sub_self, abs_zero]
  · intro u₀ α hu₀ hα
    refine ⟨?_, ?_⟩
    · dsimp [coupledTwoRayGraph, relu]
      have h1 : (1 + u₀ + α) * (1 + 0) - 1 = u₀ + α := by ring
      have h2 : (1 + u₀) * (1 + 0) - 1 = u₀ := by ring
      rw [h1, h2, max_eq_right (by linarith), max_eq_right hu₀]
      ring
    · dsimp [coupledTwoRayGraph, relu]
      have h1 : (1 + u₀ + α) * (0 + 1) - 1 = u₀ + α := by ring
      have h2 : (1 + u₀) * (0 + 1) - 1 = u₀ := by ring
      rw [h1, h2, max_eq_right (by linarith), max_eq_right hu₀]
      have hsub : u₀ + α - u₀ = α := by ring
      rw [hsub, abs_of_pos hα]

theorem optional_two_source_transplant : OptionalTwoSourceTransplantStmt := by
  intro zRec zDon hzRec hzDon
  have hq : (twoRayProbes (twoRaySpec zDon)).1 = zDon.1 :=
    congrArg Prod.fst (two_ray_exact_geometry zDon zDon hzDon hzDon).1
  have hedit := (two_ray_single_subject_edit).1 zRec zDon.1 hzRec hzDon.1 hzDon.2.1
  dsimp only at hedit ⊢
  rw [hq]
  exact ⟨hedit.2.1, hedit.2.2⟩

end Muat.AdditiveSuperposition
