import AdditiveSuperposition.Proofs
import ComputeLeverage.Proofs
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Topology.Order.IntermediateValue
import MuatSynthesis.Spec
import ProbeTomography.Proofs
import SymmetryCollapse.Proofs

namespace Muat.Synthesis

open scoped BigOperators
open Muat.ProbeTomography
open Muat.SymmetryCollapse
open Muat.AdditiveSuperposition

private lemma find_grid_cell (a h : ℝ) (hh : 0 ≤ h) :
    ∀ (K : ℕ), 1 ≤ K → ∀ x : ℝ, a ≤ x → x ≤ a + (K : ℝ) * h →
      ∃ j : ℕ, j < K ∧ a + (j : ℝ) * h ≤ x ∧ x ≤ a + ((j + 1 : ℕ) : ℝ) * h
  | 0, hK, _, _, _ => by omega
  | 1, _, x, hx0, hx1 => by
    refine ⟨0, by omega, ?_, ?_⟩
    · simpa using hx0
    · simpa using hx1
  | K' + 2, _, x, hx0, hx1 => by
    by_cases hmid : x ≤ a + ((K' + 1 : ℕ) : ℝ) * h
    · obtain ⟨j, hj, hl, hr⟩ := find_grid_cell a h hh (K' + 1) (by omega) x hx0 hmid
      exact ⟨j, by omega, hl, hr⟩
    · push_neg at hmid
      refine ⟨K' + 1, by omega, le_of_lt hmid, hx1⟩

private lemma hinge_prefix_telescope (f : ℝ → ℝ) (a h : ℝ) (hh : h ≠ 0) (x : ℝ) :
    ∀ j : ℕ,
      let knot := fun k : ℕ => a + (k : ℝ) * h
      let slope := fun k : ℕ => (f (knot (k + 1)) - f (knot k)) / h
      f a + slope 0 * (x - a) +
        (∑ k ∈ Finset.Ico 1 (j + 1), (slope k - slope (k - 1)) * (x - knot k)) =
      f (knot j) + slope j * (x - knot j)
  | 0 => by
    simp
  | j + 1 => by
    intro knot slope
    rw [Finset.sum_Ico_succ_top (by omega : 1 ≤ j + 1)]
    have hsub_nat : j + 1 - 1 = j := Nat.add_sub_cancel j 1
    rw [hsub_nat]
    have ih := hinge_prefix_telescope f a h hh x j
    dsimp only at ih
    rw [← add_assoc, ih]
    have hknot : knot (j + 1) = knot j + h := by
      dsimp [knot]; push_cast; ring
    have hslope : slope j * h = f (knot (j + 1)) - f (knot j) := by
      dsimp [slope]; exact div_mul_cancel₀ _ hh
    have hsplit : slope j * (x - knot j) = slope j * (x - knot (j + 1)) + slope j * h := by
      rw [hknot]; ring
    rw [hsplit, hslope]
    ring

private lemma relu_hinge_on_cell (f : ℝ → ℝ) (a h : ℝ) (hh : 0 < h) (K j : ℕ)
    (hjK : j < K) (x : ℝ)
    (hxl : a + (j : ℝ) * h ≤ x) (hxr : x ≤ a + ((j + 1 : ℕ) : ℝ) * h) :
    let knot := fun k : ℕ => a + (k : ℝ) * h
    let slope := fun k : ℕ => (f (knot (k + 1)) - f (knot k)) / h
    reluHingeInterp f a h K x = f (knot j) + slope j * (x - knot j) := by
  intro knot slope
  dsimp [reluHingeInterp]
  have hsplit := Finset.sum_Ico_consecutive
    (fun k => ((f ((a + ((k + 1 : ℕ) : ℝ) * h)) - f (a + (k : ℝ) * h)) / h -
      (f ((a + ((k - 1 + 1 : ℕ) : ℝ) * h)) - f (a + ((k - 1 : ℕ) : ℝ) * h)) / h) *
      relu (x - (a + (k : ℝ) * h)))
    (by omega : 1 ≤ j + 1) (by omega : j + 1 ≤ K)
  rw [← hsplit]
  have hright : (∑ k ∈ Finset.Ico (j + 1) K,
      (slope k - slope (k - 1)) * relu (x - knot k)) = 0 := by
    refine Finset.sum_eq_zero fun k hk => ?_
    have hjk : j + 1 ≤ k := (Finset.mem_Ico.mp hk).1
    have hcast : ((j + 1 : ℕ) : ℝ) ≤ (k : ℝ) := Nat.cast_le.mpr hjk
    have hk_ge : x ≤ knot k := by
      dsimp [knot]
      have := mul_le_mul_of_nonneg_right hcast (le_of_lt hh)
      linarith
    have hrelu0 : relu (x - knot k) = 0 := max_eq_left (by linarith)
    rw [hrelu0, mul_zero]
  have hleft : (∑ k ∈ Finset.Ico 1 (j + 1),
      (slope k - slope (k - 1)) * relu (x - knot k)) =
      ∑ k ∈ Finset.Ico 1 (j + 1), (slope k - slope (k - 1)) * (x - knot k) := by
    refine Finset.sum_congr rfl fun k hk => ?_
    have hkj : k ≤ j := Nat.lt_succ_iff.mp (Finset.mem_Ico.mp hk).2
    have hcast : (k : ℝ) ≤ (j : ℝ) := Nat.cast_le.mpr hkj
    have hk_le : knot k ≤ x := by
      dsimp [knot]
      have := mul_le_mul_of_nonneg_right hcast (le_of_lt hh)
      linarith
    have hrelu : relu (x - knot k) = x - knot k := max_eq_right (by linarith)
    rw [hrelu]
  change f a + slope 0 * (x - a) +
      ((∑ k ∈ Finset.Ico 1 (j + 1), (slope k - slope (k - 1)) * relu (x - knot k)) +
       (∑ k ∈ Finset.Ico (j + 1) K, (slope k - slope (k - 1)) * relu (x - knot k))) =
    f (knot j) + slope j * (x - knot j)
  rw [hright, add_zero, hleft]
  exact hinge_prefix_telescope f a h (ne_of_gt hh) x j

theorem relu_spline_circuit_accuracy : ReLUSplineCircuitAccuracyStmt := by
  intro m hm
  have hm_pos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr (by omega)
  have hm_ne : (m : ℝ) ≠ 0 := ne_of_gt hm_pos
  have hh_pos : (0 : ℝ) < 1 / (m : ℝ) := div_pos zero_lt_one hm_pos
  have hh_ne : (1 / (m : ℝ)) ≠ 0 := ne_of_gt hh_pos
  refine ⟨by simp, by simp, ?_, ?_⟩
  · intro s hs0 hs1
    have h3m_ge : 1 ≤ 3 * m := by omega
    have hs_end : s ≤ (-1 : ℝ) + ((3 * m : ℕ) : ℝ) * (1 / (m : ℝ)) := by
      push_cast
      field_simp [hm_ne]
      linarith
    obtain ⟨j, hj, hxl, hxr⟩ := find_grid_cell (-1) (1 / (m : ℝ)) (le_of_lt hh_pos) (3 * m) h3m_ge s hs0 hs_end
    have hcell := relu_hinge_on_cell (fun t => t ^ 2) (-1) (1 / (m : ℝ)) hh_pos (3 * m) j hj s hxl hxr
    dsimp only at hcell
    dsimp [reluSquareSpline]
    rw [hcell]
    set t₀ : ℝ := -1 + (j : ℝ) * (1 / (m : ℝ))
    set h : ℝ := 1 / (m : ℝ)
    have ht1 : -1 + ((j + 1 : ℕ) : ℝ) * (1 / (m : ℝ)) = t₀ + h := by
      dsimp [t₀, h]; push_cast; ring
    rw [ht1] at hxr ⊢
    have herr : t₀ ^ 2 + ((t₀ + h) ^ 2 - t₀ ^ 2) / h * (s - t₀) - s ^ 2 =
        (s - t₀) * (t₀ + h - s) := by
      field_simp [hh_ne]
      try ring
    rw [herr]
    refine ⟨mul_nonneg (by linarith) (by linarith), ?_⟩
    have hamgm : 4 * ((s - t₀) * (t₀ + h - s)) ≤ h ^ 2 := by
      have h_id : h ^ 2 - 4 * ((s - t₀) * (t₀ + h - s)) = ((s - t₀) - (t₀ + h - s)) ^ 2 := by ring
      have h_nn : 0 ≤ ((s - t₀) - (t₀ + h - s)) ^ 2 := sq_nonneg _
      linarith
    have hsq : h ^ 2 / 4 = 1 / (4 * (m : ℝ) ^ 2) := by
      dsimp [h]
      field_simp [hm_ne]
      try ring
    calc
      (s - t₀) * (t₀ + h - s) ≤ h ^ 2 / 4 := by
        rw [le_div_iff₀ (by norm_num : (0 : ℝ) < 4)]
        linarith [hamgm]
      _ = 1 / (4 * (m : ℝ) ^ 2) := hsq
  · intro a ha0 ha1
    have ha_end : a ≤ (1 : ℝ) + (m : ℝ) * (1 / (m : ℝ)) := by
      field_simp [hm_ne]
      linarith
    obtain ⟨j, hj, hxl, hxr⟩ := find_grid_cell 1 (1 / (m : ℝ)) (le_of_lt hh_pos) m hm a ha0 ha_end
    have hcell := relu_hinge_on_cell (fun t => 1 / t) 1 (1 / (m : ℝ)) hh_pos m j hj a hxl hxr
    dsimp only at hcell
    dsimp [reluRecipSpline]
    rw [hcell]
    set t₀ : ℝ := 1 + (j : ℝ) * (1 / (m : ℝ))
    set h : ℝ := 1 / (m : ℝ)
    have ht1 : 1 + ((j + 1 : ℕ) : ℝ) * (1 / (m : ℝ)) = t₀ + h := by
      dsimp [t₀, h]; push_cast; ring
    rw [ht1] at hxr ⊢
    have ht0_ge1 : 1 ≤ t₀ := by
      dsimp [t₀, h]
      have : (0 : ℝ) ≤ (j : ℝ) * (1 / (m : ℝ)) :=
        mul_nonneg (Nat.cast_nonneg j) (le_of_lt hh_pos)
      linarith
    have ht0_pos : 0 < t₀ := by linarith
    have ht1_pos : 0 < t₀ + h := by linarith
    have ha_pos : 0 < a := by linarith
    have ht0_ne : t₀ ≠ 0 := ne_of_gt ht0_pos
    have ht1_ne : t₀ + h ≠ 0 := ne_of_gt ht1_pos
    have ha_ne : a ≠ 0 := ne_of_gt ha_pos
    have herr : 1 / t₀ + (1 / (t₀ + h) - 1 / t₀) / h * (a - t₀) - 1 / a =
        ((a - t₀) * (t₀ + h - a)) / (t₀ * (t₀ + h) * a) := by
      field_simp [hh_ne, ht0_ne, ht1_ne, ha_ne]
      try ring
    have hnum_nonneg : 0 ≤ (a - t₀) * (t₀ + h - a) :=
      mul_nonneg (by linarith) (by linarith)
    have hth_ge1 : 1 ≤ t₀ + h := by linarith
    have h12 : 1 ≤ t₀ * (t₀ + h) := by
      calc
        (1 : ℝ) = 1 * 1 := by norm_num
        _ ≤ t₀ * (t₀ + h) := mul_le_mul ht0_ge1 hth_ge1 zero_le_one (le_of_lt ht0_pos)
    have hden_ge1 : 1 ≤ t₀ * (t₀ + h) * a := by
      calc
        (1 : ℝ) = 1 * 1 := by norm_num
        _ ≤ (t₀ * (t₀ + h)) * a := mul_le_mul h12 ha0 zero_le_one (by linarith)
    have hden_pos : 0 < t₀ * (t₀ + h) * a := by linarith
    have herr_nonneg : 0 ≤ 1 / t₀ + (1 / (t₀ + h) - 1 / t₀) / h * (a - t₀) - 1 / a := by
      rw [herr]
      exact div_nonneg hnum_nonneg (le_of_lt hden_pos)
    have hrec_ge_half : (1 : ℝ) / 2 ≤ 1 / a :=
      one_div_le_one_div_of_le ha_pos ha1
    have hval_le1 : 1 / t₀ + (1 / (t₀ + h) - 1 / t₀) / h * (a - t₀) ≤ 1 := by
      have hslope_simp : (1 / (t₀ + h) - 1 / t₀) / h = -(1 / (t₀ * (t₀ + h))) := by
        field_simp [hh_ne, ht0_ne, ht1_ne]
        try ring
      rw [hslope_simp]
      have hterm_nonpos : -(1 / (t₀ * (t₀ + h))) * (a - t₀) ≤ 0 := by
        have hpos_frac : 0 ≤ 1 / (t₀ * (t₀ + h)) :=
          div_nonneg zero_le_one (mul_nonneg (le_of_lt ht0_pos) (le_of_lt ht1_pos))
        exact mul_nonpos_of_nonpos_of_nonneg (neg_nonpos.mpr hpos_frac) (sub_nonneg.mpr hxl)
      have ht0_le1 : 1 / t₀ ≤ 1 := by
        rw [div_le_iff₀ ht0_pos]
        linarith
      linarith
    have herr_upper : 1 / t₀ + (1 / (t₀ + h) - 1 / t₀) / h * (a - t₀) - 1 / a ≤
        1 / (4 * (m : ℝ) ^ 2) := by
      rw [herr]
      have hle_num : ((a - t₀) * (t₀ + h - a)) / (t₀ * (t₀ + h) * a) ≤
          (a - t₀) * (t₀ + h - a) := by
        rw [div_le_iff₀ hden_pos]
        calc
          (a - t₀) * (t₀ + h - a) = ((a - t₀) * (t₀ + h - a)) * 1 := by ring
          _ ≤ ((a - t₀) * (t₀ + h - a)) * (t₀ * (t₀ + h) * a) :=
            mul_le_mul_of_nonneg_left hden_ge1 hnum_nonneg
      have hamgm : 4 * ((a - t₀) * (t₀ + h - a)) ≤ h ^ 2 := by
        have h_id : h ^ 2 - 4 * ((a - t₀) * (t₀ + h - a)) = ((a - t₀) - (t₀ + h - a)) ^ 2 := by ring
        have h_nn : 0 ≤ ((a - t₀) - (t₀ + h - a)) ^ 2 := sq_nonneg _
        linarith
      have hsq : h ^ 2 / 4 = 1 / (4 * (m : ℝ) ^ 2) := by
        dsimp [h]
        field_simp [hm_ne]
        try ring
      calc
        ((a - t₀) * (t₀ + h - a)) / (t₀ * (t₀ + h) * a)
            ≤ (a - t₀) * (t₀ + h - a) := hle_num
        _ ≤ h ^ 2 / 4 := by
            rw [le_div_iff₀ (by norm_num : (0 : ℝ) < 4)]
            linarith [hamgm]
        _ = 1 / (4 * (m : ℝ) ^ 2) := hsq
    exact ⟨by linarith, hval_le1, herr_nonneg, herr_upper⟩

private lemma relu_mul_spline_err (m : ℕ) (hm : 1 ≤ m) (u v : ℝ)
    (hsum0 : -1 ≤ u + v) (hsum1 : u + v ≤ 2)
    (hdiff0 : -1 ≤ u - v) (hdiff1 : u - v ≤ 2) :
    |reluMulSpline m u v - u * v| ≤ 1 / (16 * (m : ℝ) ^ 2) := by
  have hacc := (relu_spline_circuit_accuracy m hm).2.2.1
  obtain ⟨hs_lo, hs_hi⟩ := hacc (u + v) hsum0 hsum1
  obtain ⟨hd_lo, hd_hi⟩ := hacc (u - v) hdiff0 hdiff1
  have hid : reluMulSpline m u v - u * v =
      ((reluSquareSpline m (u + v) - (u + v) ^ 2) -
       (reluSquareSpline m (u - v) - (u - v) ^ 2)) / 4 := by
    dsimp [reluMulSpline]; ring
  rw [hid, abs_le]
  constructor
  · have : -(1 / (16 * (m : ℝ) ^ 2)) = -(1 / (4 * (m : ℝ) ^ 2)) / 4 := by ring
    linarith
  · have : 1 / (16 * (m : ℝ) ^ 2) = (1 / (4 * (m : ℝ) ^ 2)) / 4 := by ring
    linarith

private lemma abs_relu_sub_relu_le_syn (a b : ℝ) : |relu a - relu b| ≤ |a - b| := by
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

private lemma clip01_bounds_syn (s : ℝ) : 0 ≤ clip01 s ∧ clip01 s ≤ 1 := by
  dsimp [clip01]
  exact ⟨le_max_left 0 _, max_le (by norm_num) (min_le_left 1 s)⟩

private lemma abs_clip01_sub_syn (s z : ℝ) (hz0 : 0 ≤ z) (hz1 : z ≤ 1) :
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

theorem muat_dual_witness_synthesis : MuatDualWitnessSynthesisStmt := by
  intro m η hm hη
  have hm_pos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr (by omega)
  have hm2_pos : (0 : ℝ) < (m : ℝ) ^ 2 := sq_pos_of_pos hm_pos
  have h16_le_8 : 1 / (16 * (m : ℝ) ^ 2) ≤ 1 / (8 * (m : ℝ) ^ 2) := by
    have h8 : (0 : ℝ) < 8 * (m : ℝ) ^ 2 := by positivity
    rw [div_le_div_iff₀ (by positivity) h8]
    linarith
  refine ⟨?_, ?_, ?_⟩
  · intro z δ₁ δ₂ q hz hq0 hq1 hδ₂
    have hsMeas : twoRayProbes (twoRaySpec z) = z :=
      (two_ray_exact_geometry z z hz hz).1
    set vHat := clip01 (z.2 + δ₂)
    obtain ⟨hv0, hv1⟩ := clip01_bounds_syn (z.2 + δ₂)
    have hv_err : |vHat - z.2| ≤ η := by
      have h1 := abs_clip01_sub_syn (z.2 + δ₂) z.2 hz.2.2.1 hz.2.2.2
      have h2 : (z.2 + δ₂) - z.2 = δ₂ := by ring
      rw [h2] at h1
      exact le_trans h1 hδ₂
    set a' := 1 + q
    have ha'1 : 1 ≤ a' := by dsimp [a']; linarith
    have ha'2 : a' ≤ 2 := by dsimp [a']; linarith
    have ha'_ne : a' ≠ 0 := by linarith
    obtain ⟨hinv_lo, hinv_hi, hinv_err0, hinv_err1⟩ :=
      (relu_spline_circuit_accuracy m hm).2.2.2 a' ha'1 ha'2
    set invHat := reluRecipSpline m a'
    have hmul_err := relu_mul_spline_err m hm vHat invHat
      (by linarith) (by linarith) (by linarith) (by linarith)
    set bHat := invHat + reluMulSpline m vHat invHat
    have hab_err : |a' * bHat - (1 + z.2)| ≤ η + 5 / (4 * (m : ℝ) ^ 2) := by
      have h_id : a' * bHat - (1 + vHat) =
          a' * (1 + vHat) * (invHat - 1 / a') +
          a' * (reluMulSpline m vHat invHat - vHat * invHat) := by
        dsimp [bHat]
        field_simp [ha'_ne]
        try ring
      have h_t1 : |a' * (1 + vHat) * (invHat - 1 / a')| ≤ 1 / (m : ℝ) ^ 2 := by
        have ha'0 : 0 ≤ a' := by linarith
        have hv1_0 : 0 ≤ 1 + vHat := by linarith
        rw [abs_mul, abs_of_nonneg (mul_nonneg ha'0 hv1_0), abs_of_nonneg hinv_err0]
        have h4 : a' * (1 + vHat) ≤ 4 := by
          calc
            a' * (1 + vHat) ≤ 2 * 2 := mul_le_mul ha'2 (by linarith) hv1_0 (by norm_num)
            _ = 4 := by norm_num
        have hm1 := mul_le_mul h4 hinv_err1 hinv_err0 (by norm_num)
        have h4div : 4 * (1 / (4 * (m : ℝ) ^ 2)) = 1 / (m : ℝ) ^ 2 := by
          field_simp [ne_of_gt hm2_pos]
        linarith
      have h_t2 : |a' * (reluMulSpline m vHat invHat - vHat * invHat)| ≤
          1 / (8 * (m : ℝ) ^ 2) := by
        rw [abs_mul, abs_of_nonneg (by linarith : 0 ≤ a')]
        have hm2 := mul_le_mul ha'2 hmul_err (abs_nonneg _) (by norm_num)
        have h2div : 2 * (1 / (16 * (m : ℝ) ^ 2)) = 1 / (8 * (m : ℝ) ^ 2) := by
          field_simp [ne_of_gt hm2_pos]; try ring
        linarith
      have h_ab_vhat : |a' * bHat - (1 + vHat)| ≤ 5 / (4 * (m : ℝ) ^ 2) := by
        rw [h_id]
        have hsum := abs_add_le
          (a' * (1 + vHat) * (invHat - 1 / a'))
          (a' * (reluMulSpline m vHat invHat - vHat * invHat))
        have hfrac : 1 / (m : ℝ) ^ 2 + 1 / (8 * (m : ℝ) ^ 2) ≤ 5 / (4 * (m : ℝ) ^ 2) := by
          have h8 : (0 : ℝ) < 8 * (m : ℝ) ^ 2 := by positivity
          have h4 : (0 : ℝ) < 4 * (m : ℝ) ^ 2 := by positivity
          have h_eq : 1 / (m : ℝ) ^ 2 + 1 / (8 * (m : ℝ) ^ 2) = 9 / (8 * (m : ℝ) ^ 2) := by
            field_simp [ne_of_gt hm2_pos]; try ring
          rw [h_eq, div_le_div_iff₀ h8 h4]
          linarith
        linarith
      have h_full : a' * bHat - (1 + z.2) = (a' * bHat - (1 + vHat)) + (vHat - z.2) := by ring
      rw [h_full]
      have := abs_add_le (a' * bHat - (1 + vHat)) (vHat - z.2)
      linarith
    have hd1 : ∀ x ∈ TwoRayD1,
        twoRayGraph (twoRayReLUMetaDecoder m ((twoRayProbes (twoRaySpec z)).1 + δ₁,
          (twoRayProbes (twoRaySpec z)).2 + δ₂) q) x = twoRaySpec (q, z.2) x := by
      intro x ⟨_hx10, _hx11, hx2⟩
      dsimp [twoRayGraph, twoRayReLUMetaDecoder, twoRaySpec]
      rw [hx2]
      congr 1
      ring
    have hd2 : ∀ x ∈ TwoRayD2,
        |twoRayGraph (twoRayReLUMetaDecoder m ((twoRayProbes (twoRaySpec z)).1 + δ₁,
          (twoRayProbes (twoRaySpec z)).2 + δ₂) q) x - twoRaySpec z x| ≤
          η + 5 / (4 * (m : ℝ) ^ 2) := by
      intro x ⟨hx1, hx20, hx21⟩
      dsimp only [twoRayGraph, twoRayReLUMetaDecoder, twoRaySpec]
      rw [hsMeas, hx1]
      refine le_trans (abs_relu_sub_relu_le_syn _ _) ?_
      have hlin : (a' * (0 + bHat * x.2) - 1) - ((1 + z.1) * 0 + (1 + z.2) * x.2 - 1) =
          (a' * bHat - (1 + z.2)) * x.2 := by ring
      change |((a' * (0 + bHat * x.2) - 1) - ((1 + z.1) * 0 + (1 + z.2) * x.2 - 1))| ≤ _
      rw [hlin, abs_mul, abs_of_nonneg hx20]
      have := mul_le_mul_of_nonneg_left hx21 (abs_nonneg (a' * bHat - (1 + z.2)))
      linarith
    refine ⟨hd1, hd2, ?_⟩
    intro x hx
    rcases hx with h1 | h2
    · rw [hd1 x h1, sub_self, abs_zero]
      positivity
    · have hspec_eq : twoRaySpec (q, z.2) x = twoRaySpec z x := by
        rcases h2 with ⟨hx1, _, _⟩
        dsimp [twoRaySpec]; rw [hx1]; ring_nf
      rw [hspec_eq]
      exact hd2 x h2
  · intro z δ₁ δ₂ q hz hq0 hq1 hδ₂
    have hsMeas : bilinearProbes (bilinearSpec z) = z :=
      (bilinear_bi_lipschitz_and_noise z z hz hz).1
    set vHat := clip01 (z.2 + δ₂)
    obtain ⟨hv0, hv1⟩ := clip01_bounds_syn (z.2 + δ₂)
    have hv_err : |vHat - z.2| ≤ η := by
      have h1 := abs_clip01_sub_syn (z.2 + δ₂) z.2 hz.2.2.1 hz.2.2.2
      have h2 : (z.2 + δ₂) - z.2 = δ₂ := by ring
      rw [h2] at h1
      exact le_trans h1 hδ₂
    have hmul_err : |reluMulSpline m q vHat - q * vHat| ≤ 1 / (16 * (m : ℝ) ^ 2) :=
      relu_mul_spline_err m hm q vHat
        (by linarith) (by linarith) (by linarith) (by linarith)
    refine ⟨?_, ?_, ?_⟩
    · intro π h_ne
      have h01 : π 0 = 1 ∧ π 1 = 0 := by
        have h0 : π 0 = 0 ∨ π 0 = 1 := by generalize hx : π 0 = x; fin_cases x <;> simp
        have h1 : π 1 = 0 ∨ π 1 = 1 := by generalize hx : π 1 = x; fin_cases x <;> simp
        rcases h0 with h00 | h01
        · rcases h1 with h10 | h11
          · exact absurd (π.injective (h00.trans h10.symm)) (by decide)
          · exfalso; apply h_ne; apply Equiv.ext; intro x; fin_cases x; exact h00; exact h11
        · rcases h1 with h10 | h11
          · exact ⟨h01, h10⟩
          · exact absurd (π.injective (h01.trans h11.symm)) (by decide)
      rcases h01 with ⟨hπ0, hπ1⟩
      rw [Fin.sum_univ_two]
      simp only [hπ0, hπ1, dotVec, Fin.sum_univ_succ, Fin.sum_univ_zero,
        bilinearReLUMetaDecoder, denseB1Anchors, Fin.isValue,
        Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons]
      norm_num
    · intro p ⟨hpX, _hpt⟩
      try dsimp only
      rw [hsMeas]
      set qvHat := reluMulSpline m q vHat
      set Lhat := p.1 0 0 + vHat * p.1 0 1 + q * p.1 1 0 + qvHat * p.1 1 1
      have heval : denseB1Eval
          ((bilinearReLUMetaDecoder m (z.1 + δ₁, z.2 + δ₂) q) 0)
          ((bilinearReLUMetaDecoder m (z.1 + δ₁, z.2 + δ₂) q) 1) p =
          (relu (Lhat + p.2) + relu (Lhat - p.2)) / 2 := by
        simp only [denseB1Eval, bilinearReLUMetaDecoder, Fin.isValue,
          Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
          Matrix.cons_val_three, Matrix.cons_val_four, Matrix.head_cons, Matrix.tail_cons]
        dsimp [Lhat, vHat, qvHat]
        congr 1; congr 1 <;> (congr 1; ring)
      rw [heval]
      have hspec_lip : |(relu (Lhat + p.2) + relu (Lhat - p.2)) / 2 - bilinearSpec (q, z.2) p| ≤
          |Lhat - bilinearL (q, z.2) p.1| := by
        dsimp [bilinearSpec]
        have hd : (relu (Lhat + p.2) + relu (Lhat - p.2)) / 2 -
            (relu (bilinearL (q, z.2) p.1 + p.2) + relu (bilinearL (q, z.2) p.1 - p.2)) / 2 =
            ((relu (Lhat + p.2) - relu (bilinearL (q, z.2) p.1 + p.2)) +
             (relu (Lhat - p.2) - relu (bilinearL (q, z.2) p.1 - p.2))) / 2 := by ring
        rw [hd, abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
        have ha := abs_relu_sub_relu_le_syn (Lhat + p.2) (bilinearL (q, z.2) p.1 + p.2)
        have hb := abs_relu_sub_relu_le_syn (Lhat - p.2) (bilinearL (q, z.2) p.1 - p.2)
        have hab := abs_add_le
          (relu (Lhat + p.2) - relu (bilinearL (q, z.2) p.1 + p.2))
          (relu (Lhat - p.2) - relu (bilinearL (q, z.2) p.1 - p.2))
        have h1 : (Lhat + p.2) - (bilinearL (q, z.2) p.1 + p.2) = Lhat - bilinearL (q, z.2) p.1 := by ring
        have h2 : (Lhat - p.2) - (bilinearL (q, z.2) p.1 - p.2) = Lhat - bilinearL (q, z.2) p.1 := by ring
        rw [h1] at ha; rw [h2] at hb
        linarith
      refine le_trans hspec_lip ?_
      have hLdiff : Lhat - bilinearL (q, z.2) p.1 =
          ((vHat - z.2) * p.1 0 1 + q * (vHat - z.2) * p.1 1 1) +
          (qvHat - q * vHat) * p.1 1 1 := by
        dsimp [Lhat, bilinearL]; ring
      rw [hLdiff]
      have ht1 : |(vHat - z.2) * p.1 0 1| ≤ η := by
        rw [abs_mul]
        have := mul_le_mul_of_nonneg_left (hpX 0 1) (abs_nonneg (vHat - z.2))
        linarith
      have ht2 : |q * (vHat - z.2) * p.1 1 1| ≤ η := by
        rw [abs_mul, abs_mul, abs_of_nonneg hq0]
        have hqv : q * |vHat - z.2| ≤ η := by
          have := mul_le_mul hq1 hv_err (abs_nonneg _) (by norm_num)
          linarith
        have := mul_le_mul_of_nonneg_left (hpX 1 1) (mul_nonneg hq0 (abs_nonneg (vHat - z.2)))
        linarith
      have ht3 : |(qvHat - q * vHat) * p.1 1 1| ≤ 1 / (8 * (m : ℝ) ^ 2) := by
        rw [abs_mul]
        have := mul_le_mul_of_nonneg_left (hpX 1 1) (abs_nonneg (qvHat - q * vHat))
        linarith
      have hs1 := abs_add_le
        ((vHat - z.2) * p.1 0 1 + q * (vHat - z.2) * p.1 1 1)
        ((qvHat - q * vHat) * p.1 1 1)
      have hs2 := abs_add_le ((vHat - z.2) * p.1 0 1) (q * (vHat - z.2) * p.1 1 1)
      linarith
    · intro p ⟨⟨hpX, _hpt⟩, hp10, hp11⟩
      try dsimp only
      rw [hsMeas]
      set Lprot := p.1 0 0 + vHat * p.1 0 1
      have heval : denseB1Eval
          ((bilinearReLUMetaDecoder m (z.1 + δ₁, z.2 + δ₂) q) 0)
          ((bilinearReLUMetaDecoder m (z.1 + δ₁, z.2 + δ₂) q) 1) p =
          (relu (Lprot + p.2) + relu (Lprot - p.2)) / 2 := by
        simp only [denseB1Eval, bilinearReLUMetaDecoder, Fin.isValue,
          Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
          Matrix.cons_val_three, Matrix.cons_val_four, Matrix.head_cons, Matrix.tail_cons]
        rw [hp10, hp11]
        dsimp [Lprot, vHat]
        congr 1; congr 1 <;> (congr 1; ring)
      rw [heval]
      dsimp [bilinearSpec]
      have hLz : bilinearL z p.1 = p.1 0 0 + z.2 * p.1 0 1 := by
        dsimp [bilinearL]; rw [hp10, hp11]; ring
      rw [hLz]
      have hd : (relu (Lprot + p.2) + relu (Lprot - p.2)) / 2 -
          (relu (p.1 0 0 + z.2 * p.1 0 1 + p.2) + relu (p.1 0 0 + z.2 * p.1 0 1 - p.2)) / 2 =
          ((relu (Lprot + p.2) - relu (p.1 0 0 + z.2 * p.1 0 1 + p.2)) +
           (relu (Lprot - p.2) - relu (p.1 0 0 + z.2 * p.1 0 1 - p.2))) / 2 := by ring
      rw [hd, abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
      have ha := abs_relu_sub_relu_le_syn (Lprot + p.2) (p.1 0 0 + z.2 * p.1 0 1 + p.2)
      have hb := abs_relu_sub_relu_le_syn (Lprot - p.2) (p.1 0 0 + z.2 * p.1 0 1 - p.2)
      have hab := abs_add_le
        (relu (Lprot + p.2) - relu (p.1 0 0 + z.2 * p.1 0 1 + p.2))
        (relu (Lprot - p.2) - relu (p.1 0 0 + z.2 * p.1 0 1 - p.2))
      have hdiff1 : (Lprot + p.2) - (p.1 0 0 + z.2 * p.1 0 1 + p.2) = (vHat - z.2) * p.1 0 1 := by
        dsimp [Lprot]; ring
      have hdiff2 : (Lprot - p.2) - (p.1 0 0 + z.2 * p.1 0 1 - p.2) = (vHat - z.2) * p.1 0 1 := by
        dsimp [Lprot]; ring
      rw [hdiff1] at ha; rw [hdiff2] at hb
      have hm1 : |(vHat - z.2) * p.1 0 1| ≤ η := by
        rw [abs_mul]
        have := mul_le_mul_of_nonneg_left (hpX 0 1) (abs_nonneg (vHat - z.2))
        linarith
      linarith
  · intro z δ₁ δ₂ hz hδ₁ hδ₂ sMeas sNoisy wCopy p hp
    have hsMeas : bilinearProbes (bilinearSpec z) = z :=
      (bilinear_bi_lipschitz_and_noise z z hz hz).1
    dsimp only [wCopy, sNoisy, sMeas]
    rw [hsMeas]
    set uHat := clip01 (z.1 + δ₁)
    set vHat := clip01 (z.2 + δ₂)
    obtain ⟨hu0, hu1⟩ := clip01_bounds_syn (z.1 + δ₁)
    obtain ⟨hv0, hv1⟩ := clip01_bounds_syn (z.2 + δ₂)
    have hmul_err : |reluMulSpline m uHat vHat - uHat * vHat| ≤ 1 / (16 * (m : ℝ) ^ 2) :=
      relu_mul_spline_err m hm uHat vHat
        (by linarith) (by linarith) (by linarith) (by linarith)
    have hspline :
        |denseB1Eval
          ((bilinearReLUMetaDecoder m (z.1 + δ₁, z.2 + δ₂) uHat) 0)
          ((bilinearReLUMetaDecoder m (z.1 + δ₁, z.2 + δ₂) uHat) 1) p -
          bilinearSpec (uHat, vHat) p| ≤ 1 / (8 * (m : ℝ) ^ 2) := by
      rcases hp with ⟨hpX, _hpt⟩
      set uvHat := reluMulSpline m uHat vHat
      set Lhat := p.1 0 0 + vHat * p.1 0 1 + uHat * p.1 1 0 + uvHat * p.1 1 1
      have heval : denseB1Eval
          ((bilinearReLUMetaDecoder m (z.1 + δ₁, z.2 + δ₂) uHat) 0)
          ((bilinearReLUMetaDecoder m (z.1 + δ₁, z.2 + δ₂) uHat) 1) p =
          (relu (Lhat + p.2) + relu (Lhat - p.2)) / 2 := by
        simp only [denseB1Eval, bilinearReLUMetaDecoder, Fin.isValue,
          Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
          Matrix.cons_val_three, Matrix.cons_val_four, Matrix.head_cons, Matrix.tail_cons]
        dsimp [Lhat, vHat, uvHat]
        congr 1; congr 1 <;> (congr 1; ring)
      rw [heval]
      dsimp [bilinearSpec]
      have hd : (relu (Lhat + p.2) + relu (Lhat - p.2)) / 2 -
          (relu (bilinearL (uHat, vHat) p.1 + p.2) + relu (bilinearL (uHat, vHat) p.1 - p.2)) / 2 =
          ((relu (Lhat + p.2) - relu (bilinearL (uHat, vHat) p.1 + p.2)) +
           (relu (Lhat - p.2) - relu (bilinearL (uHat, vHat) p.1 - p.2))) / 2 := by ring
      rw [hd, abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
      have ha := abs_relu_sub_relu_le_syn (Lhat + p.2) (bilinearL (uHat, vHat) p.1 + p.2)
      have hb := abs_relu_sub_relu_le_syn (Lhat - p.2) (bilinearL (uHat, vHat) p.1 - p.2)
      have hab := abs_add_le
        (relu (Lhat + p.2) - relu (bilinearL (uHat, vHat) p.1 + p.2))
        (relu (Lhat - p.2) - relu (bilinearL (uHat, vHat) p.1 - p.2))
      have h1 : (Lhat + p.2) - (bilinearL (uHat, vHat) p.1 + p.2) =
          (uvHat - uHat * vHat) * p.1 1 1 := by dsimp [Lhat, bilinearL]; ring
      have h2 : (Lhat - p.2) - (bilinearL (uHat, vHat) p.1 - p.2) =
          (uvHat - uHat * vHat) * p.1 1 1 := by dsimp [Lhat, bilinearL]; ring
      rw [h1] at ha; rw [h2] at hb
      have hm1 : |(uvHat - uHat * vHat) * p.1 1 1| ≤ 1 / (8 * (m : ℝ) ^ 2) := by
        rw [abs_mul]
        have := mul_le_mul_of_nonneg_left (hpX 1 1) (abs_nonneg (uvHat - uHat * vHat))
        linarith
      linarith
    have hnoise := (bilinear_bi_lipschitz_and_noise z z hz hz).2.2.2
      (z.1 + δ₁, z.2 + δ₂) η hη
      (by dsimp; simpa only [add_sub_cancel_left] using hδ₁)
      (by dsimp; simpa only [add_sub_cancel_left] using hδ₂)
      p hp
    have htri :
        |denseB1Eval
          ((bilinearReLUMetaDecoder m (z.1 + δ₁, z.2 + δ₂) uHat) 0)
          ((bilinearReLUMetaDecoder m (z.1 + δ₁, z.2 + δ₂) uHat) 1) p -
          bilinearSpec z p| ≤
        |denseB1Eval
          ((bilinearReLUMetaDecoder m (z.1 + δ₁, z.2 + δ₂) uHat) 0)
          ((bilinearReLUMetaDecoder m (z.1 + δ₁, z.2 + δ₂) uHat) 1) p -
          bilinearSpec (uHat, vHat) p| +
        |bilinearSpec (uHat, vHat) p - bilinearSpec z p| := by
      have hid : denseB1Eval
          ((bilinearReLUMetaDecoder m (z.1 + δ₁, z.2 + δ₂) uHat) 0)
          ((bilinearReLUMetaDecoder m (z.1 + δ₁, z.2 + δ₂) uHat) 1) p - bilinearSpec z p =
        (denseB1Eval
          ((bilinearReLUMetaDecoder m (z.1 + δ₁, z.2 + δ₂) uHat) 0)
          ((bilinearReLUMetaDecoder m (z.1 + δ₁, z.2 + δ₂) uHat) 1) p -
          bilinearSpec (uHat, vHat) p) +
        (bilinearSpec (uHat, vHat) p - bilinearSpec z p) := by ring
      rw [hid]
      exact abs_add_le _ _
    linarith

private lemma relu_mono {x y : ℝ} (h : x ≤ y) : relu x ≤ relu y := by
  dsimp [relu]
  exact max_le (le_max_left 0 y) (le_trans h (le_max_right 0 y))

theorem witness2_width_one_capacity_floor : Witness2WidthOneCapacityFloorStmt := by
  intro z c₀ wOut bIn n _hz
  let pNeg : Mat2 × ℝ := (matZero, -1)
  let pZero : Mat2 × ℝ := (matZero, 0)
  let pPos : Mat2 × ℝ := (matZero, 1)
  have hpNeg : pNeg ∈ BilinearDomain := ⟨fun _ _ => by norm_num [pNeg, matZero], by norm_num [pNeg]⟩
  have hpZero : pZero ∈ BilinearDomain := ⟨fun _ _ => by norm_num [pZero, matZero], by norm_num [pZero]⟩
  have hpPos : pPos ∈ BilinearDomain := ⟨fun _ _ => by norm_num [pPos, matZero], by norm_num [pPos]⟩
  have hbNeg : bilinearSpec z pNeg = (1 : ℝ) / 2 := by
    norm_num [pNeg, bilinearSpec, bilinearL, matZero, relu]
  have hbZero : bilinearSpec z pZero = 0 := by
    norm_num [pZero, bilinearSpec, bilinearL, matZero, relu]
  have hbPos : bilinearSpec z pPos = (1 : ℝ) / 2 := by
    norm_num [pPos, bilinearSpec, bilinearL, matZero, relu]
  let g : ℝ → ℝ := fun t => c₀ + wOut * relu (n 4 * t + bIn)
  have hg_eval : ∀ t : ℝ, widthOneShallowReLU c₀ wOut bIn n (matZero, t) = g t := by
    intro t
    dsimp [widthOneShallowReLU, matZero, g]
    ring_nf
  have hbetween : (g (-1) ≤ g 0 ∧ g 0 ≤ g 1) ∨ (g 1 ≤ g 0 ∧ g 0 ≤ g (-1)) := by
    rcases le_total 0 (n 4) with hn | hn
    · have hr1 : relu (n 4 * (-1) + bIn) ≤ relu (n 4 * 0 + bIn) :=
        relu_mono (by linarith)
      have hr2 : relu (n 4 * 0 + bIn) ≤ relu (n 4 * 1 + bIn) :=
        relu_mono (by linarith)
      rcases le_total 0 wOut with hw | hw
      · left
        dsimp [g]
        exact ⟨by linarith [mul_le_mul_of_nonneg_left hr1 hw],
          by linarith [mul_le_mul_of_nonneg_left hr2 hw]⟩
      · right
        dsimp [g]
        exact ⟨by linarith [mul_le_mul_of_nonpos_left hr2 hw],
          by linarith [mul_le_mul_of_nonpos_left hr1 hw]⟩
    · have hr1 : relu (n 4 * 1 + bIn) ≤ relu (n 4 * 0 + bIn) :=
        relu_mono (by linarith)
      have hr2 : relu (n 4 * 0 + bIn) ≤ relu (n 4 * (-1) + bIn) :=
        relu_mono (by linarith)
      rcases le_total 0 wOut with hw | hw
      · right
        dsimp [g]
        exact ⟨by linarith [mul_le_mul_of_nonneg_left hr1 hw],
          by linarith [mul_le_mul_of_nonneg_left hr2 hw]⟩
      · left
        dsimp [g]
        exact ⟨by linarith [mul_le_mul_of_nonpos_left hr2 hw],
          by linarith [mul_le_mul_of_nonpos_left hr1 hw]⟩
  rcases hbetween with ⟨hlo, _hhi⟩ | ⟨hlo, _hhi⟩
  · by_cases h0 : (1 : ℝ) / 4 ≤ |widthOneShallowReLU c₀ wOut bIn n pZero - bilinearSpec z pZero|
    · exact ⟨pZero, hpZero, h0⟩
    · push_neg at h0
      refine ⟨pNeg, hpNeg, ?_⟩
      rw [hg_eval 0, hbZero, sub_zero] at h0
      rw [hg_eval (-1), hbNeg]
      have hg0 : g 0 < (1 : ℝ) / 4 := (abs_lt.mp h0).2
      have hlt : g (-1) < (1 : ℝ) / 4 := lt_of_le_of_lt hlo hg0
      have hsub : g (-1) - (1 : ℝ) / 2 ≤ (1 : ℝ) / 4 - (1 : ℝ) / 2 :=
        sub_le_sub_right (le_of_lt hlt) ((1 : ℝ) / 2)
      calc
        (1 : ℝ) / 4 = -((1 : ℝ) / 4 - (1 : ℝ) / 2) := by norm_num
        _ ≤ -(g (-1) - (1 : ℝ) / 2) := neg_le_neg hsub
        _ ≤ |g (-1) - (1 : ℝ) / 2| := neg_le_abs _
  · by_cases h0 : (1 : ℝ) / 4 ≤ |widthOneShallowReLU c₀ wOut bIn n pZero - bilinearSpec z pZero|
    · exact ⟨pZero, hpZero, h0⟩
    · push_neg at h0
      refine ⟨pPos, hpPos, ?_⟩
      rw [hg_eval 0, hbZero, sub_zero] at h0
      rw [hg_eval 1, hbPos]
      have hg0 : g 0 < (1 : ℝ) / 4 := (abs_lt.mp h0).2
      have hlt : g 1 < (1 : ℝ) / 4 := lt_of_le_of_lt hlo hg0
      have hsub : g 1 - (1 : ℝ) / 2 ≤ (1 : ℝ) / 4 - (1 : ℝ) / 2 :=
        sub_le_sub_right (le_of_lt hlt) ((1 : ℝ) / 2)
      calc
        (1 : ℝ) / 4 = -((1 : ℝ) / 4 - (1 : ℝ) / 2) := by norm_num
        _ ≤ -(g 1 - (1 : ℝ) / 2) := neg_le_neg hsub
        _ ≤ |g 1 - (1 : ℝ) / 2| := neg_le_abs _

theorem discrete_quantized_target_floor : DiscreteQuantizedTargetFloorStmt := by
  intro Θdisc _ _ Dquant Rdisc h_cont
  have hconst : ∀ z₁ ∈ UnitSquare, ∀ z₂ ∈ UnitSquare, Dquant z₁ = Dquant z₂ := by
    intro z₁ _hz₁ z₂ _hz₂
    let γ : ℝ → ℝ × ℝ := fun t => ((1 - t) * z₁.1 + t * z₂.1, (1 - t) * z₁.2 + t * z₂.2)
    have hγ_cont : Continuous γ :=
      (((continuous_const.sub continuous_id).mul continuous_const).add
        (continuous_id.mul continuous_const)).prod_mk
      (((continuous_const.sub continuous_id).mul continuous_const).add
        (continuous_id.mul continuous_const))
    let f : ℝ → Θdisc := fun t => Dquant (γ t)
    have hf_cont : Continuous f := h_cont.comp hγ_cont
    have hf0 : f 0 = Dquant z₁ := by
      dsimp [f, γ]; congr 1; ext <;> ring
    have hf1 : f 1 = Dquant z₂ := by
      dsimp [f, γ]; congr 1; ext <;> ring
    by_contra hne
    let u : Set ℝ := f ⁻¹' {Dquant z₁}
    let v : Set ℝ := f ⁻¹' ({Dquant z₁}ᶜ)
    have hu : IsOpen u := (isOpen_discrete {Dquant z₁}).preimage hf_cont
    have hv : IsOpen v := (isOpen_discrete ({Dquant z₁}ᶜ)).preimage hf_cont
    have hcov : Set.Icc (0 : ℝ) 1 ⊆ u ∪ v := by
      intro t _
      by_cases h : f t = Dquant z₁
      · exact Or.inl h
      · exact Or.inr h
    have hu_ne : (Set.Icc (0 : ℝ) 1 ∩ u).Nonempty :=
      ⟨0, ⟨by norm_num, by norm_num⟩, hf0⟩
    have hv_ne : (Set.Icc (0 : ℝ) 1 ∩ v).Nonempty :=
      ⟨1, ⟨by norm_num, by norm_num⟩, fun h1 => hne (hf1.symm.trans h1).symm⟩
    obtain ⟨t, _, htu, htv⟩ := isPreconnected_Icc u v hu hv hcov hu_ne hv_ne
    exact htv htu
  refine ⟨hconst, ?_⟩
  have hz0 : ((0 : ℝ), (0 : ℝ)) ∈ UnitSquare := by norm_num [UnitSquare]
  have hz1 : ((1 : ℝ), (0 : ℝ)) ∈ UnitSquare := by norm_num [UnitSquare]
  have hx : ((1 : ℝ), (0 : ℝ)) ∈ TwoRayDomain := Or.inl ⟨by norm_num, by norm_num, rfl⟩
  have hD : Dquant (1, 0) = Dquant (0, 0) := hconst (1, 0) hz1 (0, 0) hz0
  set y := Rdisc (Dquant (0, 0)) (1, 0)
  have hs0 : twoRaySpec (0, 0) (1, 0) = 0 := by norm_num [twoRaySpec, relu]
  have hs1 : twoRaySpec (1, 0) (1, 0) = 1 := by norm_num [twoRaySpec, relu]
  by_cases h0 : (1 : ℝ) / 2 ≤ |y - 0|
  · refine ⟨(0, 0), hz0, (1, 0), hx, ?_⟩
    rw [hs0]; exact h0
  · push_neg at h0
    refine ⟨(1, 0), hz1, (1, 0), hx, ?_⟩
    rw [hD, hs1]
    have htri : (1 : ℝ) ≤ |y - 0| + |y - 1| := by
      linarith [le_abs_self (y - 0), neg_le_abs (y - 1)]
    linarith

theorem muat_boundary_taxonomy : MuatBoundaryTaxonomyStmt :=
  ⟨fiber_radius_pointwise_lower_bound,
   fiber_radius_extremum,
   one_scalar_square_lower_bound,
   drop_smoothness_spike_counterexample,
   axis_only_interaction_non_identifiability,
   witness2_width_one_capacity_floor,
   discrete_quantized_target_floor,
   pairwise_anchor_margin_refuted_d3,
   dual_mode_and_ordered_history⟩

end Muat.Synthesis
