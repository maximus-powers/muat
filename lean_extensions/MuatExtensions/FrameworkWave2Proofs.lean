import Mathlib.Data.Fin.Tuple.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring
import MuatExtensions.AddonProofs
import MuatExtensions.FrameworkWave2Spec

noncomputable section

namespace Muat.Extensions

open scoped BigOperators

private lemma singleton_mul_vec_eq {d : ℕ} (i₀ j₀ i : Fin d) (c : ℝ) (q : Fin d → ℝ) :
    (∑ j : Fin d, singletonMat i₀ j₀ c i j * q j) = if i = i₀ then c * q j₀ else 0 := by
  dsimp [singletonMat]
  by_cases hi : i = i₀
  · subst hi
    simp only [true_and, ↓reduceIte]
    rw [Finset.sum_eq_single j₀]
    · simp
    · intro j _ hj
      simp [hj]
    · intro hmem
      exact False.elim (hmem (Finset.mem_univ j₀))
  · simp [hi]

private lemma scaledId_mul_ones_eq {d : ℕ} (a : ℝ) (k : Fin d) :
    (∑ t : Fin d, scaledIdMat a k t * onesProbe t) = a := by
  dsimp [scaledIdMat, onesProbe]
  rw [Finset.sum_eq_single k]
  · simp
  · intro t _ htk
    have hkt : k ≠ t := fun h => htk h.symm
    simp [hkt]
  · intro hmem
    exact False.elim (hmem (Finset.mem_univ k))

private lemma reluScalar_pos_mul {c : ℝ} (hc : 0 < c) (y : ℝ) :
    reluScalar (c * y) = c * reluScalar y := by
  dsimp [reluScalar]
  by_cases hy : 0 ≤ y
  · have hcy : 0 ≤ c * y := mul_nonneg (le_of_lt hc) hy
    rw [max_eq_left hy, max_eq_left hcy]
  · have hy_neg : y < 0 := lt_of_not_ge hy
    have hcy_neg : c * y < 0 := mul_neg_of_pos_of_neg hc hy_neg
    rw [max_eq_right (le_of_lt hy_neg), max_eq_right (le_of_lt hcy_neg), mul_zero]

theorem mixed_cubic_adaptive_stress_and_conditioning :
    MixedCubicAdaptiveStressAndConditioningStmt := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro s u v hu0 hu1 hv0 hv1
    have huv : 0 ≤ u * v := mul_nonneg hu0 hv0
    have hu_sub : 0 ≤ 1 - u := by linarith
    have hv_sub : 0 ≤ 1 - v := by linarith
    have hu2v : 0 ≤ u ^ 2 * v := mul_nonneg (sq_nonneg u) hv0
    have huv2 : 0 ≤ u * v ^ 2 := mul_nonneg hu0 (sq_nonneg v)
    have huv_u : 0 ≤ (u * v) * (1 - u) := mul_nonneg huv hu_sub
    have huv_v : 0 ≤ (u * v) * (1 - v) := mul_nonneg huv hv_sub
    have hlin_u : 0 ≤ (1 - u) * (2 + 3 * v) := mul_nonneg hu_sub (by linarith)
    cases s
    · dsimp [mixedCubicWorld, mixedCubicBase, mixedCubicBump]
      constructor
      · have hid :
            ((2 + u - v + u * v) / 4 - u * v * (u + v - 1) / 8) - (1 : ℝ) / 8 =
              (2 * (1 - v) + (1 + 2 * u) + (u * v) * (1 - u) + (u * v) * (1 - v) + u * v) / 8 := by
          ring
        linarith
      · have hid :
            (7 : ℝ) / 8 - ((2 + u - v + u * v) / 4 - u * v * (u + v - 1) / 8) =
              ((1 - u) * (2 + 3 * v) + (1 - v) + u ^ 2 * v + u * v ^ 2) / 8 := by
          ring
        linarith
    · dsimp [mixedCubicWorld, mixedCubicBase, mixedCubicBump]
      constructor
      · have hid :
            ((2 + u - v + u * v) / 4 + u * v * (u + v - 1) / 8) - (1 : ℝ) / 8 =
              (2 * (1 - v) + (1 + 2 * u) + u * v + u ^ 2 * v + u * v ^ 2) / 8 := by
          ring
        linarith
      · have hid :
            (7 : ℝ) / 8 - ((2 + u - v + u * v) / 4 + u * v * (u + v - 1) / 8) =
              ((1 - u) * (2 + 3 * v) + (1 - v) + (u * v) * (1 - u) + (u * v) * (1 - v)) / 8 := by
          ring
        linarith
  · refine ⟨?_, ?_, ?_⟩
    · intro u v huv
      rcases huv with rfl | rfl <;>
        simp [mixedCubicWorld, mixedCubicBase, mixedCubicBump]
    · norm_num [mixedCubicWorld, mixedCubicBase, mixedCubicBump]
    · norm_num [mixedCubicWorld, mixedCubicBase, mixedCubicBump]
  · intro y
    have h_t : mixedCubicWorld true 1 1 = (7 : ℝ) / 8 := by
      norm_num [mixedCubicWorld, mixedCubicBase, mixedCubicBump]
    have h_f : mixedCubicWorld false 1 1 = (5 : ℝ) / 8 := by
      norm_num [mixedCubicWorld, mixedCubicBase, mixedCubicBump]
    rw [h_t, h_f]
    have htri : (1 : ℝ) / 4 ≤ |y - (7 : ℝ) / 8| + |y - (5 : ℝ) / 8| := by
      have h1 : (1 : ℝ) / 4 = |((7 : ℝ) / 8 - y) + (y - (5 : ℝ) / 8)| := by
        have : ((7 : ℝ) / 8 - y) + (y - (5 : ℝ) / 8) = (1 : ℝ) / 4 := by ring
        rw [this, abs_of_pos (by norm_num)]
      have h2 := abs_add ((7 : ℝ) / 8 - y) (y - (5 : ℝ) / 8)
      rw [abs_sub_comm] at h2
      linarith
    have hm1 : |y - (7 : ℝ) / 8| ≤ max |y - (7 : ℝ) / 8| |y - (5 : ℝ) / 8| :=
      le_max_left _ _
    have hm2 : |y - (5 : ℝ) / 8| ≤ max |y - (7 : ℝ) / 8| |y - (5 : ℝ) / 8| :=
      le_max_right _ _
    linarith
  · refine ⟨?_, ?_⟩
    · norm_num [mixedCubicWorld, mixedCubicBase, mixedCubicBump]
    · intro a b c a' b' c' h1 h2 h3
      dsimp [mixedCubicRemainder] at h1 h2 h3
      refine ⟨by linarith, by linarith, by linarith⟩
  · refine ⟨?_, ?_, ?_⟩
    · intro a b c
      dsimp [mixedCubicCornerExtrap, mixedCubicRemainder]
      ring
    · intro e0 e1 e2 he0 he1 he2
      rw [abs_le] at he0 he1 he2 ⊢
      dsimp [mixedCubicCornerExtrap]
      constructor <;> linarith
    · norm_num [mixedCubicCornerExtrap]

theorem selective_abstention_total_variation_bound :
    SelectiveAbstentionTotalVariationBoundStmt := by
  have h_tv :
      ∀ {n : ℕ} (p q a : Fin n → ℝ),
        (∑ i : Fin n, p i) = 1 →
        (∑ i : Fin n, q i) = 1 →
        (∀ i : Fin n, 0 ≤ a i ∧ a i ≤ 1) →
        |expectedAbstain p a - expectedAbstain q a| ≤ totalVariation p q := by
    intro n p q a hp hq ha
    have hdiff_zero : (∑ i : Fin n, (p i - q i)) = 0 := by
      rw [Finset.sum_sub_distrib, hp, hq, sub_self]
    have hcenter :
        expectedAbstain p a - expectedAbstain q a =
          ∑ i : Fin n, (p i - q i) * (a i - (1 : ℝ) / 2) := by
      dsimp [expectedAbstain]
      have h1 :
          (∑ i : Fin n, p i * a i) - (∑ i : Fin n, q i * a i) =
            (∑ i : Fin n, (p i - q i) * (a i - (1 : ℝ) / 2)) +
              ((1 : ℝ) / 2) * (∑ i : Fin n, (p i - q i)) := by
        rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl fun i _ => by ring
      rw [h1, hdiff_zero, mul_zero, add_zero]
    rw [hcenter]
    have habs_sum :
        |∑ i : Fin n, (p i - q i) * (a i - (1 : ℝ) / 2)| ≤
          ∑ i : Fin n, |(p i - q i) * (a i - (1 : ℝ) / 2)| :=
      Finset.abs_sum_le_sum_abs _ _
    have hterm_le :
        (∑ i : Fin n, |(p i - q i) * (a i - (1 : ℝ) / 2)|) ≤
          ∑ i : Fin n, |p i - q i| * ((1 : ℝ) / 2) := by
      refine Finset.sum_le_sum fun i _ => ?_
      rw [abs_mul]
      have hai : |a i - (1 : ℝ) / 2| ≤ (1 : ℝ) / 2 := by
        rw [abs_le]
        have := ha i
        constructor <;> linarith
      exact mul_le_mul_of_nonneg_left hai (abs_nonneg _)
    have htv_eq :
        (∑ i : Fin n, |p i - q i| * ((1 : ℝ) / 2)) = totalVariation p q := by
      dsimp [totalVariation]
      rw [← Finset.sum_mul]
      ring
    linarith
  refine ⟨h_tv, ?_, ?_, ?_⟩
  · intro n p q a hp hq ha hctrl hmix
    have hq_le : expectedAbstain q a ≤ (2 : ℝ) / 15 := by linarith
    have htv_b := h_tv p q a hp hq ha
    have hle_abs : expectedAbstain p a - expectedAbstain q a ≤
        |expectedAbstain p a - expectedAbstain q a| := le_abs_self _
    exact ⟨hq_le, by linarith⟩
  · dsimp [expectedAbstain, totalVariation]
    simp only [Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons]
    norm_num
  · intro n p a _hp _ha
    rintro ⟨h1, h2⟩
    linarith

theorem two_probe_arbitrary_vs_one_probe_unit_singleton_inversion :
    TwoProbeArbitraryVsOneProbeUnitSingletonInversionStmt := by
  refine ⟨?_, ?_, ?_⟩
  · intro d i₁ j₁ i₂ j₂ a₁ a₂ ha1 ha2 heq
    have ha1_ne : a₁ ≠ 0 := fun h => by simp [h] at ha1
    have hj1_pos : (0 : ℝ) < ordinalProbe j₁ := by
      dsimp [ordinalProbe]
      positivity
    have hj2_pos : (0 : ℝ) < ordinalProbe j₂ := by
      dsimp [ordinalProbe]
      positivity
    have h_at_i1 := congrFun heq i₁
    rw [singleton_mul_vec_eq, singleton_mul_vec_eq, if_pos rfl] at h_at_i1
    have hi_eq : i₁ = i₂ := by
      by_contra hne
      rw [if_neg hne] at h_at_i1
      have hprod_ne : a₁ * ordinalProbe j₁ ≠ 0 := mul_ne_zero ha1_ne (ne_of_gt hj1_pos)
      exact hprod_ne h_at_i1
    rw [if_pos hi_eq] at h_at_i1
    have habs_eq : |a₁ * ordinalProbe j₁| = |a₂ * ordinalProbe j₂| :=
      congrArg abs h_at_i1
    rw [abs_mul, abs_mul, ha1, ha2, one_mul, one_mul,
      abs_of_pos hj1_pos, abs_of_pos hj2_pos] at habs_eq
    dsimp [ordinalProbe] at habs_eq
    have hnat_cast : ((j₁.val : ℝ) : ℝ) = (j₂.val : ℝ) := by linarith
    have hj_eq : j₁ = j₂ := Fin.ext (Nat.cast_inj.mp hnat_cast)
    subst hj_eq
    have ha_eq : a₁ = a₂ := mul_right_cancel₀ (ne_of_gt hj1_pos) h_at_i1
    exact ⟨hi_eq, rfl, ha_eq⟩
  · intro d q₁ hq_inj i₁ j₁ i₂ j₂ c₁ c₂ hc1 _hc2 h_ones h_q1
    have h1 := congrFun h_ones i₁
    rw [singleton_mul_vec_eq, singleton_mul_vec_eq, if_pos rfl] at h1
    dsimp [onesProbe] at h1
    rw [mul_one] at h1
    have hi_eq : i₁ = i₂ := by
      by_contra hne
      rw [if_neg hne] at h1
      exact hc1 h1
    rw [if_pos hi_eq, mul_one] at h1
    have h2 := congrFun h_q1 i₁
    rw [singleton_mul_vec_eq, singleton_mul_vec_eq, if_pos rfl, if_pos hi_eq, ← h1] at h2
    have hq_eq : q₁ j₁ = q₁ j₂ := mul_left_cancel₀ hc1 h2
    exact ⟨hi_eq, hq_inj hq_eq, h1⟩
  · intro d hd i₀ j₀ c a ha_ne heq
    by_cases h0 : i₀.val = 0
    · let k : Fin d := ⟨1, by omega⟩
      have hk_ne : k ≠ i₀ := by
        intro hki
        have hv : k.val = i₀.val := congrArg Fin.val hki
        dsimp [k] at hv
        omega
      have h_at_k := congrFun heq k
      rw [singleton_mul_vec_eq, if_neg hk_ne, scaledId_mul_ones_eq] at h_at_k
      exact ha_ne h_at_k.symm
    · let k : Fin d := ⟨0, by omega⟩
      have hk_ne : k ≠ i₀ := by
        intro hki
        have hv : k.val = i₀.val := congrArg Fin.val hki
        dsimp [k] at hv
        omega
      have h_at_k := congrFun heq k
      rw [singleton_mul_vec_eq, if_neg hk_ne, scaledId_mul_ones_eq] at h_at_k
      exact ha_ne h_at_k.symm

theorem shrinkage_pooling_and_conditional_simplex_rescaling :
    ShrinkagePoolingAndConditionalSimplexRescalingStmt := by
  refine ⟨?_, ?_⟩
  · intro Ω _ m hm w p Y hw hmean horth
    dsimp only
    set mR : ℝ := (m : ℝ)
    have hm_pos : 0 < mR := Nat.cast_pos.mpr hm
    have hm_ne : mR ≠ 0 := ne_of_gt hm_pos
    set pBar : ℝ := (∑ i : Fin m, p i) / mR
    set yBar : Ω → ℝ := fun ω => (∑ i : Fin m, Y i ω) / mR
    set V : ℝ := (∑ i : Fin m, ∑ ω : Ω, w ω * (Y i ω - p i) ^ 2) / mR
    set D : ℝ := (∑ i : Fin m, (p i - pBar) ^ 2) / mR
    set B : ℝ := (1 - (1 : ℝ) / mR) * V
    let Z : Fin m → Ω → ℝ := fun i ω => Y i ω - p i
    let zBar : Ω → ℝ := fun ω => (∑ j : Fin m, Z j ω) / mR
    let δ : Fin m → ℝ := fun i => p i - pBar
    have hcard_m : (∑ _i : Fin m, (1 : ℝ)) = mR := by
      simp [mR]
    have hZ_mean : ∀ i : Fin m, (∑ ω : Ω, w ω * Z i ω) = 0 := by
      intro i
      dsimp [Z]
      have : (∑ ω : Ω, w ω * (Y i ω - p i)) =
          (∑ ω : Ω, w ω * Y i ω) - p i * (∑ ω : Ω, w ω) := by
        rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl fun ω _ => by ring
      rw [this, hmean i, hw, mul_one, sub_self]
    have hzBar_mean : (∑ ω : Ω, w ω * zBar ω) = 0 := by
      dsimp [zBar]
      have h1 : (∑ ω : Ω, w ω * ((∑ j : Fin m, Z j ω) / mR)) =
          (∑ ω : Ω, ∑ j : Fin m, (w ω * Z j ω) / mR) := by
        refine Finset.sum_congr rfl fun ω _ => ?_
        rw [← Finset.sum_div, ← Finset.mul_sum]
        ring
      rw [h1, Finset.sum_comm]
      have h2 : (∑ j : Fin m, ∑ ω : Ω, (w ω * Z j ω) / mR) =
          ∑ j : Fin m, (∑ ω : Ω, w ω * Z j ω) / mR := by
        refine Finset.sum_congr rfl fun j _ => (Finset.sum_div _ _ _).symm
      rw [h2]
      simp [hZ_mean]
    have hyBar_sub : ∀ (i : Fin m) (ω : Ω), yBar ω - p i = zBar ω - δ i := by
      intro i ω
      dsimp [yBar, zBar, Z, δ, pBar]
      have : (∑ j : Fin m, (Y j ω - p j)) = (∑ j : Fin m, Y j ω) - (∑ j : Fin m, p j) :=
        Finset.sum_sub_distrib
      rw [this]
      ring
    have hcross_sum : ∀ i : Fin m,
        (∑ ω : Ω, w ω * (Z i ω * zBar ω)) = (∑ ω : Ω, w ω * (Z i ω) ^ 2) / mR := by
      intro i
      dsimp [zBar]
      have h1 : (∑ ω : Ω, w ω * (Z i ω * ((∑ j : Fin m, Z j ω) / mR))) =
          (∑ ω : Ω, ∑ j : Fin m, (w ω * (Z i ω * Z j ω)) / mR) := by
        refine Finset.sum_congr rfl fun ω _ => ?_
        rw [← Finset.sum_div]
        have hmul : ∑ j : Fin m, w ω * (Z i ω * Z j ω) =
            (w ω * Z i ω) * (∑ j : Fin m, Z j ω) := by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun j _ => by ring
        rw [hmul]
        ring
      have h2 : (∑ ω : Ω, ∑ j : Fin m, (w ω * (Z i ω * Z j ω)) / mR) =
          (∑ j : Fin m, ∑ ω : Ω, w ω * (Z i ω * Z j ω)) / mR := by
        rw [Finset.sum_comm, Finset.sum_div]
        refine Finset.sum_congr rfl fun j _ => (Finset.sum_div _ _ _).symm
      rw [h1, h2, Finset.sum_eq_single i]
      · congr 1
        refine Finset.sum_congr rfl fun ω _ => by ring
      · intro j _ hji
        exact horth i j hji.symm
      · intro hmem
        exact False.elim (hmem (Finset.mem_univ i))
    have hzBar_sq : (∑ ω : Ω, w ω * (zBar ω) ^ 2) = V / mR := by
      have h1 : (∑ ω : Ω, w ω * (zBar ω) ^ 2) =
          (∑ ω : Ω, ∑ i : Fin m, (w ω * (Z i ω * zBar ω)) / mR) := by
        refine Finset.sum_congr rfl fun ω _ => ?_
        rw [← Finset.sum_div]
        have hmul : ∑ i : Fin m, w ω * (Z i ω * zBar ω) =
            (w ω * zBar ω) * (∑ i : Fin m, Z i ω) := by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun i _ => by ring
        rw [hmul]
        dsimp [zBar]
        ring
      have h2 : (∑ ω : Ω, ∑ i : Fin m, (w ω * (Z i ω * zBar ω)) / mR) =
          (∑ i : Fin m, ∑ ω : Ω, w ω * (Z i ω * zBar ω)) / mR := by
        rw [Finset.sum_comm, Finset.sum_div]
        refine Finset.sum_congr rfl fun i _ => (Finset.sum_div _ _ _).symm
      have h3 : (∑ i : Fin m, ∑ ω : Ω, w ω * (Z i ω * zBar ω)) =
          (∑ i : Fin m, ∑ ω : Ω, w ω * (Z i ω) ^ 2) / mR := by
        rw [Finset.sum_div]
        exact Finset.sum_congr rfl fun i _ => hcross_sum i
      rw [h1, h2, h3]
    have hlam_all : ∀ lam : ℝ,
        (∑ i : Fin m, ∑ ω : Ω, w ω * (((1 - lam) * Y i ω + lam * yBar ω) - p i) ^ 2) / mR =
          V - 2 * lam * B + lam ^ 2 * (B + D) := by
      intro lam
      have h_inner : ∀ i : Fin m,
          (∑ ω : Ω, w ω * (((1 - lam) * Y i ω + lam * yBar ω) - p i) ^ 2) =
            (1 - lam) ^ 2 * (∑ ω : Ω, w ω * (Z i ω) ^ 2) +
              2 * (1 - lam) * lam * ((∑ ω : Ω, w ω * (Z i ω) ^ 2) / mR) +
              lam ^ 2 * (V / mR) +
              lam ^ 2 * (δ i) ^ 2 := by
        intro i
        have hdecomp : ∀ ω : Ω,
            w ω * (((1 - lam) * Y i ω + lam * yBar ω) - p i) ^ 2 =
              (1 - lam) ^ 2 * (w ω * (Z i ω) ^ 2) +
                2 * (1 - lam) * lam * (w ω * (Z i ω * zBar ω)) +
                lam ^ 2 * (w ω * (zBar ω) ^ 2) +
                lam ^ 2 * (δ i) ^ 2 * w ω -
                2 * (1 - lam) * lam * δ i * (w ω * Z i ω) -
                2 * lam ^ 2 * δ i * (w ω * zBar ω) := by
          intro ω
          have hy := hyBar_sub i ω
          have hlin : ((1 - lam) * Y i ω + lam * yBar ω) - p i =
              (1 - lam) * Z i ω + lam * (yBar ω - p i) := by
            dsimp [Z]
            ring
          rw [hlin, hy]
          ring
        simp_rw [hdecomp]
        rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib,
          Finset.sum_add_distrib, Finset.sum_add_distrib, Finset.sum_add_distrib,
          ← Finset.mul_sum, ← Finset.mul_sum, ← Finset.mul_sum,
          ← Finset.mul_sum, ← Finset.mul_sum, ← Finset.mul_sum,
          hcross_sum i, hzBar_sq, hw, hZ_mean i, hzBar_mean]
        ring
      simp_rw [h_inner]
      rw [Finset.sum_add_distrib, Finset.sum_add_distrib, Finset.sum_add_distrib,
        ← Finset.mul_sum, ← Finset.mul_sum, ← Finset.sum_div]
      have hconst1 : (∑ _i : Fin m, lam ^ 2 * (V / mR)) = mR * (lam ^ 2 * (V / mR)) := by
        simp [mR]
      have hZ_sum : (∑ i : Fin m, ∑ ω : Ω, w ω * (Z i ω) ^ 2) = mR * V := by
        dsimp [V, Z]
        field_simp [hm_ne]
      have hδ_sum : (∑ i : Fin m, (δ i) ^ 2) = mR * D := by
        dsimp [D, δ]
        field_simp [hm_ne]
      have hδ_lam : (∑ i : Fin m, lam ^ 2 * (δ i) ^ 2) = lam ^ 2 * (mR * D) := by
        rw [← Finset.mul_sum, hδ_sum]
      rw [hconst1, hZ_sum, hδ_lam]
      dsimp [B]
      field_simp [hm_ne]
      ring
    have hpool_eq :
        (∑ i : Fin m, ∑ ω : Ω, w ω * (yBar ω - p i) ^ 2) / mR = V / mR + D := by
      have h1 := hlam_all 1
      have hsimp : ∀ (i : Fin m) (ω : Ω), ((1 - (1 : ℝ)) * Y i ω + (1 : ℝ) * yBar ω) - p i =
          yBar ω - p i := fun _ _ => by ring
      simp_rw [hsimp] at h1
      rw [h1]
      dsimp [B]
      field_simp [hm_ne]
      ring
    refine ⟨hpool_eq, ?_, hlam_all⟩
    rw [hpool_eq]
    dsimp [B]
    have hB_eq : (1 - (1 : ℝ) / mR) * V = V - V / mR := by ring
    rw [hB_eq]
    constructor <;> intro h <;> linarith
  · intro K p a hp_nonneg hp_sum hp0_lt ha0 ha1
    dsimp only
    have h1p0 : 0 < 1 - p 0 := by linarith
    have h1a : 0 < 1 - a := by linarith
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro k
      by_cases hk : k = 0
      · simp [hk, ha0]
      · simp only [hk, ↓reduceIte]
        exact div_nonneg (mul_nonneg (le_of_lt h1a) (hp_nonneg k)) (le_of_lt h1p0)
    · have hp_split : p 0 + ∑ i : Fin K, p i.succ = 1 := by
        rw [← Fin.sum_univ_succ]
        exact hp_sum
      have hp_rest : (∑ i : Fin K, p i.succ) = 1 - p 0 := by linarith
      rw [Fin.sum_univ_succ]
      simp only [↓reduceIte, Fin.succ_ne_zero]
      have hq_succ : (∑ i : Fin K, (1 - a) * p i.succ / (1 - p 0)) =
          ((1 - a) / (1 - p 0)) * (∑ i : Fin K, p i.succ) := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun i _ => by ring
      rw [hq_succ, hp_rest]
      field_simp [ne_of_gt h1p0]
    · simp
    · intro k hk
      simp only [hk, ↓reduceIte]
      field_simp [ne_of_gt h1a, ne_of_gt h1p0]
      ring

theorem source_anchored_delta_vs_signature_synthesis_fiber :
    SourceAnchoredDeltaVsSignatureSynthesisFiberStmt := by
  intro Z Sig K sOf g psi zSrc zTgt xi₁ xi₂
  dsimp only
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro k
    set c := psi (sOf zSrc) zTgt k
    have htri : |xi₁ k - xi₂ k| ≤ |c - (g zTgt k + xi₁ k)| + |c - (g zTgt k + xi₂ k)| := by
      have hid : xi₁ k - xi₂ k = ((g zTgt k + xi₁ k) - c) + (c - (g zTgt k + xi₂ k)) := by ring
      have h2 := abs_add ((g zTgt k + xi₁ k) - c) (c - (g zTgt k + xi₂ k))
      rw [← hid] at h2
      rw [abs_sub_comm (g zTgt k + xi₁ k) c] at h2
      exact h2
    have hm1 : |c - (g zTgt k + xi₁ k)| ≤
        max |c - (g zTgt k + xi₁ k)| |c - (g zTgt k + xi₂ k)| := le_max_left _ _
    have hm2 : |c - (g zTgt k + xi₂ k)| ≤
        max |c - (g zTgt k + xi₁ k)| |c - (g zTgt k + xi₂ k)| := le_max_right _ _
    linarith
  · funext k
    ring
  · funext k
    ring
  · intro k
    ring

private lemma softmax_centered_log_eq {K : ℕ} (logits : Fin (K + 1) → ℝ) (k : Fin (K + 1)) :
    centeredVec (fun j => Real.log (softmaxVec logits j)) k = centeredVec logits k := by
  set D : ℝ := ∑ j : Fin (K + 1), Real.exp (logits j)
  have hD_pos : 0 < D :=
    Finset.sum_pos (fun j _ => Real.exp_pos (logits j)) Finset.univ_nonempty
  have hlog : ∀ j : Fin (K + 1), Real.log (softmaxVec logits j) = logits j - Real.log D := by
    intro j
    dsimp [softmaxVec]
    rw [Real.log_div (ne_of_gt (Real.exp_pos (logits j))) (ne_of_gt hD_pos), Real.log_exp]
  dsimp [centeredVec]
  simp_rw [hlog]
  rw [Finset.sum_sub_distrib]
  have hconst : (∑ _j : Fin (K + 1), Real.log D) = ((K : ℝ) + 1) * Real.log D := by
    simp
  have hK_ne : (K : ℝ) + 1 ≠ 0 := by positivity
  rw [hconst]
  field_simp [hK_ne]
  ring

private lemma exp_neg_tail_bound {x : ℝ} (_hx : 0 < x) :
    0 < Real.exp (-x) / (Real.exp x + Real.exp (-x)) ∧
      Real.exp (-x) / (Real.exp x + Real.exp (-x)) ≤ Real.exp (-2 * x) := by
  have hpos1 : 0 < Real.exp x := Real.exp_pos x
  have hpos2 : 0 < Real.exp (-x) := Real.exp_pos (-x)
  have hden : 0 < Real.exp x + Real.exp (-x) := by linarith
  refine ⟨div_pos hpos2 hden, ?_⟩
  rw [div_le_iff₀ hden]
  have hexp : Real.exp (-2 * x) * Real.exp x = Real.exp (-x) := by
    rw [← Real.exp_add]
    congr 1
    ring
  have hnonneg : 0 ≤ Real.exp (-2 * x) * Real.exp (-x) :=
    mul_nonneg (le_of_lt (Real.exp_pos (-2 * x))) (le_of_lt hpos2)
  linarith

theorem centered_log_ratio_identity_and_tail_amplification :
    CenteredLogRatioIdentityAndTailAmplificationStmt := by
  refine ⟨?_, ?_⟩
  · intro K logits c k
    have hD_pos : 0 < ∑ j : Fin (K + 1), Real.exp (logits j) :=
      Finset.sum_pos (fun j _ => Real.exp_pos (logits j)) Finset.univ_nonempty
    refine ⟨div_pos (Real.exp_pos (logits k)) hD_pos, ?_, softmax_centered_log_eq logits k⟩
    dsimp [softmaxVec]
    simp_rw [Real.exp_add]
    rw [← Finset.sum_mul]
    exact mul_div_mul_right _ _ (ne_of_gt (Real.exp_pos c))
  · intro B M hB hM
    dsimp only
    let l₁ : Fin 2 → ℝ := ![B, -B]
    let l₂ : Fin 2 → ℝ := ![B + M + 1, -(B + M + 1)]
    refine ⟨?_, ?_⟩
    · rw [softmax_centered_log_eq l₂ 0, softmax_centered_log_eq l₁ 0]
      dsimp [centeredVec, l₁, l₂]
      simp only [Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons]
      have harg :
          ((B + M + 1) - ((B + M + 1) + -(B + M + 1)) / ((1 : ℕ) + 1 : ℝ)) -
            (B - (B + -B) / ((1 : ℕ) + 1 : ℝ)) = M + 1 := by
        norm_num
        ring
      rw [harg, abs_of_pos (by linarith)]
    · intro k
      have hBM_pos : 0 < B + M + 1 := by linarith
      obtain ⟨hq1_pos, hq1_le⟩ := exp_neg_tail_bound hB
      obtain ⟨hq2_pos, hq2_le⟩ := exp_neg_tail_bound hBM_pos
      have hexp_mono : Real.exp (-2 * (B + M + 1)) ≤ Real.exp (-2 * B) :=
        Real.exp_le_exp.mpr (by linarith)
      have hq2_leB : Real.exp (-(B + M + 1)) /
          (Real.exp (B + M + 1) + Real.exp (-(B + M + 1))) ≤ Real.exp (-2 * B) :=
        le_trans hq2_le hexp_mono
      fin_cases k
      · dsimp [softmaxVec, l₁, l₂]
        simp only [Fin.sum_univ_two, Fin.zero_eta, Matrix.cons_val_zero, Matrix.cons_val_one,
          Matrix.head_cons]
        have h1_sum : Real.exp B / (Real.exp B + Real.exp (-B)) =
            1 - Real.exp (-B) / (Real.exp B + Real.exp (-B)) := by
          have hden : Real.exp B + Real.exp (-B) ≠ 0 :=
            ne_of_gt (add_pos (Real.exp_pos B) (Real.exp_pos (-B)))
          field_simp [hden]
        have h2_sum : Real.exp (B + M + 1) /
            (Real.exp (B + M + 1) + Real.exp (-(B + M + 1))) =
            1 - Real.exp (-(B + M + 1)) /
              (Real.exp (B + M + 1) + Real.exp (-(B + M + 1))) := by
          have hden : Real.exp (B + M + 1) + Real.exp (-(B + M + 1)) ≠ 0 :=
            ne_of_gt (add_pos (Real.exp_pos _) (Real.exp_pos _))
          field_simp [hden]
        rw [h1_sum, h2_sum, abs_le]
        constructor <;> linarith
      · dsimp [softmaxVec, l₁, l₂]
        simp only [Fin.sum_univ_two, Fin.mk_one, Matrix.cons_val_zero, Matrix.cons_val_one,
          Matrix.head_cons]
        rw [abs_le]
        constructor <;> linarith

theorem balanced_relu_gauge_invariance_vs_raw_weight_fragility :
    BalancedReLUGaugeInvarianceVsRawWeightFragilityStmt := by
  refine ⟨?_, ?_⟩
  · intro H Din Dout wOut wIn bIn σ s hs
    dsimp only
    let wIn' : Fin H → Fin Din → ℝ := fun i j => s (σ i) * wIn (σ i) j
    let bIn' : Fin H → ℝ := fun i => s (σ i) * bIn (σ i)
    let wOut' : Fin Dout → Fin H → ℝ := fun o i => wOut o (σ i) / s (σ i)
    refine ⟨?_, ?_⟩
    · intro x
      funext o
      dsimp [reluLayerForward, wIn', bIn', wOut']
      have hterm : ∀ i : Fin H,
          (wOut o (σ i) / s (σ i)) *
            reluScalar ((∑ j : Fin Din, (s (σ i) * wIn (σ i) j) * x j) + s (σ i) * bIn (σ i)) =
          wOut o (σ i) * reluScalar ((∑ j : Fin Din, wIn (σ i) j * x j) + bIn (σ i)) := by
        intro i
        have hlin : (∑ j : Fin Din, (s (σ i) * wIn (σ i) j) * x j) + s (σ i) * bIn (σ i) =
            s (σ i) * ((∑ j : Fin Din, wIn (σ i) j * x j) + bIn (σ i)) := by
          rw [mul_add, Finset.mul_sum]
          congr 1
          refine Finset.sum_congr rfl fun j _ => by ring
        rw [hlin, reluScalar_pos_mul (hs (σ i))]
        have hs_ne : s (σ i) ≠ 0 := ne_of_gt (hs (σ i))
        field_simp [hs_ne]
        ring
      simp_rw [hterm]
      exact Equiv.sum_comp σ
        (fun k => wOut o k * reluScalar ((∑ j : Fin Din, wIn k j * x j) + bIn k))
    · have henergy : ∀ i : Fin H,
          neuronBalancedEnergySq wOut' wIn' bIn' i =
            neuronBalancedEnergySq wOut wIn bIn (σ i) := by
        intro i
        dsimp [neuronBalancedEnergySq, wOut', wIn', bIn']
        have hs_ne : (s (σ i)) ^ 2 ≠ 0 := pow_ne_zero 2 (ne_of_gt (hs (σ i)))
        have hout : (∑ o : Fin Dout, (wOut o (σ i) / s (σ i)) ^ 2) =
            (∑ o : Fin Dout, (wOut o (σ i)) ^ 2) / (s (σ i)) ^ 2 := by
          rw [Finset.sum_div]
          refine Finset.sum_congr rfl fun o _ => div_pow _ _ 2
        have hin : (∑ j : Fin Din, (s (σ i) * wIn (σ i) j) ^ 2) + (s (σ i) * bIn (σ i)) ^ 2 =
            (s (σ i)) ^ 2 * ((∑ j : Fin Din, (wIn (σ i) j) ^ 2) + (bIn (σ i)) ^ 2) := by
          rw [mul_add, Finset.mul_sum]
          congr 1
          · refine Finset.sum_congr rfl fun j _ => by ring
          · ring
        rw [hout, hin]
        field_simp [hs_ne]
        ring
      have hmap_eq :
          Finset.univ.val.map (neuronBalancedEnergySq wOut' wIn' bIn') =
            Finset.univ.val.map (neuronBalancedEnergySq wOut wIn bIn) := by
        have hcomp : neuronBalancedEnergySq wOut' wIn' bIn' =
            (neuronBalancedEnergySq wOut wIn bIn) ∘ σ := funext henergy
        rw [hcomp, ← Multiset.map_map]
        have huniv : Finset.univ.map σ.toEmbedding = (Finset.univ : Finset (Fin H)) :=
          Finset.map_univ_equiv σ
        have hval : Finset.univ.val.map σ = (Finset.univ : Finset (Fin H)).val :=
          congrArg Finset.val huniv
        rw [hval]
      rw [hmap_eq]
  · intro M hM
    refine ⟨M + 1, by linarith, ?_⟩
    dsimp only
    have hs_pos : 0 < M + 1 := by linarith
    have hs_ne : M + 1 ≠ 0 := ne_of_gt hs_pos
    refine ⟨?_, ?_, ?_⟩
    · intro x
      funext o
      dsimp [reluLayerForward]
      simp only [Fin.sum_univ_one, add_zero]
      have hmul : (M + 1) * x 0 = (M + 1) * (1 * x 0) := by ring
      rw [hmul, reluScalar_pos_mul hs_pos]
      field_simp [hs_ne]
    · dsimp [neuronBalancedEnergySq]
      simp only [Fin.sum_univ_one]
      field_simp [hs_ne]
    · nlinarith [sq_nonneg M, sq_nonneg ((1 : ℝ) / (M + 1))]

theorem passive_clean_gram_isometric_hydra_blindness :
    PassiveCleanGramIsometricHydraBlindnessStmt := by
  have hsqrt_pos : 0 < Real.sqrt 2 := Real.sqrt_pos.mpr (by norm_num)
  have hinv_nonneg : 0 ≤ (1 : ℝ) / Real.sqrt 2 := div_nonneg zero_le_one (le_of_lt hsqrt_pos)
  have hsq2 : (Real.sqrt 2) ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  have hinv_sq : ((1 : ℝ) / Real.sqrt 2) * ((1 : ℝ) / Real.sqrt 2) = (1 : ℝ) / 2 := by
    have : ((1 : ℝ) / Real.sqrt 2) * ((1 : ℝ) / Real.sqrt 2) = 1 / ((Real.sqrt 2) ^ 2) := by ring
    rw [this, hsq2]
  have hinv_pow2 : ((1 : ℝ) / Real.sqrt 2) ^ 2 = (1 : ℝ) / 2 := by
    rw [sq, hinv_sq]
  refine ⟨?_, ?_, ?_⟩
  · intro x hx
    have hrx : reluScalar (1 * x) = x := by
      rw [one_mul]
      exact max_eq_left hx
    have hr0 : reluScalar (0 * x) = 0 := by
      rw [zero_mul]
      exact max_eq_left le_rfl
    have hrh : reluScalar (((1 : ℝ) / Real.sqrt 2) * x) = ((1 : ℝ) / Real.sqrt 2) * x :=
      max_eq_left (mul_nonneg hinv_nonneg hx)
    refine ⟨?_, ?_⟩
    · dsimp [reluLayerForward]
      simp only [Fin.sum_univ_two, Fin.sum_univ_one, Fin.isValue, ↓reduceIte,
        one_ne_zero, add_zero, hrx, hr0]
      ring
    · dsimp [reluLayerForward]
      simp only [Fin.sum_univ_two, Fin.sum_univ_one, add_zero, hrh]
      calc
        ((1 : ℝ) / Real.sqrt 2) * (((1 : ℝ) / Real.sqrt 2) * x) +
            ((1 : ℝ) / Real.sqrt 2) * (((1 : ℝ) / Real.sqrt 2) * x) =
          2 * (((1 : ℝ) / Real.sqrt 2) * ((1 : ℝ) / Real.sqrt 2)) * x := by ring
        _ = x := by rw [hinv_sq]; ring
  · intro x y hx hy
    have hrx : reluScalar (1 * x) = x := by rw [one_mul]; exact max_eq_left hx
    have hry : reluScalar (1 * y) = y := by rw [one_mul]; exact max_eq_left hy
    have hr0x : reluScalar (0 * x) = 0 := by rw [zero_mul]; exact max_eq_left le_rfl
    have hr0y : reluScalar (0 * y) = 0 := by rw [zero_mul]; exact max_eq_left le_rfl
    have hrhx : reluScalar (((1 : ℝ) / Real.sqrt 2) * x) = ((1 : ℝ) / Real.sqrt 2) * x :=
      max_eq_left (mul_nonneg hinv_nonneg hx)
    have hrhy : reluScalar (((1 : ℝ) / Real.sqrt 2) * y) = ((1 : ℝ) / Real.sqrt 2) * y :=
      max_eq_left (mul_nonneg hinv_nonneg hy)
    simp only [Fin.sum_univ_two, Fin.isValue, ↓reduceIte, one_ne_zero,
      hrx, hry, hr0x, hr0y, hrhx, hrhy]
    calc
      x * y + 0 * 0 = 2 * ((1 : ℝ) / 2) * x * y := by ring
      _ = 2 * (((1 : ℝ) / Real.sqrt 2) * ((1 : ℝ) / Real.sqrt 2)) * x * y := by rw [hinv_sq]
      _ = (((1 : ℝ) / Real.sqrt 2) * x) * (((1 : ℝ) / Real.sqrt 2) * y) +
            (((1 : ℝ) / Real.sqrt 2) * x) * (((1 : ℝ) / Real.sqrt 2) * y) := by ring
  · have hr0 : reluScalar (0 * 1) = 0 := by rw [zero_mul]; exact max_eq_left le_rfl
    have hrh1 : reluScalar (((1 : ℝ) / Real.sqrt 2) * 1) = (1 : ℝ) / Real.sqrt 2 := by
      rw [mul_one]
      exact max_eq_left hinv_nonneg
    dsimp [neuronBalancedEnergySq]
    simp only [Fin.sum_univ_one, Fin.isValue, ↓reduceIte, one_ne_zero,
      hr0, hrh1, hinv_sq, hinv_pow2]
    norm_num

theorem expected_multiclass_brier_decomposition :
    ExpectedMulticlassBrierDecompositionStmt := by
  refine ⟨?_, ?_, ?_⟩
  · intro K p q hp_sum
    have h_onehot : ∀ c : Fin K,
        oneHotBrierSq q c = 1 - 2 * q c + ∑ k : Fin K, (q k) ^ 2 := by
      intro c
      dsimp [oneHotBrierSq]
      have hterm : ∀ k : Fin K,
          ((if k = c then (1 : ℝ) else 0) - q k) ^ 2 =
            (if k = c then 1 - 2 * q k else 0) + (q k) ^ 2 := by
        intro k
        by_cases hkc : k = c
        · subst hkc
          simp
          ring
        · simp [hkc]
      simp_rw [hterm]
      rw [Finset.sum_add_distrib, Finset.sum_ite_eq' Finset.univ c (fun k => 1 - 2 * q k)]
      simp
    simp_rw [h_onehot]
    have h_lhs :
        (∑ c : Fin K, p c * (1 - 2 * q c + ∑ k : Fin K, (q k) ^ 2)) =
          (∑ c : Fin K, p c) - 2 * (∑ c : Fin K, p c * q c) +
            (∑ c : Fin K, p c) * (∑ k : Fin K, (q k) ^ 2) := by
      have : ∀ c : Fin K,
          p c * (1 - 2 * q c + ∑ k : Fin K, (q k) ^ 2) =
            p c - 2 * (p c * q c) + p c * (∑ k : Fin K, (q k) ^ 2) := fun _ => by ring
      simp_rw [this]
      rw [Finset.sum_add_distrib, Finset.sum_sub_distrib,
        ← Finset.mul_sum, ← Finset.sum_mul]
    have h_rhs :
        (∑ k : Fin K, (q k - p k) ^ 2) + (1 - ∑ k : Fin K, (p k) ^ 2) =
          1 - 2 * (∑ k : Fin K, p k * q k) + ∑ k : Fin K, (q k) ^ 2 := by
      have : ∀ k : Fin K, (q k - p k) ^ 2 = (q k) ^ 2 - 2 * (p k * q k) + (p k) ^ 2 :=
        fun _ => by ring
      simp_rw [this]
      rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
      ring
    rw [h_lhs, hp_sum, h_rhs]
    ring
  · intro K p q
    refine ⟨Finset.sum_nonneg (fun k _ => sq_nonneg _), ?_⟩
    rw [Finset.sum_eq_zero_iff_of_nonneg (fun k _ => sq_nonneg _)]
    constructor
    · intro hall
      funext k
      have hk := sq_eq_zero_iff.mp (hall k (Finset.mem_univ k))
      linarith
    · rintro rfl k _
      simp
  · intro K p c₀ hp_nonneg hp_sum hc0_pos hc0_lt1
    have hle : ∀ k : Fin K, (p k) ^ 2 ≤ p k := by
      intro k
      have hpk_le1 : p k ≤ 1 := by
        rw [← hp_sum]
        exact Finset.single_le_sum (fun j _ => hp_nonneg j) (Finset.mem_univ k)
      nlinarith [hp_nonneg k]
    have hlt_c0 : (p c₀) ^ 2 < p c₀ := by nlinarith
    have hsum_lt : (∑ k : Fin K, (p k) ^ 2) < ∑ k : Fin K, p k :=
      Finset.sum_lt_sum (fun k _ => hle k) ⟨c₀, Finset.mem_univ c₀, hlt_c0⟩
    rw [hp_sum] at hsum_lt
    linarith

end Muat.Extensions

end
