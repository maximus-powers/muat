import Mathlib.Tactic
import MuatExtensions.AddonProofs
import MuatExtensions.FrameworkWave2Proofs
import MuatExtensions.FrameworkWave3Spec

noncomputable section

namespace Muat.Extensions

open scoped BigOperators Matrix

private lemma fourCornerMeanErr_bilinear (lam1 lam2 : ℝ) :
    fourCornerMeanErr (continuousBilinearProb lam1) (continuousBilinearProb lam2) =
      ((49 : ℝ) / 256) * |lam1 - lam2| := by
  unfold fourCornerMeanErr continuousBilinearProb
  have h1 :
      ((1 : ℝ) / 2 + 1 / 4 * (3 / 4 - 3 / 4) + lam1 / 4 * (3 / 4) * (3 / 4)) -
        ((1 : ℝ) / 2 + 1 / 4 * (3 / 4 - 3 / 4) + lam2 / 4 * (3 / 4) * (3 / 4)) =
        (lam1 - lam2) * (9 / 64) := by ring
  have h2 :
      ((1 : ℝ) / 2 + 1 / 4 * (3 / 4 - 1) + lam1 / 4 * (3 / 4) * 1) -
        ((1 : ℝ) / 2 + 1 / 4 * (3 / 4 - 1) + lam2 / 4 * (3 / 4) * 1) =
        (lam1 - lam2) * (3 / 16) := by ring
  have h3 :
      ((1 : ℝ) / 2 + 1 / 4 * (1 - 3 / 4) + lam1 / 4 * 1 * (3 / 4)) -
        ((1 : ℝ) / 2 + 1 / 4 * (1 - 3 / 4) + lam2 / 4 * 1 * (3 / 4)) =
        (lam1 - lam2) * (3 / 16) := by ring
  have h4 :
      ((1 : ℝ) / 2 + 1 / 4 * (1 - 1) + lam1 / 4 * 1 * 1) -
        ((1 : ℝ) / 2 + 1 / 4 * (1 - 1) + lam2 / 4 * 1 * 1) =
        (lam1 - lam2) * (1 / 4) := by ring
  have ha1 : |(9 : ℝ) / 64| = 9 / 64 := abs_of_nonneg (by norm_num)
  have ha2 : |(3 : ℝ) / 16| = 3 / 16 := abs_of_nonneg (by norm_num)
  have ha3 : |(1 : ℝ) / 4| = 1 / 4 := abs_of_nonneg (by norm_num)
  rw [h1, h2, h3, h4]
  simp only [abs_mul, ha1, ha2, ha3]
  ring

private lemma fourCornerMeanErr_triangle (q f g : ℝ → ℝ → ℝ) :
    fourCornerMeanErr f g ≤ fourCornerMeanErr q f + fourCornerMeanErr q g := by
  unfold fourCornerMeanErr
  have t1 :
      |f (3 / 4) (3 / 4) - g (3 / 4) (3 / 4)| ≤
        |q (3 / 4) (3 / 4) - f (3 / 4) (3 / 4)| +
          |q (3 / 4) (3 / 4) - g (3 / 4) (3 / 4)| := by
    rw [abs_sub_comm (q (3 / 4) (3 / 4)) (f (3 / 4) (3 / 4))]
    exact abs_sub_le _ _ _
  have t2 :
      |f (3 / 4) 1 - g (3 / 4) 1| ≤
        |q (3 / 4) 1 - f (3 / 4) 1| + |q (3 / 4) 1 - g (3 / 4) 1| := by
    rw [abs_sub_comm (q (3 / 4) 1) (f (3 / 4) 1)]
    exact abs_sub_le _ _ _
  have t3 :
      |f 1 (3 / 4) - g 1 (3 / 4)| ≤
        |q 1 (3 / 4) - f 1 (3 / 4)| + |q 1 (3 / 4) - g 1 (3 / 4)| := by
    rw [abs_sub_comm (q 1 (3 / 4)) (f 1 (3 / 4))]
    exact abs_sub_le _ _ _
  have t4 :
      |f 1 1 - g 1 1| ≤ |q 1 1 - f 1 1| + |q 1 1 - g 1 1| := by
    rw [abs_sub_comm (q 1 1) (f 1 1)]
    exact abs_sub_le _ _ _
  linarith

theorem continuous_same_sign_counterfactual_and_menu_floor :
    ContinuousSameSignCounterfactualAndMenuFloorStmt := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro lam u v hlam hu0 hu1 hv0 hv1
    rcases abs_le.mp hlam with ⟨hlam_lo, hlam_hi⟩
    have hconv :
        continuousBilinearProb lam u v =
          (1 - u) * (1 - v) * ((1 : ℝ) / 2) +
          u * (1 - v) * ((3 : ℝ) / 4) +
          (1 - u) * v * ((1 : ℝ) / 4) +
          u * v * ((1 : ℝ) / 2 + lam / 4) := by
      unfold continuousBilinearProb
      ring
    have hw1 : 0 ≤ (1 - u) * (1 - v) := mul_nonneg (by linarith) (by linarith)
    have hw2 : 0 ≤ u * (1 - v) := mul_nonneg hu0 (by linarith)
    have hw3 : 0 ≤ (1 - u) * v := mul_nonneg (by linarith) hv0
    have hw4 : 0 ≤ u * v := mul_nonneg hu0 hv0
    have hwsum :
        (1 - u) * (1 - v) + u * (1 - v) + (1 - u) * v + u * v = 1 := by ring
    rw [hconv]
    constructor
    · nlinarith
    · nlinarith
  · refine ⟨?_, ?_, ?_⟩
    · intro lam1 lam2 u v huv
      rcases huv with rfl | rfl <;>
        · unfold continuousBilinearProb; ring
    · intro q
      rw [Fin.sum_univ_four]
      simp only [illustrativeFourAmps, Matrix.cons_val_zero, Matrix.cons_val_one,
        Matrix.head_cons, Matrix.cons_val_two, Matrix.cons_val_three, Matrix.tail_cons]
      have b0 := fourCornerMeanErr_triangle q
        (continuousBilinearProb (3 / 10)) (continuousBilinearProb (-(3 / 10)))
      have b1 := fourCornerMeanErr_triangle q
        (continuousBilinearProb (3 / 4)) (continuousBilinearProb (-(3 / 4)))
      have b2 := fourCornerMeanErr_triangle q
        (continuousBilinearProb (19 / 20)) (continuousBilinearProb (-(19 / 20)))
      have b3 := fourCornerMeanErr_triangle q
        (continuousBilinearProb (7 / 5)) (continuousBilinearProb (-(7 / 5)))
      rw [fourCornerMeanErr_bilinear] at b0 b1 b2 b3
      norm_num at b0 b1 b2 b3
      rw [abs_of_nonneg (by norm_num)] at b0 b1 b2 b3
      linarith
    · rw [Fin.sum_univ_four]
      simp only [illustrativeFourAmps, Matrix.cons_val_zero, Matrix.cons_val_one,
        Matrix.head_cons, Matrix.cons_val_two, Matrix.cons_val_three, Matrix.tail_cons,
        fourCornerMeanErr_bilinear]
      norm_num
      repeat rw [abs_of_nonneg (by norm_num)]
      norm_num
  · refine ⟨?_, by norm_num, ?_, ?_, ?_, ?_⟩
    · intro c
      rw [Fin.sum_univ_four]
      simp only [illustrativeFourAmps, Matrix.cons_val_zero, Matrix.cons_val_one,
        Matrix.head_cons, Matrix.cons_val_two, Matrix.cons_val_three, Matrix.tail_cons,
        fourCornerMeanErr_bilinear]
      have hc_outer : (11 : ℝ) / 10 ≤ |c - 3 / 10| + |c - 7 / 5| := by
        have htr := abs_sub_le (7 / 5 : ℝ) c (3 / 10)
        rw [abs_sub_comm (7 / 5 : ℝ) c] at htr
        norm_num at htr
        rw [abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 11 / 10)] at htr
        linarith
      have hc_inner : (1 : ℝ) / 5 ≤ |c - 3 / 4| + |c - 19 / 20| := by
        have htr := abs_sub_le (19 / 20 : ℝ) c (3 / 4)
        rw [abs_sub_comm (19 / 20 : ℝ) c] at htr
        norm_num at htr
        rw [abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 1 / 5)] at htr
        linarith
      linarith
    · rw [Fin.sum_univ_four]
      simp only [illustrativeFourAmps, Matrix.cons_val_zero, Matrix.cons_val_one,
        Matrix.head_cons, Matrix.cons_val_two, Matrix.cons_val_three, Matrix.tail_cons,
        fourCornerMeanErr_bilinear]
      norm_num
      repeat rw [abs_of_nonneg (by norm_num)]
      norm_num
    · intro q lamLo lamHi
      constructor
      · exact fourCornerMeanErr_bilinear lamHi lamLo
      · have htr := fourCornerMeanErr_triangle q
          (continuousBilinearProb lamHi) (continuousBilinearProb lamLo)
        rw [fourCornerMeanErr_bilinear] at htr
        linarith
    · rw [fourCornerMeanErr_bilinear]
      norm_num
      repeat rw [abs_of_nonneg (by norm_num)]
      norm_num
    · rw [fourCornerMeanErr_bilinear]
      norm_num
      repeat rw [abs_of_nonneg (by norm_num)]
      norm_num
  · have hn0 : nearestTwoAnchorPos ((3 : ℝ) / 10) = (1 : ℝ) / 5 := by
      unfold nearestTwoAnchorPos
      norm_num
      repeat rw [abs_of_nonneg (by norm_num)]
      norm_num
    have hn1 : nearestTwoAnchorPos ((3 : ℝ) / 4) = (1 : ℝ) / 5 := by
      unfold nearestTwoAnchorPos
      norm_num
      repeat rw [abs_of_nonneg (by norm_num)]
      norm_num
    have hn2 : nearestTwoAnchorPos ((19 : ℝ) / 20) = (3 : ℝ) / 2 := by
      unfold nearestTwoAnchorPos
      norm_num
      repeat rw [abs_of_nonneg (by norm_num)]
      norm_num
    have hn3 : nearestTwoAnchorPos ((7 : ℝ) / 5) = (3 : ℝ) / 2 := by
      unfold nearestTwoAnchorPos
      norm_num
      repeat rw [abs_of_nonneg (by norm_num)]
      norm_num
    refine ⟨hn0, hn1, hn2, hn3, ?_⟩
    rw [Fin.sum_univ_four]
    simp only [illustrativeFourAmps, Matrix.cons_val_zero, Matrix.cons_val_one,
      Matrix.head_cons, Matrix.cons_val_two, Matrix.cons_val_three, Matrix.tail_cons,
      hn0, hn1, hn2, hn3, fourCornerMeanErr_bilinear]
    norm_num
    repeat rw [abs_of_nonneg (by norm_num)]
    norm_num

theorem interior_query_location_bilinear_leverage :
    InteriorQueryLocationBilinearLeverageStmt := by
  refine ⟨?_, ?_, ?_⟩
  · intro u0 v0 lam huv
    unfold recoverBilinearLambda continuousBilinearProb
    field_simp [huv]
    ring
  · intro u0 v0 lam eps huv
    rw [fourCornerMeanErr_bilinear]
    have hdiff :
        recoverBilinearLambda u0 v0 (continuousBilinearProb lam u0 v0 + eps) - lam =
          (4 * eps) / (u0 * v0) := by
      unfold recoverBilinearLambda continuousBilinearProb
      field_simp [huv]
      ring
    rw [hdiff, abs_div, abs_mul]
    have h4 : |(4 : ℝ)| = 4 := by norm_num
    rw [h4]
    have habs_ne : |u0 * v0| ≠ 0 := abs_ne_zero.mpr huv
    field_simp [habs_ne]
    ring
  · norm_num
    repeat rw [abs_of_nonneg (by norm_num)]
    norm_num

private def flipSignAt {M : ℕ} (j : Fin M) : (Fin M → Bool) ≃ (Fin M → Bool) where
  toFun := fun s k => if k = j then !s k else s k
  invFun := fun s k => if k = j then !s k else s k
  left_inv := by
    intro s
    funext k
    by_cases hk : k = j
    · subst hk; simp
    · simp [hk]
  right_inv := by
    intro s
    funext k
    by_cases hk : k = j
    · subst hk; simp
    · simp [hk]

private lemma rademacher_sq {M : ℕ} (sigma : ℝ) (s : Fin M → Bool) (i : Fin M) :
    (rademacherNoise sigma s i) ^ 2 = sigma ^ 2 := by
  unfold rademacherNoise
  cases s i <;> simp

private lemma rademacher_cross_zero {M : ℕ} (sigma : ℝ) {j1 j2 : Fin M} (hne : j1 ≠ j2) :
    (∑ s : Fin M → Bool, rademacherNoise sigma s j1 * rademacherNoise sigma s j2) = 0 := by
  set S := ∑ s : Fin M → Bool, rademacherNoise sigma s j1 * rademacherNoise sigma s j2
  have hflip :
      S = ∑ s : Fin M → Bool,
        rademacherNoise sigma (flipSignAt j1 s) j1 *
          rademacherNoise sigma (flipSignAt j1 s) j2 := by
    symm
    exact Equiv.sum_comp (flipSignAt j1)
      (fun s => rademacherNoise sigma s j1 * rademacherNoise sigma s j2)
  have hneg :
      (∑ s : Fin M → Bool,
        rademacherNoise sigma (flipSignAt j1 s) j1 *
          rademacherNoise sigma (flipSignAt j1 s) j2) = -S := by
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl ?_
    intro s _
    have h1 : rademacherNoise sigma (flipSignAt j1 s) j1 = -rademacherNoise sigma s j1 := by
      unfold rademacherNoise flipSignAt
      dsimp
      simp only [ ↓reduceIte]
      cases s j1 <;> simp
    have h2 : rademacherNoise sigma (flipSignAt j1 s) j2 = rademacherNoise sigma s j2 := by
      unfold rademacherNoise flipSignAt
      dsimp
      have hne' : j2 ≠ j1 := Ne.symm hne
      simp [hne']
    rw [h1, h2]
    ring
  linarith

theorem subdomain_masking_noise_suppression :
    SubdomainMaskingNoiseSuppressionStmt := by
  intro M active delta lev sigma hlev hsig hcard_lo hcard_hi
  set actSet := Finset.univ.filter (fun i : Fin M => active i = true)
  set inactSet := Finset.univ.filter (fun i : Fin M => active i = false)
  have hcard_pos : (0 : ℝ) < (actSet.card : ℝ) := by
    exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hcard_lo)
  have hcard_ne : (actSet.card : ℝ) ≠ 0 := ne_of_gt hcard_pos
  have hbool_pos : (0 : ℝ) < (Fintype.card (Fin M → Bool) : ℝ) := by
    exact_mod_cast Fintype.card_pos
  have hbool_ne : (Fintype.card (Fin M → Bool) : ℝ) ≠ 0 := ne_of_gt hbool_pos
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro eta i hi
    simp [maskedPooledExtrapPred, trueExtrapTarget, hi]
  · intro eta ⟨i0, hi0_inact, hi0_ne⟩
    have hi0_mem : i0 ∈ inactSet := by
      simp [inactSet, hi0_inact]
    have hterm_pos :
        0 < (unpooledExtrapPred active delta lev eta i0 -
              trueExtrapTarget active delta lev i0) ^ 2 := by
      have hval :
          unpooledExtrapPred active delta lev eta i0 -
            trueExtrapTarget active delta lev i0 = lev * eta i0 := by
        simp [unpooledExtrapPred, trueExtrapTarget, hi0_inact]
      rw [hval]
      exact sq_pos_of_ne_zero (mul_ne_zero (ne_of_gt hlev) hi0_ne)
    have hle :
        (unpooledExtrapPred active delta lev eta i0 -
          trueExtrapTarget active delta lev i0) ^ 2 ≤
        ∑ i ∈ inactSet,
          (unpooledExtrapPred active delta lev eta i -
            trueExtrapTarget active delta lev i) ^ 2 := by
      exact Finset.single_le_sum
        (f := fun i =>
          (unpooledExtrapPred active delta lev eta i -
            trueExtrapTarget active delta lev i) ^ 2)
        (fun _ _ => sq_nonneg _) hi0_mem
    exact lt_of_lt_of_le hterm_pos hle
  · have hpt :
        ∀ (s : Fin M → Bool) (i : Fin M),
          (unpooledExtrapPred active delta lev (rademacherNoise sigma s) i -
            trueExtrapTarget active delta lev i) ^ 2 = lev ^ 2 * sigma ^ 2 := by
      intro s i
      have hdiff :
          unpooledExtrapPred active delta lev (rademacherNoise sigma s) i -
            trueExtrapTarget active delta lev i =
          lev * rademacherNoise sigma s i := by
        unfold unpooledExtrapPred trueExtrapTarget
        cases active i
        · simp
        · simp; ring
      rw [hdiff, mul_pow, rademacher_sq]
    simp_rw [hpt, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    have hM : Fintype.card (Fin M) = M := Fintype.card_fin M
    rw [hM]
    field_simp [hbool_ne]
    ring
  · have h_inner :
        ∀ s : Fin M → Bool,
          (∑ i : Fin M,
            (maskedPooledExtrapPred active delta lev (rademacherNoise sigma s) i -
              trueExtrapTarget active delta lev i) ^ 2) =
          (lev ^ 2 / (actSet.card : ℝ)) *
            (∑ j ∈ actSet, rademacherNoise sigma s j) ^ 2 := by
      intro s
      have hsplit :
          (∑ i : Fin M,
            (maskedPooledExtrapPred active delta lev (rademacherNoise sigma s) i -
              trueExtrapTarget active delta lev i) ^ 2) =
          ∑ i ∈ actSet,
            (maskedPooledExtrapPred active delta lev (rademacherNoise sigma s) i -
              trueExtrapTarget active delta lev i) ^ 2 := by
        symm
        refine Finset.sum_subset (Finset.subset_univ _) ?_
        intro i _ hi_not
        have hfalse : active i = false := by
          cases h : active i
          · rfl
          · exfalso; apply hi_not; simp [actSet, h]
        simp [maskedPooledExtrapPred, trueExtrapTarget, hfalse]
      rw [hsplit]
      have hact_term :
          ∀ i ∈ actSet,
            (maskedPooledExtrapPred active delta lev (rademacherNoise sigma s) i -
              trueExtrapTarget active delta lev i) ^ 2 =
            (lev / (actSet.card : ℝ)) ^ 2 *
              (∑ j ∈ actSet, rademacherNoise sigma s j) ^ 2 := by
        intro i hi
        have htrue : active i = true := (Finset.mem_filter.mp hi).2
        have hsum_d :
            (∑ j ∈ actSet, (delta + rademacherNoise sigma s j)) =
              (actSet.card : ℝ) * delta + ∑ j ∈ actSet, rademacherNoise sigma s j := by
          rw [Finset.sum_add_distrib, Finset.sum_const, nsmul_eq_mul]
        have hval :
            maskedPooledExtrapPred active delta lev (rademacherNoise sigma s) i -
              trueExtrapTarget active delta lev i =
            (lev / (actSet.card : ℝ)) * ∑ j ∈ actSet, rademacherNoise sigma s j := by
          unfold maskedPooledExtrapPred trueExtrapTarget
          dsimp
          simp only [htrue, ↓reduceIte]
          change lev * ((∑ j ∈ actSet, (delta + rademacherNoise sigma s j)) / (actSet.card : ℝ)) -
              lev * delta =
            (lev / (actSet.card : ℝ)) * ∑ j ∈ actSet, rademacherNoise sigma s j
          rw [hsum_d]
          field_simp [hcard_ne]
          ring
        rw [hval, mul_pow]
      rw [Finset.sum_congr rfl hact_term, Finset.sum_const, nsmul_eq_mul]
      field_simp [hcard_ne]
      ring
    simp_rw [h_inner, ← Finset.mul_sum]
    have hexpand :
        (∑ s : Fin M → Bool, (∑ j ∈ actSet, rademacherNoise sigma s j) ^ 2) =
          (actSet.card : ℝ) * (Fintype.card (Fin M → Bool) : ℝ) * sigma ^ 2 := by
      have hsq :
          ∀ s : Fin M → Bool,
            (∑ j ∈ actSet, rademacherNoise sigma s j) ^ 2 =
              ∑ j1 ∈ actSet, ∑ j2 ∈ actSet,
                rademacherNoise sigma s j1 * rademacherNoise sigma s j2 := by
        intro s
        rw [sq, Finset.sum_mul]
        refine Finset.sum_congr rfl ?_
        intro j1 _
        rw [Finset.mul_sum]
      simp_rw [hsq]
      rw [Finset.sum_comm]
      have hswap2 :
          (∑ j1 ∈ actSet, ∑ s : Fin M → Bool, ∑ j2 ∈ actSet,
              rademacherNoise sigma s j1 * rademacherNoise sigma s j2) =
          ∑ j1 ∈ actSet, ∑ j2 ∈ actSet, ∑ s : Fin M → Bool,
              rademacherNoise sigma s j1 * rademacherNoise sigma s j2 := by
        refine Finset.sum_congr rfl ?_
        intro j1 _
        exact Finset.sum_comm
      rw [hswap2]
      have hrow :
          ∀ j1 ∈ actSet,
            (∑ j2 ∈ actSet, ∑ s : Fin M → Bool,
              rademacherNoise sigma s j1 * rademacherNoise sigma s j2) =
            (Fintype.card (Fin M → Bool) : ℝ) * sigma ^ 2 := by
        intro j1 hj1
        rw [← Finset.add_sum_erase _ _ hj1]
        have hdiag :
            (∑ s : Fin M → Bool,
              rademacherNoise sigma s j1 * rademacherNoise sigma s j1) =
            (Fintype.card (Fin M → Bool) : ℝ) * sigma ^ 2 := by
          have h1 :
              ∀ s : Fin M → Bool,
                rademacherNoise sigma s j1 * rademacherNoise sigma s j1 = sigma ^ 2 := by
            intro s
            rw [← sq, rademacher_sq]
          simp_rw [h1, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
        have hoff :
            (∑ j2 ∈ actSet.erase j1, ∑ s : Fin M → Bool,
              rademacherNoise sigma s j1 * rademacherNoise sigma s j2) = 0 := by
          refine Finset.sum_eq_zero ?_
          intro j2 hj2
          have hne : j1 ≠ j2 := Ne.symm (Finset.ne_of_mem_erase hj2)
          exact rademacher_cross_zero sigma hne
        rw [hdiag, hoff, add_zero]
      rw [Finset.sum_congr rfl hrow, Finset.sum_const, nsmul_eq_mul]
      ring
    rw [hexpand]
    field_simp [hcard_ne, hbool_ne]
    ring

private lemma frobInner_eq_trace {dout din : ℕ}
    (X Y : Matrix (Fin dout) (Fin din) ℝ) :
    frobInner X Y = Matrix.trace (Xᵀ * Y) := by
  unfold frobInner Matrix.trace
  simp only [Matrix.diag_apply, Matrix.mul_apply, Matrix.transpose_apply]
  exact Finset.sum_comm

private lemma frobInner_orth_conj {dout din : ℕ}
    (X Y : Matrix (Fin dout) (Fin din) ℝ)
    (Qout : Matrix (Fin dout) (Fin dout) ℝ)
    (Qin : Matrix (Fin din) (Fin din) ℝ)
    (hQout1 : Qoutᵀ * Qout = 1)
    (hQin1 : Qinᵀ * Qin = 1) :
    frobInner (Qout * X * Qinᵀ) (Qout * Y * Qinᵀ) = frobInner X Y := by
  rw [frobInner_eq_trace, frobInner_eq_trace]
  have htr : (Qout * X * Qinᵀ)ᵀ * (Qout * Y * Qinᵀ) = Qin * (Xᵀ * Y) * Qinᵀ := by
    rw [Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose]
    calc
      (Qin * (Xᵀ * Qoutᵀ)) * (Qout * Y * Qinᵀ)
          = Qin * (Xᵀ * (Qoutᵀ * Qout) * Y) * Qinᵀ := by
            simp only [Matrix.mul_assoc]
      _ = Qin * (Xᵀ * Y) * Qinᵀ := by
            rw [hQout1, Matrix.mul_one]
  rw [htr, Matrix.trace_mul_comm]
  have hqin : Qinᵀ * (Qin * (Xᵀ * Y)) = Xᵀ * Y := by
    rw [← Matrix.mul_assoc, hQin1, Matrix.one_mul]
  rw [hqin]

theorem orthogonal_gauge_equivariant_local_frame_edit :
    OrthogonalGaugeEquivariantLocalFrameEditStmt := by
  constructor
  · intro m dout din W A G Qout Qin alpha beta hQo1 _hQo2 hQi1 _hQi2
    dsimp
    have hM :
        localFrameOuterUpdate (G * Qoutᵀ) (A * Qinᵀ) =
          Qout * localFrameOuterUpdate G A * Qinᵀ := by
      unfold localFrameOuterUpdate
      rw [Matrix.transpose_mul, Matrix.transpose_transpose]
      simp only [Matrix.neg_mul, Matrix.mul_neg, Matrix.mul_assoc]
    refine ⟨hM, ?_, ?_, ?_⟩
    · rw [hM]
      exact frobInner_orth_conj (localFrameOuterUpdate G A) W Qout Qin hQo1 hQi1
    · exact frobInner_orth_conj W W Qout Qin hQo1 hQi1
    · rw [hM]
      have hcomb :
          Qout * W * Qinᵀ + alpha • (Qout * W * Qinᵀ) +
            beta • (Qout * localFrameOuterUpdate G A * Qinᵀ) =
          Qout * (W + alpha • W + beta • localFrameOuterUpdate G A) * Qinᵀ := by
        simp only [Matrix.add_mul, Matrix.mul_add, Matrix.smul_mul, Matrix.mul_smul]
      rw [hcomb, Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose]
      set S := (W + alpha • W + beta • localFrameOuterUpdate G A)ᵀ
      calc
        ((A * Qinᵀ) * (Qin * (S * Qoutᵀ))) * Qout
            = A * (Qinᵀ * Qin) * S * (Qoutᵀ * Qout) := by
              simp only [Matrix.mul_assoc]
        _ = A * S := by
              rw [hQi1, hQo1, Matrix.mul_one, Matrix.mul_one]
  · intro d hd
    constructor
    · intro alpha Q hQQ
      rw [Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one, hQQ]
    · intro u v ⟨i0, hui0⟩ ⟨j0, hvj0⟩
      set M : Matrix (Fin d) (Fin d) ℝ := Matrix.of (fun i j => u i * v j)
      by_cases h_off : ∃ j1 : Fin d, j1 ≠ i0 ∧ v j1 ≠ 0
      · rcases h_off with ⟨j1, hj1_ne, hvj1⟩
        let dvec : Fin d → ℝ := fun k => if k = i0 then -1 else 1
        let Q : Matrix (Fin d) (Fin d) ℝ := Matrix.diagonal dvec
        have hQt : Qᵀ = Q := Matrix.diagonal_transpose dvec
        have hQQ : Q * Q = 1 := by
          dsimp [Q]
          rw [Matrix.diagonal_mul_diagonal]
          have h1 : (fun k : Fin d => dvec k * dvec k) = fun _ => (1 : ℝ) := by
            funext k
            dsimp [dvec]
            by_cases hk : k = i0 <;> simp [hk]
          rw [h1, Matrix.diagonal_one]
        refine ⟨Q, ?_, ?_, ?_⟩
        · rw [hQt]; exact hQQ
        · rw [hQt]; exact hQQ
        · intro h_eq
          have hentry := congr_fun (congr_fun h_eq i0) j1
          have hlhs : (Q * M * Qᵀ) i0 j1 = -(u i0 * v j1) := by
            rw [hQt]
            dsimp [Q, M]
            rw [Matrix.mul_diagonal, Matrix.diagonal_mul]
            dsimp [dvec]
            simp [hj1_ne]
          have hrhs : M i0 j1 = u i0 * v j1 := rfl
          rw [hlhs, hrhs] at hentry
          have hprod_ne : u i0 * v j1 ≠ 0 := mul_ne_zero hui0 hvj1
          have hprod_zero : u i0 * v j1 = 0 := by linarith
          exact hprod_ne hprod_zero
      · push_neg at h_off
        have hj0_eq : j0 = i0 := by
          by_contra hne
          exact hvj0 (h_off j0 hne)
        have hvi0 : v i0 ≠ 0 := by
          rw [← hj0_eq]
          exact hvj0
        let k1 : Fin d :=
          if h0 : i0.1 = 0 then ⟨1, by omega⟩ else ⟨0, by omega⟩
        have hk1_ne : k1 ≠ i0 := by
          intro heq
          have hval : k1.1 = i0.1 := congr_arg Fin.val heq
          dsimp [k1] at hval
          by_cases h0 : i0.1 = 0
          · simp [h0] at hval
          · simp [h0] at hval
            exact h0 hval.symm
        have hvk1 : v k1 = 0 := h_off k1 hk1_ne
        let sig : Equiv.Perm (Fin d) := Equiv.swap i0 k1
        let Q : Matrix (Fin d) (Fin d) ℝ :=
          Matrix.of (fun r c => if c = sig r then 1 else 0)
        have hQt : Qᵀ = Q := by
          ext r c
          simp only [Q, Matrix.transpose_apply, Matrix.of_apply]
          by_cases h : r = sig c
          · subst h
            simp [sig, Equiv.swap_apply_self]
          · have h2 : c ≠ sig r := by
              intro hc
              apply h
              rw [hc]
              simp [sig, Equiv.swap_apply_self]
            simp [h, h2]
        have hQQ : Q * Q = 1 := by
          ext r s
          simp only [Q, Matrix.mul_apply, Matrix.of_apply, ite_mul, one_mul, zero_mul,
            Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte, Matrix.one_apply]
          have hinv : sig (sig r) = r := Equiv.swap_apply_self i0 k1 r
          rw [hinv]
          by_cases hrs : r = s
          · subst hrs; simp
          · have hsr : s ≠ r := Ne.symm hrs
            simp [hrs, hsr]
        refine ⟨Q, ?_, ?_, ?_⟩
        · rw [hQt]; exact hQQ
        · rw [hQt]; exact hQQ
        · intro h_eq
          have hentry := congr_fun (congr_fun h_eq i0) i0
          have hlhs : (Q * M * Qᵀ) i0 i0 = 0 := by
            simp only [Q, M, Matrix.mul_apply, Matrix.transpose_apply, Matrix.of_apply,
              ite_mul, one_mul, zero_mul, mul_ite, mul_one, mul_zero,
              Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
            have hsw : sig i0 = k1 := Equiv.swap_apply_left i0 k1
            rw [hsw, hvk1, mul_zero]
          have hrhs : M i0 i0 = u i0 * v i0 := rfl
          rw [hlhs, hrhs] at hentry
          exact (mul_ne_zero hui0 hvi0) hentry.symm

end Muat.Extensions
