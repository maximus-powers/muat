import Mathlib.LinearAlgebra.Basis.VectorSpace
import Mathlib.Tactic
import MuatExtensions.AddonProofs
import MuatExtensions.FrameworkWave2Proofs
import MuatExtensions.FrameworkWave3Proofs
import MuatExtensions.FrameworkWave4Spec

noncomputable section

namespace Muat.Extensions

open scoped BigOperators

private lemma pair_sum_le_univ_of_nonneg {K : ℕ} (f : Fin K → ℝ)
    (hf : ∀ k : Fin K, 0 ≤ f k) {i j : Fin K} (hne : j ≠ i) :
    f i + f j ≤ ∑ k : Fin K, f k := by
  have hpair : ∑ k ∈ ({i, j} : Finset (Fin K)), f k = f i + f j :=
    Finset.sum_pair hne.symm
  rw [← hpair]
  exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _)
    (fun k _ _ => hf k)

private lemma finiteTV_nonneg {α : Type} [Fintype α] (p q : α → ℝ) :
    0 ≤ finiteTV p q := by
  unfold finiteTV
  have hs : 0 ≤ ∑ x : α, |p x - q x| :=
    Finset.sum_nonneg (fun x _ => abs_nonneg _)
  linarith

private lemma l2DiffSq_nonneg {K : ℕ} (p q : Fin K → ℝ) :
    0 ≤ l2DiffSq p q := by
  unfold l2DiffSq
  exact Finset.sum_nonneg (fun k _ => sq_nonneg _)

private lemma abs_ite_sub_ite_le_one (P Q : Prop) [Decidable P] [Decidable Q] :
    |(if P then (1 : ℝ) else 0) - (if Q then (1 : ℝ) else 0)| ≤ 1 := by
  split_ifs <;> norm_num

private lemma oneHotBin_tv_sum_ge_one (v : Fin 2 → ℝ) :
    1 ≤ finiteTV v (oneHotBin false) + finiteTV v (oneHotBin true) := by
  unfold finiteTV oneHotBin
  rw [Fin.sum_univ_two, Fin.sum_univ_two]
  simp only [Bool.false_eq_true, ↓reduceIte, Matrix.cons_val_zero, Matrix.cons_val_one,
    Matrix.head_cons, sub_zero]
  have h0 : (1 : ℝ) ≤ |v 0 - 1| + |v 0| := by
    have ht := abs_sub_le (1 : ℝ) (v 0) 0
    rw [abs_sub_comm (1 : ℝ) (v 0), sub_zero, sub_zero] at ht
    norm_num at ht
    linarith
  have h1 : (1 : ℝ) ≤ |v 1| + |v 1 - 1| := by
    have ht := abs_sub_le (0 : ℝ) (v 1) 1
    rw [abs_sub_comm (0 : ℝ) (v 1), sub_zero] at ht
    norm_num at ht
    linarith
  linarith

theorem hierarchical_two_level_policy_total_variation_decomposition :
    HierarchicalTwoLevelPolicyTotalVariationDecompositionStmt := by
  refine ⟨?_, ?_, ?_⟩
  · intro G C a b r s ha ha_sum hb hb_sum hr hr_sum hs hs_sum
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro gc
      exact mul_nonneg (ha gc.1) (hr gc.1 gc.2)
    · unfold twoLevelPolicy
      rw [Fintype.sum_prod_type]
      have hrow : ∀ g : Fin G, ∑ c : Fin C, a g * r g c = a g := by
        intro g
        rw [← Finset.mul_sum, hr_sum g, mul_one]
      simp_rw [hrow]
      exact ha_sum
    · unfold finiteTV twoLevelPolicy
      rw [Fintype.sum_prod_type]
      have h_lo : ∀ g : Fin G, |a g - b g| ≤ ∑ c : Fin C, |a g * r g c - b g * s g c| := by
        intro g
        have h_eq : a g - b g = ∑ c : Fin C, (a g * r g c - b g * s g c) := by
          rw [Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum, hr_sum g, hs_sum g]
          ring
        rw [h_eq]
        exact Finset.abs_sum_le_sum_abs _ _
      have hsum : ∑ g : Fin G, |a g - b g| ≤
          ∑ g : Fin G, ∑ c : Fin C, |a g * r g c - b g * s g c| :=
        Finset.sum_le_sum (fun g _ => h_lo g)
      linarith
    · unfold finiteTV twoLevelPolicy
      rw [Fintype.sum_prod_type]
      have h_hi : ∀ g : Fin G,
          ∑ c : Fin C, |a g * r g c - b g * s g c| ≤
            |a g - b g| + min (a g) (b g) * (∑ c : Fin C, |r g c - s g c|) := by
        intro g
        rcases le_total (a g) (b g) with hab | hba
        · rw [min_eq_left hab, abs_of_nonpos (sub_nonpos.mpr hab)]
          have hc : ∀ c : Fin C,
              |a g * r g c - b g * s g c| ≤
                (b g - a g) * s g c + a g * |r g c - s g c| := by
            intro c
            have hdecomp : a g * r g c - b g * s g c =
                -((b g - a g) * s g c) + a g * (r g c - s g c) := by ring
            rw [hdecomp]
            have htr := abs_add (-((b g - a g) * s g c)) (a g * (r g c - s g c))
            rw [abs_neg, abs_of_nonneg (mul_nonneg (sub_nonneg.mpr hab) (hs g c)),
              abs_mul, abs_of_nonneg (ha g)] at htr
            exact htr
          calc ∑ c : Fin C, |a g * r g c - b g * s g c|
              ≤ ∑ c : Fin C, ((b g - a g) * s g c + a g * |r g c - s g c|) :=
                Finset.sum_le_sum (fun c _ => hc c)
            _ = (b g - a g) * (∑ c : Fin C, s g c) + a g * (∑ c : Fin C, |r g c - s g c|) := by
                rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
            _ = -(a g - b g) + a g * (∑ c : Fin C, |r g c - s g c|) := by
                rw [hs_sum g]; ring
        · rw [min_eq_right hba, abs_of_nonneg (sub_nonneg.mpr hba)]
          have hc : ∀ c : Fin C,
              |a g * r g c - b g * s g c| ≤
                (a g - b g) * r g c + b g * |r g c - s g c| := by
            intro c
            have hdecomp : a g * r g c - b g * s g c =
                (a g - b g) * r g c + b g * (r g c - s g c) := by ring
            rw [hdecomp]
            have htr := abs_add ((a g - b g) * r g c) (b g * (r g c - s g c))
            rw [abs_of_nonneg (mul_nonneg (sub_nonneg.mpr hba) (hr g c)),
              abs_mul, abs_of_nonneg (hb g)] at htr
            exact htr
          calc ∑ c : Fin C, |a g * r g c - b g * s g c|
              ≤ ∑ c : Fin C, ((a g - b g) * r g c + b g * |r g c - s g c|) :=
                Finset.sum_le_sum (fun c _ => hc c)
            _ = (a g - b g) * (∑ c : Fin C, r g c) + b g * (∑ c : Fin C, |r g c - s g c|) := by
                rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
            _ = (a g - b g) + b g * (∑ c : Fin C, |r g c - s g c|) := by
                rw [hr_sum g]; ring
      have hsum : ∑ g : Fin G, ∑ c : Fin C, |a g * r g c - b g * s g c| ≤
          (∑ g : Fin G, |a g - b g|) +
            ∑ g : Fin G, min (a g) (b g) * (∑ c : Fin C, |r g c - s g c|) := by
        rw [← Finset.sum_add_distrib]
        exact Finset.sum_le_sum (fun g _ => h_hi g)
      have hdiv : (∑ g : Fin G, min (a g) (b g) * ((∑ c : Fin C, |r g c - s g c|) / 2)) =
          (∑ g : Fin G, min (a g) (b g) * (∑ c : Fin C, |r g c - s g c|)) / 2 := by
        rw [Finset.sum_div]
        refine Finset.sum_congr rfl (fun g _ => ?_)
        ring
      rw [hdiv]
      linarith
  · intro G C a r s ha _ha_sum
    refine ⟨?_, ?_⟩
    · simp [finiteTV]
    · unfold finiteTV twoLevelPolicy
      rw [Fintype.sum_prod_type, Finset.sum_div]
      refine Finset.sum_congr rfl (fun g _ => ?_)
      have hrow : ∑ c : Fin C, |a g * r g c - a g * s g c| =
          a g * ∑ c : Fin C, |r g c - s g c| := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl (fun c _ => ?_)
        have hsub : a g * r g c - a g * s g c = a g * (r g c - s g c) := by ring
        rw [hsub, abs_mul, abs_of_nonneg (ha g)]
      rw [hrow]
      ring
  · refine ⟨by norm_num, by norm_num, ?_⟩
    intro a ha0 ha1 hasum rSwap sSwap
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro g c
      fin_cases g <;> fin_cases c <;> simp [rSwap, sSwap]
    · intro g
      fin_cases g <;> simp [rSwap, sSwap, Fin.sum_univ_two]
    · simp [finiteTV]
    · unfold finiteTV twoLevelPolicy
      rw [Fintype.sum_prod_type, Fin.sum_univ_two, Fin.sum_univ_two, Fin.sum_univ_two]
      simp only [rSwap, sSwap, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons,
        mul_one, mul_zero, sub_zero, zero_sub, abs_neg,
        abs_of_pos ha0, abs_of_pos ha1]
      linarith

theorem sibling_retention_denominator_inversion_and_collapse_counterexample :
    SiblingRetentionDenominatorInversionAndCollapseCounterexampleStmt := by
  refine ⟨?_, ?_, ?_⟩
  · intro K a b c d
    have hzero : (a = b ∨ c = d) → siblingPromptScore a b c d = 0 := by
      intro h
      rcases h with rfl | rfl <;>
        · unfold siblingPromptScore; ring
    refine ⟨hzero, ?_⟩
    unfold siblingPromptScore
    have hu1 := abs_ite_sub_ite_le_one (c = a) (c = b)
    have hu2 := abs_ite_sub_ite_le_one (d = b) (d = a)
    rcases abs_le.mp hu1 with ⟨l1, r1⟩
    rcases abs_le.mp hu2 with ⟨l2, r2⟩
    exact abs_le.mpr ⟨by linarith, by linarith⟩
  · intro N K w a b c d hw
    let hScore : Fin N → ℝ := fun i => siblingPromptScore (a i) (b i) (c i) (d i)
    have h_vanish : ∀ i : Fin N,
        i ∉ disagreeFinset a b ∩ disagreeFinset c d → hScore i = 0 := by
      intro i hi
      simp only [disagreeFinset, Finset.mem_inter, Finset.mem_filter, Finset.mem_univ,
        true_and] at hi
      by_cases hab : a i = b i
      · unfold hScore siblingPromptScore; rw [hab]; ring
      · have hcd : c i = d i := by
          by_contra hne
          exact hi ⟨hab, hne⟩
        unfold hScore siblingPromptScore; rw [hcd]; ring
    have h_abs_le : ∀ i : Fin N, |hScore i| ≤ 1 := by
      intro i
      unfold hScore siblingPromptScore
      have hu1 := abs_ite_sub_ite_le_one (c i = a i) (c i = b i)
      have hu2 := abs_ite_sub_ite_le_one (d i = b i) (d i = a i)
      rcases abs_le.mp hu1 with ⟨l1, r1⟩
      rcases abs_le.mp hu2 with ⟨l2, r2⟩
      exact abs_le.mpr ⟨by linarith, by linarith⟩
    have h_sum_src : ∑ i ∈ disagreeFinset a b, w i * hScore i =
        ∑ i : Fin N, w i * hScore i := by
      refine Finset.sum_subset (Finset.subset_univ _) (fun i _ hi => ?_)
      have hab : a i = b i := by
        simp only [disagreeFinset, Finset.mem_filter, Finset.mem_univ, true_and, not_not] at hi
        exact hi
      have hz : hScore i = 0 := by
        unfold hScore siblingPromptScore; rw [hab]; ring
      rw [hz, mul_zero]
    have h_sum_edit : ∑ i ∈ disagreeFinset c d, w i * hScore i =
        ∑ i : Fin N, w i * hScore i := by
      refine Finset.sum_subset (Finset.subset_univ _) (fun i _ hi => ?_)
      have hcd : c i = d i := by
        simp only [disagreeFinset, Finset.mem_filter, Finset.mem_univ, true_and, not_not] at hi
        exact hi
      have hz : hScore i = 0 := by
        unfold hScore siblingPromptScore; rw [hcd]; ring
      rw [hz, mul_zero]
    have h_sum_inter : ∑ i ∈ disagreeFinset a b ∩ disagreeFinset c d, w i * hScore i =
        ∑ i : Fin N, w i * hScore i := by
      refine Finset.sum_subset (Finset.subset_univ _) (fun i _ hi => ?_)
      rw [h_vanish i hi, mul_zero]
    refine ⟨h_vanish, ?_, ?_, ?_⟩
    · unfold weightedSiblingRetention
      by_cases hm : weightedMass w (disagreeFinset a b) = 0
      · have hw0 : ∀ i ∈ disagreeFinset a b, w i = 0 :=
          (Finset.sum_eq_zero_iff_of_nonneg (fun i _ => hw i)).mp hm
        have hs0 : ∑ i ∈ disagreeFinset a b, w i * hScore i = 0 :=
          Finset.sum_eq_zero (fun i hi => by rw [hw0 i hi, zero_mul])
        rw [hm, zero_mul, ← h_sum_src]
        exact hs0.symm
      · change weightedMass w (disagreeFinset a b) *
            ((∑ i ∈ disagreeFinset a b, w i * hScore i) /
              weightedMass w (disagreeFinset a b)) =
          ∑ i : Fin N, w i * hScore i
        rw [mul_div_cancel₀ _ hm, h_sum_src]
    · unfold weightedSiblingRetention
      by_cases hm : weightedMass w (disagreeFinset c d) = 0
      · have hw0 : ∀ i ∈ disagreeFinset c d, w i = 0 :=
          (Finset.sum_eq_zero_iff_of_nonneg (fun i _ => hw i)).mp hm
        have hs0 : ∑ i ∈ disagreeFinset c d, w i * hScore i = 0 :=
          Finset.sum_eq_zero (fun i hi => by rw [hw0 i hi, zero_mul])
        rw [hm, zero_mul, ← h_sum_edit]
        exact hs0.symm
      · change weightedMass w (disagreeFinset c d) *
            ((∑ i ∈ disagreeFinset c d, w i * hScore i) /
              weightedMass w (disagreeFinset c d)) =
          ∑ i : Fin N, w i * hScore i
        rw [mul_div_cancel₀ _ hm, h_sum_edit]
    · intro hm_pos
      unfold weightedSiblingRetention
      rw [abs_div, abs_of_pos hm_pos]
      refine div_le_div_of_nonneg_right ?_ (le_of_lt hm_pos)
      change |∑ i ∈ disagreeFinset a b, w i * hScore i| ≤
        weightedMass w (disagreeFinset a b ∩ disagreeFinset c d)
      rw [h_sum_src, ← h_sum_inter]
      calc |∑ i ∈ disagreeFinset a b ∩ disagreeFinset c d, w i * hScore i|
          ≤ ∑ i ∈ disagreeFinset a b ∩ disagreeFinset c d, |w i * hScore i| :=
            Finset.abs_sum_le_sum_abs _ _
        _ ≤ ∑ i ∈ disagreeFinset a b ∩ disagreeFinset c d, w i := by
            refine Finset.sum_le_sum (fun i _ => ?_)
            rw [abs_mul, abs_of_nonneg (hw i)]
            exact mul_le_of_le_one_right (hw i) (h_abs_le i)
        _ = weightedMass w (disagreeFinset a b ∩ disagreeFinset c d) := rfl
  · dsimp only
    have hdSrc : disagreeFinset (fun _ : Fin 6 => (0 : Fin 2)) (fun _ => 1) = Finset.univ := by
      ext i; fin_cases i <;> decide
    have hdEdit : disagreeFinset (fun _ : Fin 6 => (0 : Fin 2))
        (fun i : Fin 6 => if i = 0 then (1 : Fin 2) else 0) = {0} := by
      ext i; fin_cases i <;> decide
    have h01 : (0 : Fin 2) ≠ 1 := by decide
    have h10 : (1 : Fin 2) ≠ 0 := by decide
    have hsc0 : siblingPromptScore (0 : Fin 2) 1 0 1 = 1 := by
      unfold siblingPromptScore
      simp only [h01, h10, ↓reduceIte]
      norm_num
    have hsc_same : siblingPromptScore (0 : Fin 2) 1 0 0 = 0 := by
      unfold siblingPromptScore
      ring
    have hsc_ite : ∀ i : Fin 6,
        (1 : ℝ) * siblingPromptScore (0 : Fin 2) 1 0 (if i = 0 then 1 else 0) =
          if i = 0 then (1 : ℝ) else 0 := by
      intro i
      by_cases hi : i = 0
      · subst hi; simp [hsc0]
      · simp [hi, hsc_same]
    rw [hdSrc, hdEdit, Finset.univ_inter]
    unfold weightedSiblingRetention weightedMass
    simp_rw [hsc_ite]
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, Finset.card_singleton,
      nsmul_eq_mul, Finset.sum_ite_eq', Finset.mem_univ, Finset.mem_singleton, ↓reduceIte]
    norm_num

theorem argmax_margin_stability_and_low_margin_population_flip_bound :
    ArgmaxMarginStabilityAndLowMarginPopulationFlipBoundStmt := by
  refine ⟨?_, ?_, ?_⟩
  · intro K p q cStar cHat m hm hne hmarg hflip
    have hsum_uv : m ≤ (p cStar - q cStar) + (q cHat - p cHat) := by linarith
    have habs_uv : (p cStar - q cStar) + (q cHat - p cHat) ≤
        |p cStar - q cStar| + |p cHat - q cHat| := by
      have h1 : p cStar - q cStar ≤ |p cStar - q cStar| := le_abs_self _
      have h2 : q cHat - p cHat ≤ |p cHat - q cHat| := by
        rw [abs_sub_comm]
        exact le_abs_self _
      linarith
    have htv_pair : |p cStar - q cStar| + |p cHat - q cHat| ≤
        ∑ k : Fin K, |p k - q k| :=
      pair_sum_le_univ_of_nonneg (fun k => |p k - q k|) (fun _ => abs_nonneg _) hne
    have hl2_pair : (p cStar - q cStar) ^ 2 + (p cHat - q cHat) ^ 2 ≤
        ∑ k : Fin K, (p k - q k) ^ 2 :=
      pair_sum_le_univ_of_nonneg (fun k => (p k - q k) ^ 2) (fun _ => sq_nonneg _) hne
    have hsq_uv : m ^ 2 ≤ 2 * ((p cStar - q cStar) ^ 2 + (p cHat - q cHat) ^ 2) := by
      have hdiff_sq : 0 ≤ ((p cStar - q cStar) - (q cHat - p cHat)) ^ 2 := sq_nonneg _
      nlinarith
    refine ⟨?_, ?_⟩
    · unfold finiteTV; linarith
    · unfold l2DiffSq; linarith
  · refine ⟨?_, ?_⟩
    · intro m hm0 hm1
      dsimp only
      refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · intro k
        have hk : k = 0 ∨ k = 1 := by fin_cases k <;> decide
        rcases hk with rfl | rfl <;>
          · simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons]
            linarith
      · rw [Fin.sum_univ_two]
        simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons]
        ring
      · rw [Fin.sum_univ_two]
        simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons]
        ring
      · simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons]
        ring
      · simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons, le_refl]
      · unfold finiteTV
        rw [Fin.sum_univ_two]
        simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons]
        have h0 : (1 + m) / 2 - 1 / 2 = m / 2 := by ring
        have h1 : (1 - m) / 2 - 1 / 2 = -(m / 2) := by ring
        rw [h0, h1, abs_neg, abs_of_nonneg (by linarith : 0 ≤ m / 2)]
        ring
      · unfold l2DiffSq
        rw [Fin.sum_univ_two]
        simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons]
        ring
    · intro m eps hm0 heps hme
      dsimp only
      refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · intro k
        have hk : k = 0 ∨ k = 1 := by fin_cases k <;> decide
        rcases hk with rfl | rfl <;>
          · simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons]
            exact ⟨by linarith, by linarith⟩
      · rw [Fin.sum_univ_two]
        simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons]
        ring
      · rw [Fin.sum_univ_two]
        simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons]
        ring
      · simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons]
        ring
      · simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons]
        linarith
      · unfold finiteTV
        rw [Fin.sum_univ_two]
        simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons]
        have h0 : (1 + m) / 2 - (1 - 2 * eps) / 2 = m / 2 + eps := by ring
        have h1 : (1 - m) / 2 - (1 + 2 * eps) / 2 = -(m / 2 + eps) := by ring
        rw [h0, h1, abs_neg, abs_of_nonneg (by linarith : 0 ≤ m / 2 + eps)]
        ring
      · unfold l2DiffSq
        rw [Fin.sum_univ_two]
        simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons]
        ring
  · intro N K w p q cStar cHat m tau hw htau hm_nonneg hmarg hflip
    dsimp only
    have hlow_mass : weightedMass w (Finset.univ.filter (fun i : Fin N => m i < tau)) =
        ∑ i : Fin N, if m i < tau then w i else 0 := by
      unfold weightedMass
      rw [Finset.sum_filter]
    have hpt : ∀ i : Fin N,
        w i * (if cHat i ≠ cStar i then (1 : ℝ) else 0) ≤
          (if m i < tau then w i else 0) + (2 / tau) * (w i * finiteTV (p i) (q i)) ∧
        w i * (if cHat i ≠ cStar i then (1 : ℝ) else 0) ≤
          (if m i < tau then w i else 0) +
            (2 / (tau ^ 2)) * (w i * l2DiffSq (p i) (q i)) := by
      intro i
      have htv_nn : 0 ≤ (2 / tau) * (w i * finiteTV (p i) (q i)) :=
        mul_nonneg (div_nonneg (by norm_num) (le_of_lt htau))
          (mul_nonneg (hw i) (finiteTV_nonneg _ _))
      have hl2_nn : 0 ≤ (2 / (tau ^ 2)) * (w i * l2DiffSq (p i) (q i)) :=
        mul_nonneg (div_nonneg (by norm_num) (sq_nonneg tau))
          (mul_nonneg (hw i) (l2DiffSq_nonneg _ _))
      by_cases hlt : m i < tau
      · simp only [if_pos hlt]
        by_cases hne : cHat i ≠ cStar i
        · simp only [if_pos hne, mul_one]
          exact ⟨by linarith, by linarith⟩
        · simp only [if_neg hne, mul_zero]
          exact ⟨by linarith [hw i], by linarith [hw i]⟩
      · simp only [if_neg hlt, zero_add]
        have hge : tau ≤ m i := le_of_not_lt hlt
        by_cases hne : cHat i ≠ cStar i
        · simp only [if_pos hne, mul_one]
          have hm_i : m i ≤ p i (cStar i) - p i (cHat i) := hmarg i (cHat i) hne
          have hsum_uv : m i ≤ (p i (cStar i) - q i (cStar i)) +
              (q i (cHat i) - p i (cHat i)) := by linarith [hflip i]
          have habs_uv : (p i (cStar i) - q i (cStar i)) +
              (q i (cHat i) - p i (cHat i)) ≤
              |p i (cStar i) - q i (cStar i)| + |p i (cHat i) - q i (cHat i)| := by
            have h1 := le_abs_self (p i (cStar i) - q i (cStar i))
            have h2 : q i (cHat i) - p i (cHat i) ≤ |p i (cHat i) - q i (cHat i)| := by
              rw [abs_sub_comm]; exact le_abs_self _
            linarith
          have htv_p := pair_sum_le_univ_of_nonneg (fun k => |p i k - q i k|)
            (fun _ => abs_nonneg _) hne
          have hl2_p := pair_sum_le_univ_of_nonneg (fun k => (p i k - q i k) ^ 2)
            (fun _ => sq_nonneg _) hne
          have htv_b : tau ≤ 2 * finiteTV (p i) (q i) := by
            unfold finiteTV; linarith
          have hl2_b : tau ^ 2 ≤ 2 * l2DiffSq (p i) (q i) := by
            unfold l2DiffSq
            dsimp only at hl2_p
            have htau_sq : tau ^ 2 ≤ (m i) ^ 2 :=
              pow_le_pow_left₀ (le_of_lt htau) hge 2
            have hmsq_le : (m i) ^ 2 ≤
                ((p i (cStar i) - q i (cStar i)) +
                  (q i (cHat i) - p i (cHat i))) ^ 2 :=
              pow_le_pow_left₀ (hm_nonneg i) hsum_uv 2
            have hdsq : 0 ≤ ((p i (cStar i) - q i (cStar i)) -
                (q i (cHat i) - p i (cHat i))) ^ 2 := sq_nonneg _
            have hpar :
                ((p i (cStar i) - q i (cStar i)) + (q i (cHat i) - p i (cHat i))) ^ 2 +
                  ((p i (cStar i) - q i (cStar i)) - (q i (cHat i) - p i (cHat i))) ^ 2 =
                2 * ((p i (cStar i) - q i (cStar i)) ^ 2 +
                  (p i (cHat i) - q i (cHat i)) ^ 2) := by ring
            linarith
          have h1_tv : 1 ≤ (2 / tau) * finiteTV (p i) (q i) := by
            rw [div_mul_eq_mul_div, one_le_div htau]
            exact htv_b
          have htau2_pos : 0 < tau ^ 2 := sq_pos_of_pos htau
          have h1_l2 : 1 ≤ (2 / (tau ^ 2)) * l2DiffSq (p i) (q i) := by
            rw [div_mul_eq_mul_div, one_le_div htau2_pos]
            exact hl2_b
          refine ⟨?_, ?_⟩
          · calc w i = w i * 1 := (mul_one _).symm
              _ ≤ w i * ((2 / tau) * finiteTV (p i) (q i)) :=
                  mul_le_mul_of_nonneg_left h1_tv (hw i)
              _ = (2 / tau) * (w i * finiteTV (p i) (q i)) := by ring
          · calc w i = w i * 1 := (mul_one _).symm
              _ ≤ w i * ((2 / (tau ^ 2)) * l2DiffSq (p i) (q i)) :=
                  mul_le_mul_of_nonneg_left h1_l2 (hw i)
              _ = (2 / (tau ^ 2)) * (w i * l2DiffSq (p i) (q i)) := by ring
        · simp only [if_neg hne, mul_zero]
          exact ⟨htv_nn, hl2_nn⟩
    rw [hlow_mass]
    refine ⟨?_, ?_⟩
    · calc ∑ i : Fin N, w i * (if cHat i ≠ cStar i then (1 : ℝ) else 0)
          ≤ ∑ i : Fin N, ((if m i < tau then w i else 0) +
              (2 / tau) * (w i * finiteTV (p i) (q i))) :=
            Finset.sum_le_sum (fun i _ => (hpt i).1)
        _ = (∑ i : Fin N, if m i < tau then w i else 0) +
            (2 / tau) * (∑ i : Fin N, w i * finiteTV (p i) (q i)) := by
            rw [Finset.sum_add_distrib, ← Finset.mul_sum]
    · calc ∑ i : Fin N, w i * (if cHat i ≠ cStar i then (1 : ℝ) else 0)
          ≤ ∑ i : Fin N, ((if m i < tau then w i else 0) +
              (2 / (tau ^ 2)) * (w i * l2DiffSq (p i) (q i))) :=
            Finset.sum_le_sum (fun i _ => (hpt i).2)
        _ = (∑ i : Fin N, if m i < tau then w i else 0) +
            (2 / (tau ^ 2)) * (∑ i : Fin N, w i * l2DiffSq (p i) (q i)) := by
            rw [Finset.sum_add_distrib, ← Finset.mul_sum]

theorem keyed_panel_recovery_unkeyed_ambiguity_and_unseen_mass_minimax :
    KeyedPanelRecoveryUnkeyedAmbiguityAndUnseenMassMinimaxStmt := by
  refine ⟨⟨?_, ?_, ?_⟩, ?_, ?_⟩
  · intro M Nkey K keys resps σ
    ext a r
    unfold jointKeyRespCount
    refine Finset.card_bij (fun t _ => σ t) ?_ ?_ ?_
    · intro t ht
      simp only [Finset.mem_filter, Finset.mem_univ, true_and, Function.comp_apply] at ht ⊢
      exact ht
    · intro t₁ _ t₂ _ hEq
      exact σ.injective hEq
    · intro t ht
      refine ⟨σ.symm t, ?_, σ.apply_symm_apply t⟩
      simp only [Finset.mem_filter, Finset.mem_univ, true_and, Function.comp_apply,
        σ.apply_symm_apply] at ht ⊢
      exact ht
  · intro M Nkey K keys f h_one a r
    unfold jointKeyRespCount
    by_cases hr : r = f a
    · rw [if_pos hr]
      have hset : Finset.univ.filter (fun t : Fin M => keys t = a ∧ (f ∘ keys) t = r) =
          Finset.univ.filter (fun t : Fin M => keys t = a) := by
        ext t
        simp only [Finset.mem_filter, Finset.mem_univ, true_and, Function.comp_apply]
        exact ⟨fun h => h.1, fun h => ⟨h, by rw [h, hr]⟩⟩
      rw [hset]
      exact h_one a
    · rw [if_neg hr]
      have hempty : Finset.univ.filter (fun t : Fin M => keys t = a ∧ (f ∘ keys) t = r) = ∅ := by
        ext t
        simp only [Finset.mem_filter, Finset.mem_univ, true_and, Function.comp_apply,
          Finset.not_mem_empty, iff_false, not_and]
        intro hk hfr
        rw [hk] at hfr
        exact hr hfr.symm
      rw [hempty, Finset.card_empty]
  · intro M₁ M₂ Nkey K k₁ k₂ f₁ f₂ h₁ h₂ hEq
    have h_eval : ∀ {M : ℕ} (keys : Fin M → Fin Nkey) (f : Fin Nkey → Fin K),
        (∀ a : Fin Nkey, marginalCount keys a = 1) →
        ∀ (a : Fin Nkey) (r : Fin K),
          jointKeyRespCount keys (f ∘ keys) a r = if r = f a then 1 else 0 := by
      intro M keys f h_one a r
      unfold jointKeyRespCount
      by_cases hr : r = f a
      · rw [if_pos hr]
        have hset : Finset.univ.filter (fun t : Fin M => keys t = a ∧ (f ∘ keys) t = r) =
            Finset.univ.filter (fun t : Fin M => keys t = a) := by
          ext t
          simp only [Finset.mem_filter, Finset.mem_univ, true_and, Function.comp_apply]
          exact ⟨fun h => h.1, fun h => ⟨h, by rw [h, hr]⟩⟩
        rw [hset]; exact h_one a
      · rw [if_neg hr]
        have hempty :
            Finset.univ.filter (fun t : Fin M => keys t = a ∧ (f ∘ keys) t = r) = ∅ := by
          ext t
          simp only [Finset.mem_filter, Finset.mem_univ, true_and, Function.comp_apply,
            Finset.not_mem_empty, iff_false, not_and]
          intro hk hfr; rw [hk] at hfr; exact hr hfr.symm
        rw [hempty, Finset.card_empty]
    funext a
    have hpoint := congr_fun (congr_fun hEq a) (f₁ a)
    rw [h_eval k₁ f₁ h₁ a (f₁ a), h_eval k₂ f₂ h₂ a (f₁ a), if_pos rfl] at hpoint
    by_contra hne
    rw [if_neg hne] at hpoint
    exact Nat.one_ne_zero hpoint
  · dsimp only
    refine ⟨?_, ?_, ?_, ?_⟩
    · funext v; fin_cases v <;> decide
    · funext v; fin_cases v <;> decide
    · intro yHat
      rw [Fin.sum_univ_two, Fin.sum_univ_two]
      have h_fin2 : ∀ z : Fin 2,
          (if z ≠ (0 : Fin 2) then (1 : ℝ) else 0) +
            (if z ≠ (1 : Fin 2) then (1 : ℝ) else 0) = 1 := by
        intro z
        have hz : z = 0 ∨ z = 1 := by fin_cases z <;> decide
        have h01 : (0 : Fin 2) ≠ 1 := by decide
        have h10 : (1 : Fin 2) ≠ 0 := by decide
        rcases hz with rfl | rfl <;> simp [h01, h10]
      have h0 := h_fin2 (yHat 0)
      have h1 := h_fin2 (yHat 1)
      simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons]
      have hsum : ((if yHat 0 ≠ 0 then (1 : ℝ) else 0) +
          (if yHat 1 ≠ 1 then (1 : ℝ) else 0)) / 2 +
          ((if yHat 0 ≠ 1 then (1 : ℝ) else 0) +
          (if yHat 1 ≠ 0 then (1 : ℝ) else 0)) / 2 = 1 := by linarith
      rcases le_total
        (((if yHat 0 ≠ 0 then (1 : ℝ) else 0) + (if yHat 1 ≠ 1 then (1 : ℝ) else 0)) / 2)
        (((if yHat 0 ≠ 1 then (1 : ℝ) else 0) + (if yHat 1 ≠ 0 then (1 : ℝ) else 0)) / 2)
        with hle | hge
      · rw [max_eq_right hle]; linarith
      · rw [max_eq_left hge]; linarith
    · intro qHat
      rw [Fin.sum_univ_two, Fin.sum_univ_two]
      have hd00 : decide ((![0, 1] : Fin 2 → Fin 2) 0 = 1) = false := by decide
      have hd01 : decide ((![0, 1] : Fin 2 → Fin 2) 1 = 1) = true := by decide
      have hd10 : decide ((![1, 0] : Fin 2 → Fin 2) 0 = 1) = true := by decide
      have hd11 : decide ((![1, 0] : Fin 2 → Fin 2) 1 = 1) = false := by decide
      rw [hd00, hd01, hd10, hd11]
      have hb0 := oneHotBin_tv_sum_ge_one (qHat 0)
      have hb1 := oneHotBin_tv_sum_ge_one (qHat 1)
      rcases le_total
        ((finiteTV (qHat 0) (oneHotBin false) + finiteTV (qHat 1) (oneHotBin true)) / 2)
        ((finiteTV (qHat 0) (oneHotBin true) + finiteTV (qHat 1) (oneHotBin false)) / 2)
        with hle | hge
      · rw [max_eq_right hle]; linarith
      · rw [max_eq_left hge]; linarith
  · intro N w obs fObs hw
    dsimp only
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro a ha
      simp [ha]
    · intro q
      have hu_eq : weightedMass w (Finset.univ.filter (fun a : Fin N => obs a = false)) =
          ∑ a : Fin N, if obs a = false then w a else 0 := by
        unfold weightedMass
        rw [Finset.sum_filter]
      have h_pt : ∀ a : Fin N,
          (if obs a = false then w a else 0) ≤
            w a * finiteTV (q a) (oneHotBin (if obs a then fObs a else false)) +
              w a * finiteTV (q a) (oneHotBin (if obs a then fObs a else true)) := by
        intro a
        cases h : obs a
        · simp only [Bool.false_eq_true, ↓reduceIte]
          have h1 := oneHotBin_tv_sum_ge_one (q a)
          calc w a = w a * 1 := (mul_one _).symm
            _ ≤ w a * (finiteTV (q a) (oneHotBin false) + finiteTV (q a) (oneHotBin true)) :=
                mul_le_mul_of_nonneg_left h1 (hw a)
            _ = w a * finiteTV (q a) (oneHotBin false) +
                w a * finiteTV (q a) (oneHotBin true) := mul_add _ _ _
        · simp only [↓reduceIte]
          exact add_nonneg (mul_nonneg (hw a) (finiteTV_nonneg _ _))
            (mul_nonneg (hw a) (finiteTV_nonneg _ _))
      have h_sum : weightedMass w (Finset.univ.filter (fun a : Fin N => obs a = false)) ≤
          (∑ a : Fin N, w a * finiteTV (q a) (oneHotBin (if obs a then fObs a else false))) +
            (∑ a : Fin N, w a * finiteTV (q a) (oneHotBin (if obs a then fObs a else true))) := by
        rw [hu_eq, ← Finset.sum_add_distrib]
        exact Finset.sum_le_sum (fun a _ => h_pt a)
      rcases le_total
        (∑ a : Fin N, w a * finiteTV (q a) (oneHotBin (if obs a then fObs a else false)))
        (∑ a : Fin N, w a * finiteTV (q a) (oneHotBin (if obs a then fObs a else true)))
        with hle | hge
      · rw [max_eq_right hle]; linarith
      · rw [max_eq_left hge]; linarith
    · intro a
      cases h : obs a
      · simp only [Bool.false_eq_true, ↓reduceIte]
        refine ⟨?_, ?_⟩
        · intro c
          have hc : c = 0 ∨ c = 1 := by fin_cases c <;> decide
          rcases hc with rfl | rfl <;>
            · simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons]
              norm_num
        · rw [Fin.sum_univ_two]
          simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons]
          norm_num
      · simp only [↓reduceIte]
        cases hf : fObs a <;>
          · refine ⟨?_, ?_⟩
            · intro c
              have hc : c = 0 ∨ c = 1 := by fin_cases c <;> decide
              rcases hc with rfl | rfl <;>
                · simp only [oneHotBin, Bool.false_eq_true, ↓reduceIte,
                    Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons]
                  norm_num
            · rw [Fin.sum_univ_two]
              simp only [oneHotBin, Bool.false_eq_true, ↓reduceIte,
                Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons]
              norm_num
    · intro f hf
      have h_half_tv : ∀ b : Bool,
          finiteTV (![(1 : ℝ) / 2, (1 : ℝ) / 2]) (oneHotBin b) = (1 : ℝ) / 2 := by
        intro b
        cases b <;>
          · unfold finiteTV oneHotBin
            rw [Fin.sum_univ_two]
            simp only [Bool.false_eq_true, ↓reduceIte,
              Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons]
            norm_num
      unfold weightedMass
      rw [Finset.sum_filter, Finset.sum_div]
      refine Finset.sum_congr rfl (fun a _ => ?_)
      cases h : obs a
      · simp only [Bool.false_eq_true, ↓reduceIte, h_half_tv (f a)]
        ring
      · have hfa : f a = fObs a := hf a h
        have htv0 : finiteTV (oneHotBin (fObs a)) (oneHotBin (fObs a)) = 0 := by
          simp [finiteTV]
        simp only [Bool.true_eq_false, ↓reduceIte, hfa, htv0, mul_zero, zero_div]

private def f3DotLinearMap {d : ℕ} (theta : Fin d → ZMod 3) :
    (Fin d → ZMod 3) →ₗ[ZMod 3] ZMod 3 where
  toFun x := f3Dot theta x
  map_add' x y := by
    unfold f3Dot
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl (fun j _ => ?_)
    simp only [Pi.add_apply]
    ring
  map_smul' c x := by
    unfold f3Dot
    simp only [RingHom.id_apply, smul_eq_mul, Finset.mul_sum]
    refine Finset.sum_congr rfl (fun j _ => ?_)
    simp only [Pi.smul_apply, smul_eq_mul]
    ring

private lemma f3_linear_span_duality_core {m d : ℕ}
    (xObs : Fin m → Fin d → ZMod 3) (xStar : Fin d → ZMod 3) :
    (∀ theta1 theta2 : Fin d → ZMod 3,
      (∀ i : Fin m, f3Dot theta1 (xObs i) = f3Dot theta2 (xObs i)) →
      f3Dot theta1 xStar = f3Dot theta2 xStar) ↔
    xStar ∈ Submodule.span (ZMod 3) (Set.range xObs) := by
  haveI : Fact (Nat.Prime 3) := ⟨by decide⟩
  constructor
  · intro h_det
    by_contra hx_not_mem
    let W : Submodule (ZMod 3) (Fin d → ZMod 3) :=
      Submodule.span (ZMod 3) (Set.range xObs)
    let qStar : (Fin d → ZMod 3) ⧸ W := W.mkQ xStar
    have hq_ne : qStar ≠ 0 := by
      intro hq0
      have hmk : (Submodule.Quotient.mk xStar : (Fin d → ZMod 3) ⧸ W) = 0 := hq0
      exact hx_not_mem ((Submodule.Quotient.mk_eq_zero W).mp hmk)
    let B := Basis.ofVectorSpace (ZMod 3) ((Fin d → ZMod 3) ⧸ W)
    have hrepr_ne : B.repr qStar ≠ 0 :=
      fun hr0 => hq_ne (B.repr.map_eq_zero_iff.mp hr0)
    have hex_idx : ∃ b₀, (B.repr qStar) b₀ ≠ 0 := by
      by_contra hall
      push_neg at hall
      apply hrepr_ne
      ext b
      exact hall b
    rcases hex_idx with ⟨b₀, hb₀⟩
    let ψ : ((Fin d → ZMod 3) ⧸ W) →ₗ[ZMod 3] ZMod 3 :=
      (Finsupp.lapply b₀).comp B.repr.toLinearMap
    let φ : (Fin d → ZMod 3) →ₗ[ZMod 3] ZMod 3 := ψ.comp W.mkQ
    let eBasis : Fin d → (Fin d → ZMod 3) := fun j k => if k = j then 1 else 0
    let δ : Fin d → ZMod 3 := fun j => φ (eBasis j)
    have hφ_rep : ∀ v : Fin d → ZMod 3, f3Dot δ v = φ v := by
      intro v
      have hv : v = ∑ j : Fin d, v j • eBasis j := by
        funext k
        simp [eBasis, Finset.sum_apply]
      conv_rhs => rw [hv]
      rw [map_sum]
      unfold f3Dot
      refine Finset.sum_congr rfl (fun j _ => ?_)
      rw [map_smul, smul_eq_mul]
      dsimp [δ]
      ring
    have h0_dot : ∀ v : Fin d → ZMod 3, f3Dot (0 : Fin d → ZMod 3) v = 0 := by
      intro v; unfold f3Dot; simp
    have h_obs_agree : ∀ i : Fin m, f3Dot (0 : Fin d → ZMod 3) (xObs i) = f3Dot δ (xObs i) := by
      intro i
      rw [h0_dot, hφ_rep]
      have hmem : xObs i ∈ W := Submodule.subset_span ⟨i, rfl⟩
      have hq_i : W.mkQ (xObs i) = 0 :=
        (Submodule.Quotient.mk_eq_zero W).mpr hmem
      change 0 = ψ (W.mkQ (xObs i))
      rw [hq_i, map_zero]
    have h_star_eq := h_det 0 δ h_obs_agree
    rw [h0_dot, hφ_rep] at h_star_eq
    exact hb₀ h_star_eq.symm
  · intro hx_mem theta1 theta2 h_agree
    let φ := f3DotLinearMap (theta1 - theta2)
    have hsub : ∀ v : Fin d → ZMod 3, φ v = f3Dot theta1 v - f3Dot theta2 v := by
      intro v
      change f3Dot (theta1 - theta2) v = f3Dot theta1 v - f3Dot theta2 v
      unfold f3Dot
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl (fun j _ => ?_)
      simp only [Pi.sub_apply]
      ring
    have hrange_le : Set.range xObs ⊆ (LinearMap.ker φ : Set (Fin d → ZMod 3)) := by
      rintro y ⟨i, rfl⟩
      rw [SetLike.mem_coe, LinearMap.mem_ker, hsub, h_agree i, sub_self]
    have hspan_le : Submodule.span (ZMod 3) (Set.range xObs) ≤ LinearMap.ker φ :=
      Submodule.span_le.mpr hrange_le
    have hstar_ker : xStar ∈ LinearMap.ker φ := hspan_le hx_mem
    rw [LinearMap.mem_ker, hsub] at hstar_ker
    exact sub_eq_zero.mp hstar_ker

theorem f3_linear_feature_span_identifiability_duality :
    F3LinearFeatureSpanIdentifiabilityDualityStmt := by
  refine ⟨fun xObs xStar => f3_linear_span_duality_core xObs xStar, ?_, ?_, ?_⟩
  · intro p0 p1 p2 p3
    refine ⟨?_, ?_⟩
    · let S := Submodule.span (ZMod 3) (Set.range s1FivePayloadQueries)
      have hq : ∀ i : Fin 5, s1FivePayloadQueries i ∈ S :=
        fun i => Submodule.subset_span ⟨i, rfl⟩
      have hdecomp : s1AffinePayloadVec p0 p1 p2 p3 =
          (1 - p0 - p1 - p2 - p3) • s1FivePayloadQueries 0 +
          p0 • s1FivePayloadQueries 1 +
          p1 • s1FivePayloadQueries 2 +
          p2 • s1FivePayloadQueries 3 +
          p3 • s1FivePayloadQueries 4 := by
        funext j
        have hj : j = 0 ∨ j = 1 ∨ j = 2 ∨ j = 3 ∨ j = 4 := by fin_cases j <;> decide
        rcases hj with rfl | rfl | rfl | rfl | rfl <;>
          · simp only [s1AffinePayloadVec, s1FivePayloadQueries, Pi.add_apply, Pi.smul_apply,
              smul_eq_mul, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons,
              Matrix.cons_val_two, Matrix.cons_val_three, Matrix.cons_val_four, Matrix.tail_cons]
            ring
      rw [hdecomp]
      refine Submodule.add_mem S (Submodule.add_mem S (Submodule.add_mem S
        (Submodule.add_mem S ?_ ?_) ?_) ?_) ?_
      · exact Submodule.smul_mem S _ (hq 0)
      · exact Submodule.smul_mem S _ (hq 1)
      · exact Submodule.smul_mem S _ (hq 2)
      · exact Submodule.smul_mem S _ (hq 3)
      · exact Submodule.smul_mem S _ (hq 4)
    · unfold f3Dot s1FactCoeffVec s1AffinePayloadVec
      rw [Fin.sum_univ_five]
      simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons,
        Matrix.cons_val_two, Matrix.cons_val_three, Matrix.cons_val_four, Matrix.tail_cons]
      ring
  · intro theta h
    have h0 := h 0
    have h1 := h 1
    have h2 := h 2
    have h3 := h 3
    have h4 := h 4
    unfold f3Dot s1FivePayloadQueries s1FactCoeffVec at h0 h1 h2 h3 h4
    rw [Fin.sum_univ_five, Fin.sum_univ_five] at h0 h1 h2 h3 h4
    simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons,
      Matrix.cons_val_two, Matrix.cons_val_three, Matrix.cons_val_four, Matrix.tail_cons,
      mul_zero, mul_one, add_zero, zero_add] at h0 h1 h2 h3 h4
    rw [h0, zero_add] at h1 h2 h3 h4
    funext j
    fin_cases j
    · exact h0
    · exact h1
    · exact h2
    · exact h3
    · exact h4
  · have h_agree4 : ∀ i : Fin 4,
        f3Dot s1FactCoeffVec (s1FourRestrictedQueries i) =
          f3Dot (![0, 1, 2, 0, 2] : Fin 5 → ZMod 3) (s1FourRestrictedQueries i) := by
      decide
    have h_dis4 : f3Dot s1FactCoeffVec (s1AffinePayloadVec 0 0 0 1) ≠
        f3Dot (![0, 1, 2, 0, 2] : Fin 5 → ZMod 3) (s1AffinePayloadVec 0 0 0 1) := by
      decide
    refine ⟨?_, h_agree4, h_dis4⟩
    intro hmem
    have hdet := (f3_linear_span_duality_core s1FourRestrictedQueries
      (s1AffinePayloadVec 0 0 0 1)).mpr hmem
    exact h_dis4 (hdet s1FactCoeffVec (![0, 1, 2, 0, 2]) h_agree4)

end Muat.Extensions

end
