import Mathlib.Data.Fin.Tuple.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring
import MuatExtensions.AddonSpec

noncomputable section

namespace Muat.Extensions

open scoped BigOperators

theorem finite_with_replacement_no_hit_prob : FiniteWithReplacementNoHitProbStmt := by
  intro U _ pool motif M hsub hpos
  dsimp only
  let allTuples : Finset (Fin M → U) := Fintype.piFinset (fun _ : Fin M => pool)
  let missTuples : Finset (Fin M → U) :=
    allTuples.filter (fun t => ∀ m : Fin M, t m ∉ motif)
  have hset : missTuples = Fintype.piFinset (fun _ : Fin M => pool \ motif) := by
    ext t
    simp only [missTuples, allTuples, Finset.mem_filter, Fintype.mem_piFinset, Finset.mem_sdiff]
    exact ⟨fun ⟨h1, h2⟩ m => ⟨h1 m, h2 m⟩, fun h => ⟨fun m => (h m).1, fun m => (h m).2⟩⟩
  have hall_card : allTuples.card = pool.card ^ M := by
    dsimp [allTuples]
    simp [Fintype.card_piFinset]
  have hmiss_card : missTuples.card = (pool.card - motif.card) ^ M := by
    rw [hset]
    simp [Fintype.card_piFinset, Finset.card_sdiff hsub]
  refine ⟨hmiss_card, ?_⟩
  rw [hmiss_card, hall_card]
  have hle : motif.card ≤ pool.card := Finset.card_le_card hsub
  have hn_pos : (0 : ℝ) < (pool.card : ℝ) := Nat.cast_pos.mpr hpos
  have hn_ne : (pool.card : ℝ) ≠ 0 := ne_of_gt hn_pos
  push_cast [hle]
  rw [← div_pow]
  congr 1
  field_simp [hn_ne]

theorem midpoint_interaction_floor_sharpness : MidpointInteractionFloorSharpnessStmt := by
  refine ⟨?_, ?_, ?_⟩
  · intro s u v hs hu0 hu1 hv0 hv1
    rcases hs with rfl | rfl
    · dsimp [coupledInteractionProb]
      constructor <;> nlinarith
    · dsimp [coupledInteractionProb]
      constructor <;> nlinarith
  · have h1 : midpointInteractionPred (1, 1) - coupledInteractionProb 1 1 1 = -(1 : ℝ) / 4 := by
      norm_num [midpointInteractionPred, coupledInteractionProb]
    have h2 : midpointInteractionPred (1, 1) - coupledInteractionProb (-1) 1 1 = (1 : ℝ) / 4 := by
      norm_num [midpointInteractionPred, coupledInteractionProb]
    rw [h1, h2, abs_of_neg (by norm_num), abs_of_pos (by norm_num)]
    norm_num
  · have hsum1 :
        (∑ k : Fin 4,
          |midpointInteractionPred (c1CornerGrid k) -
            coupledInteractionProb 1 (c1CornerGrid k).1 (c1CornerGrid k).2|) =
        (49 : ℝ) / 64 := by
      rw [Fin.sum_univ_four]
      have a0 : midpointInteractionPred (c1CornerGrid 0) -
          coupledInteractionProb 1 (c1CornerGrid 0).1 (c1CornerGrid 0).2 = -(9 : ℝ) / 64 := by
        norm_num [midpointInteractionPred, c1CornerGrid, coupledInteractionProb]
      have a1 : midpointInteractionPred (c1CornerGrid 1) -
          coupledInteractionProb 1 (c1CornerGrid 1).1 (c1CornerGrid 1).2 = -(3 : ℝ) / 16 := by
        norm_num [midpointInteractionPred, c1CornerGrid, coupledInteractionProb]
      have a2 : midpointInteractionPred (c1CornerGrid 2) -
          coupledInteractionProb 1 (c1CornerGrid 2).1 (c1CornerGrid 2).2 = -(3 : ℝ) / 16 := by
        norm_num [midpointInteractionPred, c1CornerGrid, coupledInteractionProb]
      have a3 : midpointInteractionPred (c1CornerGrid 3) -
          coupledInteractionProb 1 (c1CornerGrid 3).1 (c1CornerGrid 3).2 = -(1 : ℝ) / 4 := by
        norm_num [midpointInteractionPred, c1CornerGrid, coupledInteractionProb]
      rw [a0, a1, a2, a3,
        abs_of_neg (by norm_num), abs_of_neg (by norm_num), abs_of_neg (by norm_num)]
      norm_num
    have hsum2 :
        (∑ k : Fin 4,
          |midpointInteractionPred (c1CornerGrid k) -
            coupledInteractionProb (-1) (c1CornerGrid k).1 (c1CornerGrid k).2|) =
        (49 : ℝ) / 64 := by
      rw [Fin.sum_univ_four]
      have b0 : midpointInteractionPred (c1CornerGrid 0) -
          coupledInteractionProb (-1) (c1CornerGrid 0).1 (c1CornerGrid 0).2 = (9 : ℝ) / 64 := by
        norm_num [midpointInteractionPred, c1CornerGrid, coupledInteractionProb]
      have b1 : midpointInteractionPred (c1CornerGrid 1) -
          coupledInteractionProb (-1) (c1CornerGrid 1).1 (c1CornerGrid 1).2 = (3 : ℝ) / 16 := by
        norm_num [midpointInteractionPred, c1CornerGrid, coupledInteractionProb]
      have b2 : midpointInteractionPred (c1CornerGrid 2) -
          coupledInteractionProb (-1) (c1CornerGrid 2).1 (c1CornerGrid 2).2 = (3 : ℝ) / 16 := by
        norm_num [midpointInteractionPred, c1CornerGrid, coupledInteractionProb]
      have b3 : midpointInteractionPred (c1CornerGrid 3) -
          coupledInteractionProb (-1) (c1CornerGrid 3).1 (c1CornerGrid 3).2 = (1 : ℝ) / 4 := by
        norm_num [midpointInteractionPred, c1CornerGrid, coupledInteractionProb]
      rw [b0, b1, b2, b3,
        abs_of_pos (by norm_num), abs_of_pos (by norm_num), abs_of_pos (by norm_num)]
      norm_num
    rw [hsum1, hsum2]
    norm_num

theorem tied_orbit_equivariant_selector_all_or_none :
    TiedOrbitEquivariantSelectorAllOrNoneStmt := by
  intro H O score sel hconst hequiv
  have hmem_eq : ∀ i ∈ O, ∀ j ∈ O, (j ∈ sel score ↔ i ∈ sel score) := by
    intro i hi j hj
    have hstab : ∀ k : Fin H, score (Equiv.swap i j k) = score k := by
      intro k
      by_cases hki : k = i
      · subst hki
        rw [Equiv.swap_apply_left]
        exact (hconst k hi j hj).symm
      · by_cases hkj : k = j
        · subst hkj
          rw [Equiv.swap_apply_right]
          exact hconst i hi k hj
        · rw [Equiv.swap_apply_of_ne_of_ne hki hkj]
    have hsw := hequiv (Equiv.swap i j) hstab i
    rwa [Equiv.swap_apply_left] at hsw
  have hall_or_none : O ⊆ sel score ∨ Disjoint (sel score) O := by
    by_cases hex : ∃ i₀ ∈ O, i₀ ∈ sel score
    · left
      obtain ⟨i₀, hi₀O, hi₀S⟩ := hex
      intro j hjO
      exact (hmem_eq i₀ hi₀O j hjO).mpr hi₀S
    · right
      rw [Finset.disjoint_right]
      intro i hiO hiS
      exact hex ⟨i, hiO, hiS⟩
  refine ⟨hall_or_none, ?_⟩
  intro hcard3
  rcases hall_or_none with hsub | hdisj
  · rw [Finset.inter_eq_right.mpr hsub, hcard3]
    omega
  · rw [Finset.disjoint_iff_inter_eq_empty.mp hdisj, Finset.card_empty]
    omega

private lemma singleton_mul_vec_apply {d : ℕ} (i₀ j₀ i : Fin d) (c : ℝ) (q : Fin d → ℝ) :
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

theorem one_forward_query_singleton_collision : OneForwardQuerySingletonCollisionStmt := by
  intro d hd i₀ q
  let j₁ : Fin d := ⟨0, by omega⟩
  let j₂ : Fin d := ⟨1, by omega⟩
  have hjne : j₁ ≠ j₂ := by
    intro h
    have hv : j₁.val = j₂.val := congrArg Fin.val h
    dsimp [j₁, j₂] at hv
    omega
  by_cases hq1 : q j₁ = 0
  · refine ⟨j₁, j₂, 1, 0, hjne, Or.inl one_ne_zero, ?_⟩
    funext i
    rw [singleton_mul_vec_apply, singleton_mul_vec_apply, hq1]
    simp
  · refine ⟨j₁, j₂, q j₂, q j₁, hjne, Or.inr hq1, ?_⟩
    funext i
    rw [singleton_mul_vec_apply, singleton_mul_vec_apply]
    by_cases hi : i = i₀
    · simp only [hi, ↓reduceIte]
      ring
    · simp only [hi, ↓reduceIte]

end Muat.Extensions

end
