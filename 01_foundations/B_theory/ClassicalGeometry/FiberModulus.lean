import ClassicalGeometry.CompactFamily

namespace Muat.ClassicalGeometry
open scoped NNReal

/-- On compact subjects a strict diameter bound on the observation fibers
extends to an affine modulus with a strictly smaller error budget. -/
theorem compact_fiber_affine_modulus {J Z E : Type*} [MetricSpace J] [CompactSpace J]
    [Nonempty J] [MetricSpace Z] [MetricSpace E] (O : J → Z) (T : J → E)
    (hO : Continuous O) (hT : Continuous T) {ε : ℝ} (hε : 0 < ε)
    (hf : ∀ j k, O j = O k → dist (T j) (T k) < 2 * ε) :
    ∃ r : ℝ, 0 ≤ r ∧ r < ε ∧ ∃ L : ℝ≥0, ∀ j k,
      dist (T j) (T k) ≤ 2 * r + L * dist (O j) (O k) := by
  classical
  let t (p : J × J) := dist (T p.1) (T p.2)
  let s (p : J × J) := dist (O p.1) (O p.2)
  have ht : Continuous t := (hT.comp continuous_fst).dist (hT.comp continuous_snd)
  have hs : Continuous s := (hO.comp continuous_fst).dist (hO.comp continuous_snd)
  let F := {p : J × J | O p.1 = O p.2}
  have hF : IsCompact F := (isClosed_eq (hO.comp continuous_fst) (hO.comp continuous_snd)).isCompact
  let j₀ : J := Classical.ofNonempty
  obtain ⟨u, hu, hmax⟩ := hF.exists_isMaxOn ⟨(j₀,j₀), rfl⟩ ht.continuousOn
  have huε : t u < 2 * ε := hf _ _ hu
  have hu0 : 0 ≤ t u := dist_nonneg
  let r := (t u + 2 * ε) / 4
  have hr : 0 ≤ r := by dsimp [r]; linarith
  have hsep : t u < 2 * r := by dsimp [r]; linarith
  refine ⟨r, hr, by dsimp [r]; linarith, ?_⟩
  let B := {p : J × J | 2 * r ≤ t p}
  by_cases hB : B.Nonempty
  · have hBc : IsCompact B := (isClosed_le continuous_const ht).isCompact
    obtain ⟨v, hv, hmin⟩ := hBc.exists_isMinOn hB hs.continuousOn
    have hpos : 0 < s v := by
      apply dist_pos.mpr
      intro he
      have hle : t v ≤ t u := hmax (show v ∈ F from he)
      exact (not_le.mpr (hle.trans_lt hsep)) hv
    obtain ⟨w, _, hbound⟩ := isCompact_univ.exists_isMaxOn
      (Set.univ_nonempty : (Set.univ : Set (J × J)).Nonempty) ht.continuousOn
    let L : ℝ≥0 := ⟨t w / s v, div_nonneg dist_nonneg hpos.le⟩
    refine ⟨L, fun j k => ?_⟩
    change t (j,k) ≤ 2*r + (L:ℝ) * s (j,k)
    by_cases hk : (j,k) ∈ B
    · have hlo : s v ≤ s (j,k) := hmin hk
      have hlarge : t (j,k) ≤ (L:ℝ) * s (j,k) := calc
        t (j,k) ≤ t w := hbound (Set.mem_univ _)
        _ = (L:ℝ) * s v := (div_mul_cancel₀ _ hpos.ne').symm
        _ ≤ _ := mul_le_mul_of_nonneg_left hlo L.2
      linarith
    · have hsmall : t (j,k) < 2*r := lt_of_not_ge hk
      have hcost : 0 ≤ (L:ℝ) * s (j,k) := mul_nonneg L.2 dist_nonneg
      linarith
  · refine ⟨0, fun j k => ?_⟩
    have hsmall : t (j,k) < 2*r := lt_of_not_ge (fun h => hB ⟨(j,k),h⟩)
    simpa [t] using hsmall.le
end Muat.ClassicalGeometry
