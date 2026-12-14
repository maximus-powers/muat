import Mathlib.Topology.ContinuousMap.Compact
import Mathlib.Topology.UniformSpace.HeineCantor
import Mathlib.Tactic

namespace Muat.ClassicalGeometry

/-- On a compact uniform family, a finite panel tests closeness at any prescribed scale. -/
theorem compact_metric_family_finite_panel {K E : Type*} [PseudoMetricSpace E] [MetricSpace K] [CompactSpace K] [Nonempty K]
    (F : Set C(K, E)) (hF : IsCompact F) {η : ℝ} (hη : 0 < η) :
    ∃ P : Finset K, ∃ δ : ℝ, 0 < δ ∧ ∀ f g : F,
      (∀ p ∈ P, dist (f.val p) (g.val p) < δ) → dist f.val g.val < η := by
  classical
  letI : CompactSpace F := isCompact_iff_compactSpace.mp hF
  have hc : Continuous (fun t : F × K => t.1.val t.2) :=
    continuous_eval.comp ((continuous_subtype_val.comp continuous_fst).prod_mk continuous_snd)
  obtain ⟨r, hr, hu⟩ := Metric.uniformContinuous_iff.mp
    (CompactSpace.uniformContinuous_of_continuous hc) (η / 4) (by positivity)
  obtain ⟨A, _, hA, cover⟩ := (isCompact_univ : IsCompact (Set.univ : Set K)).finite_cover_balls hr
  refine ⟨hA.toFinset, η / 4, by positivity, ?_⟩
  intro f g h
  apply ContinuousMap.dist_lt_iff_of_nonempty.mpr
  intro x
  have hx := cover (Set.mem_univ x)
  simp only [Set.mem_iUnion, Metric.mem_ball] at hx
  obtain ⟨p, hp, hxp⟩ := hx
  have close (a : F) : dist (a.val x) (a.val p) < η / 4 :=
    hu (a := (a,x)) (b := (a,p)) (by simpa [Prod.dist_eq] using And.intro hr hxp)
  have hm := h p (hA.mem_toFinset.mpr hp)
  have ht := dist_triangle (f.val x) (f.val p) (g.val x)
  have ht' := dist_triangle (f.val p) (g.val p) (g.val x)
  rw [dist_comm (g.val p) (g.val x)] at ht'
  linarith [close f, close g]

/-- On a compact uniform family, a finite panel tests closeness at any prescribed scale. -/
theorem compact_family_finite_panel {K : Type*} [MetricSpace K] [CompactSpace K] [Nonempty K]
    (F : Set C(K, ℝ)) (hF : IsCompact F) {η : ℝ} (hη : 0 < η) :
    ∃ P : Finset K, ∃ δ : ℝ, 0 < δ ∧ ∀ f g : F,
      (∀ p ∈ P, |f.val p - g.val p| < δ) → dist f.val g.val < η := by
  simpa only [Real.dist_eq] using compact_metric_family_finite_panel F hF hη

end Muat.ClassicalGeometry
