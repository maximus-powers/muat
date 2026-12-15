import Mathlib.Topology.EMetricSpace.Paracompact
import Mathlib.Analysis.Convex.Normed
import Mathlib.Analysis.Convex.PartitionOfUnity

/-! Continuous weight selection when strict feasible sets are convex.
Work on the attainable observation space. A decoder may use the same weight
at several readings, but must satisfy every task with that reading. -/

namespace Muat.ClassicalGeometry

open Set

variable {J Y E B : Type*} [TopologicalSpace J] [CompactSpace J]
    [MetricSpace Y] [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup B]
    {O : J → Y} {T : J → B} {W : Set E} {ε : ℝ}

/-- Local constant choices glue to a continuous choice, even if the
realization is nonlinear, provided each task has convex strict sublevels. -/
theorem convex_selection_iff (hO : Continuous O) (hT : Continuous T)
    (R : E → B) (hconv : ∀ j, Convex ℝ {w | w ∈ W ∧ dist (R w) (T j) < ε})
    (hW : Convex ℝ W) :
    (∃ H : C(Y, E), (∀ y, H y ∈ W) ∧ ∀ j, dist (R (H (O j))) (T j) < ε) ↔
    ∀ y, ∃ w ∈ W, ∀ j, O j = y → dist (R w) (T j) < ε := by
  constructor
  · rintro ⟨H, hw, hf⟩ y
    exact ⟨H y, hw y, fun j hj => hj ▸ hf j⟩
  intro h
  let U (y : Y) := {w | w ∈ W ∧ ∀ j, O j = y → dist (R w) (T j) < ε}
  have hU (y) : Convex ℝ (U y) := by
    intro w hw v hv a b ha hb hab
    refine ⟨hW hw.1 hv.1 ha hb hab, fun j hj => ?_⟩
    exact (hconv j ⟨hw.1, hw.2 j hj⟩ ⟨hv.1, hv.2 j hj⟩ ha hb hab).2
  have loc (y) : ∃ w, ∀ᶠ z in nhds y, w ∈ U z := by
    obtain ⟨w, hw, hfit⟩ := h y
    let bad := {j | ε ≤ dist (R w) (T j)}
    have hc : IsClosed bad := isClosed_le continuous_const (continuous_const.dist hT)
    have hopen : IsOpen (O '' bad)ᶜ := (hc.isCompact.image hO).isClosed.isOpen_compl
    have hgood : y ∈ (O '' bad)ᶜ := by
      rintro ⟨j, hj, hy⟩
      exact not_le_of_gt (hfit j hy) hj
    refine ⟨w, Filter.eventually_of_mem (hopen.mem_nhds hgood) ?_⟩
    intro z hz
    exact ⟨hw, fun j hj => lt_of_not_ge fun he => hz ⟨j, he, hj⟩⟩
  obtain ⟨H, hH⟩ := exists_continuous_forall_mem_convex_of_local_const hU loc
  exact ⟨H, fun y => (hH y).1, fun j => (hH (O j)).2 j rfl⟩

/-- In an affine receiver with convex weight constraints, imposing continuity
does not change feasibility at a strict tolerance. -/
theorem affine_selection_iff [NormedSpace ℝ B] (hO : Continuous O) (hT : Continuous T)
    (R : E →ᵃ[ℝ] B) (hW : Convex ℝ W) :
    (∃ H : C(Y, E), (∀ y, H y ∈ W) ∧ ∀ j, dist (R (H (O j))) (T j) < ε) ↔
    ∀ y, ∃ w ∈ W, ∀ j, O j = y → dist (R w) (T j) < ε := by
  exact convex_selection_iff hO hT R
    (fun j => hW.inter ((convex_ball (T j) ε).affine_preimage R)) hW

end Muat.ClassicalGeometry
