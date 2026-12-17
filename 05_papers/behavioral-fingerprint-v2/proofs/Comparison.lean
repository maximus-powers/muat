import Mathlib.Analysis.Normed.Group.Uniform
import Mathlib.Topology.ContinuousMap.Basic
import Mathlib.Topology.Order.Compact

/-! Directed uniform approximation by continuous rules. -/

noncomputable section
namespace Muat.Comparison

variable {B : Type*} [NormedAddCommGroup B]
variable {X Y Z W : Type*} [TopologicalSpace X] [TopologicalSpace Y]
  [TopologicalSpace Z] [TopologicalSpace W]

/-- A single continuous rule must work at every input. -/
def bounds (F : C(X, B)) (R : C(W, B)) : Set ℝ :=
  {e | ∃ h : C(X, W), ∀ x, ‖F x - R (h x)‖ ≤ e}

/-- Directed error, with compact input and an arbitrary nonempty model domain. -/
def d [Nonempty X] [CompactSpace X] [Nonempty W] (F : C(X, B)) (R : C(W, B)) : ℝ :=
  sInf (bounds F R)

theorem sup_mem_bounds [CompactSpace X] (F : C(X, B)) (R : C(W, B)) (h : C(X, W)) :
    (⨆ x, ‖F x - R (h x)‖) ∈ bounds F R := by
  have hc := (F.continuous.sub (R.continuous.comp h.continuous)).norm
  exact ⟨h, le_ciSup (isCompact_range hc).bddAbove⟩

theorem bounds_nonempty [CompactSpace X] [Nonempty W] (F : C(X, B)) (R : C(W, B)) :
    (bounds F R).Nonempty :=
  ⟨_, sup_mem_bounds F R (ContinuousMap.const X (Classical.arbitrary W))⟩

theorem bounds_nonneg [Nonempty X] (F : C(X, B)) (R : C(W, B)) :
    0 ∈ lowerBounds (bounds F R) := by
  rintro e ⟨h, hh⟩
  exact (norm_nonneg _).trans (hh (Classical.arbitrary X))

variable [Nonempty X] [CompactSpace X] [Nonempty W]

theorem d_nonneg (F : C(X, B)) (R : C(W, B)) : 0 ≤ d F R :=
  le_csInf (bounds_nonempty F R) fun _ he => bounds_nonneg F R he

theorem d_eq_iInf_iSup (F : C(X, B)) (R : C(W, B)) :
    d F R = ⨅ h : C(X, W), ⨆ x, ‖F x - R (h x)‖ := by
  letI : Nonempty C(X, W) := ⟨ContinuousMap.const X (Classical.arbitrary W)⟩
  have hb : BddBelow (bounds F R) := ⟨0, bounds_nonneg F R⟩
  apply le_antisymm
  · exact le_ciInf fun h => csInf_le hb (sup_mem_bounds F R h)
  · have hs := hb.mono (Set.range_subset_iff.mpr (sup_mem_bounds F R))
    apply le_csInf (bounds_nonempty F R)
    rintro e ⟨h, hh⟩
    exact (ciInf_le hs h).trans (ciSup_le hh)

theorem d_self (F : C(X, B)) : d F F = 0 := by
  apply le_antisymm _ (d_nonneg F F)
  apply csInf_le ⟨0, bounds_nonneg F F⟩
  exact ⟨ContinuousMap.id X, fun x => by simp⟩

variable [Nonempty Y] [CompactSpace Y]

/-- Compose rules before taking either infimum. No minimizing rule is required. -/
theorem d_triangle (F : C(X, B)) (G : C(Y, B)) (R : C(W, B)) :
    d F R ≤ d F G + d G R := by
  rw [← sub_le_iff_le_add]
  apply le_csInf (bounds_nonempty F G)
  rintro a ⟨h, hh⟩
  rw [sub_le_iff_le_add, ← sub_le_iff_le_add']
  apply le_csInf (bounds_nonempty G R)
  rintro b ⟨k, hk⟩
  rw [sub_le_iff_le_add']
  apply csInf_le ⟨0, bounds_nonneg F R⟩
  exact ⟨k.comp h, fun x => (norm_sub_le_norm_sub_add_norm_sub _ (G (h x)) _).trans
    (add_le_add (hh x) (hk (h x)))⟩

theorem model_gap_le (F : C(X, B)) (G : C(Y, B)) (R : C(W, B)) :
    d F R - d G R ≤ d F G :=
  sub_le_iff_le_add.mpr (d_triangle F G R)

theorem model_gap_eq (F : C(X, B)) (G : C(Y, B)) :
    d F G - d G G = d F G := by rw [d_self, sub_zero]

theorem target_gap_le [Nonempty Z] [CompactSpace Z] (F : C(X, B)) (G : C(W, B))
    (K : C(Z, B)) : d K G - d K F ≤ d F G :=
  sub_le_iff_le_add'.mpr (d_triangle K F G)

theorem target_gap_eq (F : C(X, B)) (G : C(W, B)) :
    d F G - d F F = d F G := by rw [d_self, sub_zero]

theorem d_comp_le (f : C(Y, B)) (π : C(X, Y)) (R : C(W, B)) :
    d (f.comp π) R ≤ d f R := by
  apply csInf_le_csInf ⟨0, bounds_nonneg (f.comp π) R⟩ (bounds_nonempty f R)
  rintro e ⟨h, hh⟩
  exact ⟨h.comp π, fun x => hh (π x)⟩

/-- The gain for any model is bounded by the gain for the richer target itself. -/
theorem comparison (f : C(Y, B)) (π : C(X, Y)) (R : C(W, B)) :
    0 ≤ d f R - d (f.comp π) R ∧
    d f R - d (f.comp π) R ≤ d f (f.comp π) ∧
    d f (f.comp π) - d (f.comp π) (f.comp π) = d f (f.comp π) :=
  ⟨sub_nonneg.mpr (d_comp_le f π R), model_gap_le f (f.comp π) R, model_gap_eq f (f.comp π)⟩

theorem d_comp_eq_of_section (f : C(Y, B)) (π : C(X, Y)) (s : C(Y, X))
    (hs : Function.RightInverse s π) (R : C(W, B)) : d (f.comp π) R = d f R := by
  have h : π.comp s = ContinuousMap.id Y := ContinuousMap.ext hs
  apply le_antisymm (d_comp_le f π R)
  simpa only [ContinuousMap.comp_assoc, h, ContinuousMap.comp_id] using d_comp_le (f.comp π) s R

theorem d_zero_of_section (f : C(Y, B)) (π : C(X, Y)) (s : C(Y, X))
    (hs : Function.RightInverse s π) : d f (f.comp π) = 0 :=
  (d_comp_eq_of_section f π s hs (f.comp π)).symm.trans (d_self _)

end Muat.Comparison
