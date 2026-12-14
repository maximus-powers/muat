import QuadraticWidth.Bounds
import HamSandwich.Theorems.BorsukUlam

/-! Sharp continuous weight selection for a sum of squares.
The imported Borsuk–Ulam theorem supplies the only topological obstruction.
The observation is the projector, so the decoder has no access to its orientation. -/

noncomputable section
namespace Muat.QuadraticWidth

open SphereOddDegree

variable {n r : ℕ} {η b e : ℝ}

/-- At least one true direction is killed by every continuous narrow factor generator. -/
theorem killed_direction (hr : r < n + 2) {H : Decoder (n+2) r}
    (hH : ContinuousOn H (panels (n+2))) :
    ∃ u : E (n+2), ‖u‖ = 1 ∧ H (proj u, 1) u = 0 := by
  let read : Sphere (n+1) → Panel (n+2) := fun u => (proj u.val, 1)
  have hrange : ∀ u, read u ∈ panels (n+2) := by
    intro u
    exact ⟨⟨u.val, norm_eq_of_mem_sphere u, rfl⟩, by norm_num [read]⟩
  have hread : Continuous read :=
    (continuous_proj.comp continuous_subtype_val).prodMk continuous_const
  have hcomp : Continuous (H ∘ read) := hH.comp_continuous hread hrange
  let L := pad (show r ≤ n+1 by omega)
  let f : C(Sphere (n+1), E (n+1)) :=
    ⟨fun u => L (H (read u) u.val),
      L.continuous.comp (hcomp.clm_apply continuous_subtype_val)⟩
  obtain ⟨u, hu⟩ := borsuk_ulam f
  change L (H (proj u.val, 1) u.val) = L (H (proj (-u.val), 1) (-u.val)) at hu
  rw [proj_neg, map_neg] at hu
  refine ⟨u.val, norm_eq_of_mem_sphere u, ?_⟩
  have h2 : (2 : ℝ) • H (proj u.val, 1) u.val = 0 := by
    rw [two_smul]
    exact eq_neg_iff_add_eq_zero.mp (L.injective hu)
  exact (smul_eq_zero.mp h2).resolve_left (by norm_num)

/-- Non-strict feasibility at every tolerance, including the optimal endpoint.
Here the ambient dimension is n + 2, so all dimensions from two onwards occur. -/
theorem selection_radius (hη : 0 ≤ η) (hb : 0 ≤ b) :
    (∃ H : Decoder (n+2) r, ContinuousOn H (panels (n+2)) ∧
      Admissible b H ∧ Fits η e (output H)) ↔
    (if r < n + 2 then 1 else max (min η (1/2)) (1-b)) ≤ e := by
  split
  · rename_i hr
    constructor
    · rintro ⟨H, hc, _, hf⟩
      obtain ⟨u, hu, he⟩ := killed_direction hr hc
      have hp : (proj u, 1) ∈ panels (n+2) := ⟨⟨u, hu, rfl⟩, by norm_num⟩
      simpa [output, he, proj_self hu, hu] using hf _ hp 1 (by simp) (by simpa using hη) u hu
    · exact zero_feasible hb
  · rename_i hr
    constructor
    · rintro ⟨H, _, hc, hf⟩
      exact cap_lower (by omega) hη hc hf
    · exact wide_feasible (le_of_not_gt hr) hb

end Muat.QuadraticWidth
