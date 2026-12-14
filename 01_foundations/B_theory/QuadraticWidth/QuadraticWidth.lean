import QuadraticWidth.Bounds
import HamSandwich.Theorems.BorsukUlam

/-! Sharp continuous weight selection for a sum of squares.
The imported Borsuk–Ulam theorem supplies the only topological obstruction.
The observation is the projector, so the decoder has no access to its orientation. -/

noncomputable section
namespace Muat.QuadraticWidth

open SphereOddDegree

variable {n r : ℕ} {η b e : ℝ}

/-- Every great sphere of dimension at least the number of rows contains
a direction killed by the generated map. The embedding fixes the slice. -/
theorem killed_on_slice {k : ℕ} (hr : r ≤ k+1) (A : E (k+2) →ₗᵢ[ℝ] E n)
    {H : Decoder n r} (hH : ContinuousOn H (panels n)) :
    ∃ v : E (k+2), ‖v‖ = 1 ∧ H (proj (A v), 1) (A v) = 0 := by
  let read : Sphere (k+1) → Panel n := fun u => (proj (A u.val), 1)
  have hrange : ∀ u, read u ∈ panels n := by
    intro u
    exact ⟨⟨A u.val, by rw [A.norm_map, norm_eq_of_mem_sphere u], rfl⟩, by norm_num [read]⟩
  have hA : Continuous (fun u : Sphere (k+1) => A u.val) :=
    A.continuous.comp continuous_subtype_val
  have hread : Continuous read :=
    (continuous_proj.comp hA).prodMk continuous_const
  have hcomp : Continuous (H ∘ read) := hH.comp_continuous hread hrange
  let L := pad hr
  let f : C(Sphere (k+1), E (k+1)) :=
    ⟨fun u => L (H (read u) (A u.val)),
      L.continuous.comp (hcomp.clm_apply hA)⟩
  obtain ⟨u, hu⟩ := borsuk_ulam f
  change L (H (proj (A u.val), 1) (A u.val)) =
    L (H (proj (A (-u.val)), 1) (A (-u.val))) at hu
  rw [map_neg, proj_neg, map_neg] at hu
  refine ⟨u.val, norm_eq_of_mem_sphere u, ?_⟩
  have h2 : (2 : ℝ) • H (proj (A u.val), 1) (A u.val) = 0 := by
    rw [two_smul]
    exact eq_neg_iff_add_eq_zero.mp (L.injective hu)
  exact (smul_eq_zero.mp h2).resolve_left (by norm_num)

/-- At least one true direction is killed by every continuous narrow factor generator. -/
theorem killed_direction (hr : r < n + 2) {H : Decoder (n+2) r}
    (hH : ContinuousOn H (panels (n+2))) :
    ∃ u : E (n+2), ‖u‖ = 1 ∧ H (proj u, 1) u = 0 :=
  killed_on_slice (k := n) (by omega) (LinearIsometry.id : E (n+2) →ₗᵢ[ℝ] E (n+2)) hH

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

open InnerProductSpace

/-- The projection map has a dimension-free modulus on the unit sphere. -/
theorem proj_difference {u v : E n} (hu : ‖u‖ = 1) (hv : ‖v‖ = 1) :
    ‖proj u - proj v‖ ≤ 2 * ‖u - v‖ := by
  have h : proj u - proj v = rankOne ℝ (u-v) u + rankOne ℝ v (u-v) := by
    ext1 x
    simp only [proj, ContinuousLinearMap.sub_apply, ContinuousLinearMap.add_apply,
      rankOne_apply, inner_sub_left, sub_smul, smul_sub]
    abel
  rw [h]
  refine (norm_add_le _ _).trans ?_
  rw [norm_rankOne, norm_rankOne, hu, hv, one_mul, mul_one, two_mul]

/-- At gain one, every direction within this radius of a killed direction
has squared response at most 1/4 at its own test input. -/
theorem small_output_near_zero {L : ℝ} (hL : 0 ≤ L) {H : Decoder n r}
    (hcap : ∀ v : E n, ‖v‖ = 1 → ‖H (proj v, 1)‖ ≤ 1)
    (hlip : ∀ u v : E n, ‖u‖ = 1 → ‖v‖ = 1 →
      ‖H (proj u, 1) - H (proj v, 1)‖ ≤ L * ‖proj u - proj v‖)
    {u v : E n} (hu : ‖u‖ = 1) (hv : ‖v‖ = 1)
    (hz : H (proj v, 1) v = 0) (hclose : ‖u-v‖ ≤ 1 / (4*L+2)) :
    output H (proj u, 1) u ≤ 1/4 := by
  let U := H (proj u, 1)
  let V := H (proj v, 1)
  have hdecomp : U u = (U - V) u + V (u-v) := by
    have hv0 : V v = 0 := hz
    rw [ContinuousLinearMap.sub_apply, map_sub, hv0, sub_zero, sub_add_cancel]
  have hnorm : ‖U u‖ ≤ 1/2 := by
    calc
      _ = ‖(U-V) u + V (u-v)‖ := by rw [← hdecomp]
      _ ≤ ‖(U-V) u‖ + ‖V (u-v)‖ := norm_add_le _ _
      _ ≤ ‖U-V‖ * ‖u‖ + ‖V‖ * ‖u-v‖ :=
        add_le_add ((U-V).le_opNorm u) (V.le_opNorm (u-v))
      _ ≤ (L * (2 * ‖u-v‖)) * ‖u‖ + 1 * ‖u-v‖ :=
        add_le_add (mul_le_mul_of_nonneg_right
          ((hlip u v hu hv).trans (mul_le_mul_of_nonneg_left (proj_difference hu hv) hL))
          (norm_nonneg u)) (mul_le_mul_of_nonneg_right (hcap v hv) (norm_nonneg _))
      _ ≤ 1/2 := by
        rw [hu]
        nlinarith [(le_div_iff₀ (by positivity : 0 < 4*L+2)).mp hclose]
  change ‖U u‖ ^ 2 ≤ 1/4
  nlinarith [norm_nonneg (U u)]

end Muat.QuadraticWidth
