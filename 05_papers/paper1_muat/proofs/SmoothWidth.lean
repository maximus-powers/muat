import ScalarWidth

/-! Division-free upper construction for noiseless readings in dimension m+k.
The k scaled tail rows precede the single row (a,0)ᵀP. -/

noncomputable section
namespace Muat.QuadraticWidth.SideInformation.SmoothWidth

open InnerProductSpace

variable {m k : ℕ}

theorem continuous_reading :
    Continuous (fun u : E (m+k) => (proj u, signal m k u)) :=
  continuous_proj.prodMk (signal m k).continuous

/-- On an arbitrary pair (P,a), apply P and stack the two blocks of rows. -/
def D (m k : ℕ) (p : Reading m k) : E (m+k) →L[ℝ] E (k+1) :=
  ((pad (Nat.le_succ k)).toContinuousLinearMap.comp
      (Real.sqrt (1 + ‖p.2‖ ^ 2) • trailing m k) +
    (rankOne ℝ (axis k) p.2).comp (signal m k)).comp p.1

theorem continuous_D : Continuous (D m k) := by
  have hs : Continuous (fun p : Reading m k => Real.sqrt (1 + ‖p.2‖ ^ 2)) :=
    (continuous_const.add (continuous_snd.norm.pow 2)).sqrt
  exact ((continuous_const.clm_comp (hs.smul continuous_const)).add
    (((rankOne ℝ (axis k) (F := E m)).continuous.comp continuous_snd).clm_comp
      continuous_const)).clm_comp continuous_fst

theorem D_apply (P : E (m+k) →L[ℝ] E (m+k)) (a : E m) (x : E (m+k)) :
    D m k (P, a) x =
      pad (Nat.le_succ k) (Real.sqrt (1 + ‖a‖ ^ 2) • trailing m k (P x)) +
        inner ℝ a (signal m k (P x)) • axis k := by
  simp only [D, ContinuousLinearMap.comp_apply, ContinuousLinearMap.add_apply,
    ContinuousLinearMap.smul_apply, LinearIsometry.coe_toContinuousLinearMap, rankOne_apply]

/-- For u = (a,c) and z = ‖a‖², the column is (√(1+z) c, z). -/
def weightedColumn (m k : ℕ) (u : E (m+k)) : E (k+1) :=
  pad (Nat.le_succ k) (Real.sqrt (1 + ‖signal m k u‖ ^ 2) • trailing m k u) +
    ‖signal m k u‖ ^ 2 • axis k

theorem D_eq_rankOne (u : E (m+k)) :
    D m k (proj u, signal m k u) = rankOne ℝ (weightedColumn m k u) u := by
  unfold D proj
  rw [comp_rankOne]
  simp only [ContinuousLinearMap.add_apply, ContinuousLinearMap.comp_apply,
    ContinuousLinearMap.smul_apply, LinearIsometry.coe_toContinuousLinearMap,
    rankOne_apply, real_inner_self_eq_norm_sq, weightedColumn]

theorem column_sq {u : E (m+k)} (hu : ‖u‖ = 1) :
    ‖weightedColumn m k u‖ ^ 2 =
      (‖signal m k u‖ ^ 2) ^ 2 + (1 + ‖signal m k u‖ ^ 2) * (1 - ‖signal m k u‖ ^ 2) := by
  have horth (v : E k) : inner ℝ (pad (Nat.le_succ k) v) (axis k) = 0 := by
    rw [axis, EuclideanSpace.inner_single_right]
    simp [pad]
  have hsplit := norm_split (m := m) (k := k) u
  rw [hu, one_pow] at hsplit
  have hc : ‖trailing m k u‖ ^ 2 = 1 - ‖signal m k u‖ ^ 2 := by linarith
  rw [weightedColumn, norm_add_sq_real, inner_smul_right, horth, LinearIsometry.norm_map,
    norm_smul, norm_smul, show ‖axis k‖ = 1 by simp [axis], mul_one, mul_pow,
    Real.norm_eq_abs, sq_abs, Real.sq_sqrt (by positivity), hc, Real.norm_eq_abs, sq_abs]
  ring

theorem output_sq {u : E (m+k)} (hu : ‖u‖ = 1) (x : E (m+k)) :
    ‖D m k (proj u, signal m k u) x‖ ^ 2 =
      ((‖signal m k u‖ ^ 2) ^ 2 + (1 + ‖signal m k u‖ ^ 2) * (1 - ‖signal m k u‖ ^ 2)) *
        (inner ℝ u x) ^ 2 := by
  rw [D_eq_rankOne, rankOne_apply, norm_smul, mul_pow, Real.norm_eq_abs, sq_abs,
    column_sq hu, mul_comm]

theorem D_exact {u : E (m+k)} (hu : ‖u‖ = 1) (x : E (m+k)) :
    ‖D m k (proj u, signal m k u) x‖ ^ 2 = (inner ℝ u x) ^ 2 := by
  rw [output_sq hu]
  ring

#print axioms continuous_reading
#print axioms continuous_D
#print axioms D_apply
#print axioms D_eq_rankOne
#print axioms column_sq
#print axioms output_sq
#print axioms D_exact

end Muat.QuadraticWidth.SideInformation.SmoothWidth
