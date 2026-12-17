import QuadraticWidth.Bounds
import HamSandwich.Theorems.BorsukUlam

/-! Supplement to QuadraticWidth. The observation here is noiseless and has unit gain.
All continuity assumptions on the observations concern the unit sphere only. -/

noncomputable section
namespace Muat.QuadraticWidth.SideInformation

open SphereOddDegree InnerProductSpace

abbrev UnitSphere (n : ℕ) := ↥(Metric.sphere (0 : E n) 1)

variable {n m r d k : ℕ}

private theorem coincidence (hd : d < n) (g : UnitSphere n → E d) (hg : Continuous g) :
    ∃ u, g u = g (-u) := by
  match n with
  | 0 => omega
  | 1 =>
    have : d = 0 := by omega
    subst d
    obtain ⟨u, hu⟩ := unit_exists (show 0 < 1 by decide)
    exact ⟨⟨u, by simpa only [Metric.mem_sphere, dist_zero_right] using hu⟩, Subsingleton.elim _ _⟩
  | k + 2 =>
    let L := pad (show d ≤ k + 1 by omega)
    obtain ⟨u, hu⟩ := borsuk_ulam (n := k) ⟨fun u => L (g u), L.continuous.comp hg⟩
    exact ⟨u, L.injective hu⟩

/-- The last of the m+1 scalars is stored in the length of a normalized response.
The remaining m scalars and the r response coordinates fit into n-1 dimensions. -/
theorem antipodal_zero (hd : r + (m + 1) ≤ n)
    (f : UnitSphere n → E r) (s₀ : UnitSphere n → E m) (sLast : UnitSphere n → ℝ)
    (hf : Continuous f) (hs₀ : Continuous s₀) (hsLast : Continuous sLast)
    (hodd : ∀ u, s₀ u = s₀ (-u) → sLast u = sLast (-u) → f (-u) = -f u) :
    ∃ u, f u = 0 := by
  by_contra! h
  let v : UnitSphere n → E r := fun u => ‖f u‖⁻¹ • f u
  have hv : Continuous v :=
    (hf.norm.inv₀ fun u => norm_ne_zero_iff.mpr (h u)).smul hf
  have hv1 (u) : ‖v u‖ = 1 := norm_smul_inv_norm (h u)
  let w : UnitSphere n → E r := fun u => Real.exp (sLast u) • v u
  have hw : Continuous w := hsLast.rexp.smul hv
  have hwlen (u) : ‖w u‖ = Real.exp (sLast u) := by
    dsimp only [w]
    rw [norm_smul, Real.norm_eq_abs,
      abs_of_pos (Real.exp_pos _), hv1, mul_one]
  let join : (E m × E r) ≃L[ℝ] E (m + r) := EuclideanSpace.finAddEquivProd.symm
  obtain ⟨u, hu⟩ := coincidence (n := n) (d := m + r) (by omega)
    (fun u => join (s₀ u, w u)) (join.continuous.comp (hs₀.prodMk hw))
  have hp : (s₀ u, w u) = (s₀ (-u), w (-u)) := join.injective hu
  have hwEq : w u = w (-u) := congrArg Prod.snd hp
  have hLast : sLast u = sLast (-u) := Real.exp_injective <| by
    rw [← hwlen, ← hwlen, hwEq]
  have hvNeg : v (-u) = -v u := by
    simp only [v, hodd u (congrArg Prod.fst hp) hLast, norm_neg, smul_neg]
  have hneg : w u = -w u := by
    calc
      w u = w (-u) := hwEq
      _ = -w u := by simp only [w, ← hLast, hvNeg, smul_neg]
  have hzero : (2 : ℝ) • w u = 0 := by
    rw [two_smul]
    exact eq_neg_iff_add_eq_zero.mp hneg
  have hz := (smul_eq_zero.mp hzero).resolve_left (by norm_num)
  exact (Real.exp_pos (sLast u)).ne' (by rw [← hwlen, hz, norm_zero])

/-- A generator need only be continuous on the observed pairs. Each pair consists
of the unoriented projector and an arbitrary continuous m-dimensional signal. -/
theorem killed_direction_with_scalars (hm : 1 ≤ m) (hd : r + m ≤ n)
    (s : UnitSphere n → E m) (hs : Continuous s)
    (H : ((E n →L[ℝ] E n) × E m) → E n →L[ℝ] E r)
    (hH : ContinuousOn H (Set.range fun u : UnitSphere n => (proj u.val, s u))) :
    ∃ u : UnitSphere n, H (proj u.val, s u) u.val = 0 := by
  cases m with
  | zero => omega
  | succ k =>
    let split : E (k+1) ≃L[ℝ] E k × E 1 := EuclideanSpace.finAddEquivProd
    have hc := split.continuous.comp hs
    let read : UnitSphere n → (E n →L[ℝ] E n) × E (k+1) :=
      fun u => (proj u.val, s u)
    have hread : Continuous read :=
      (continuous_proj.comp continuous_subtype_val).prodMk hs
    have hcomp : Continuous (H ∘ read) :=
      hH.comp_continuous hread (fun u => ⟨u, rfl⟩)
    refine antipodal_zero hd (fun u => H (read u) u.val)
      (fun u => (split (s u)).1) (fun u => (split (s u)).2 0)
      (hcomp.clm_apply continuous_subtype_val) hc.fst ?_ ?_
    · exact (PiLp.continuous_apply 2 _ 0).comp hc.snd
    · intro u h₀ hLast
      have heq : s u = s (-u) := by
        apply split.injective
        refine Prod.ext h₀ ?_
        ext i
        rw [Fin.eq_zero i]
        exact hLast
      change H (proj (-u.val), s (-u)) (-u.val) = -H (proj u.val, s u) u.val
      rw [proj_neg, ← heq, map_neg]

/-! ## A continuous factor with k+1 rows in dimension m+k -/

/-- The squared Frobenius norm, summed over columns in the standard basis. -/
def frobSq (D : E n →L[ℝ] E r) : ℝ :=
  ∑ i : Fin n, ‖D (EuclideanSpace.single i 1)‖ ^ 2

theorem continuous_frobSq : Continuous (frobSq (n := n) (r := r)) := by
  unfold frobSq
  exact continuous_finset_sum _ fun _ _ =>
    (continuous_id.clm_apply continuous_const).norm.pow 2

theorem frobSq_rankOne (v : E r) {u : E n} (hu : ‖u‖ = 1) :
    frobSq (rankOne ℝ v u) = ‖v‖ ^ 2 := by
  simp only [frobSq, rankOne_apply, EuclideanSpace.inner_single_right,
    conj_trivial, one_mul, norm_smul, mul_pow]
  rw [← Finset.sum_mul, ← EuclideanSpace.norm_sq_eq, hu, one_pow, one_mul]

/-- The first m coordinates in the standard splitting of Fin (m+k). -/
def signal (m k : ℕ) : E (m+k) →L[ℝ] E m :=
  (ContinuousLinearMap.fst ℝ (E m) (E k)).comp
    EuclideanSpace.finAddEquivProd.toContinuousLinearMap

/-- The remaining k coordinates. -/
def trailing (m k : ℕ) : E (m+k) →L[ℝ] E k :=
  (ContinuousLinearMap.snd ℝ (E m) (E k)).comp
    EuclideanSpace.finAddEquivProd.toContinuousLinearMap

theorem signal_apply (u : E (m+k)) (i : Fin m) :
    signal m k u i = u (Fin.castAdd k i) := rfl

theorem trailing_apply (u : E (m+k)) (i : Fin k) :
    trailing m k u i = u (Fin.natAdd m i) := rfl

theorem norm_split (u : E (m+k)) :
    ‖u‖ ^ 2 = ‖signal m k u‖ ^ 2 + ‖trailing m k u‖ ^ 2 := by
  simp only [EuclideanSpace.norm_sq_eq, signal_apply, trailing_apply]
  rw [Fin.sum_univ_add]

def axis (k : ℕ) : E (k+1) := EuclideanSpace.single (Fin.last k) 1

/-- Apply the trailing coordinate rows, then the row (a,0)ᵀ. -/
def rows (k : ℕ) (a : E m) : E (m+k) →L[ℝ] E (k+1) :=
  (pad (Nat.le_succ k)).toContinuousLinearMap.comp (trailing m k) +
    (rankOne ℝ (axis k) a).comp (signal m k)

theorem continuous_rows : Continuous (rows (m := m) k) :=
  continuous_const.add ((rankOne ℝ (axis k) (F := E m)).continuous.clm_comp continuous_const)

abbrev Reading (m k : ℕ) := (E (m+k) →L[ℝ] E (m+k)) × E m

def stacked (m k : ℕ) (p : Reading m k) : E (m+k) →L[ℝ] E (k+1) :=
  (rows k p.2).comp p.1

theorem continuous_stacked : Continuous (stacked m k) :=
  (continuous_rows.comp continuous_snd).clm_comp continuous_fst

def column (m k : ℕ) (u : E (m+k)) : E (k+1) :=
  pad (Nat.le_succ k) (trailing m k u) + ‖signal m k u‖ ^ 2 • axis k

theorem stacked_eq (u : E (m+k)) :
    stacked m k (proj u, signal m k u) = rankOne ℝ (column m k u) u := by
  unfold stacked proj
  rw [comp_rankOne]
  simp only [rows, ContinuousLinearMap.add_apply, ContinuousLinearMap.comp_apply,
    LinearIsometry.coe_toContinuousLinearMap, rankOne_apply, real_inner_self_eq_norm_sq, column]

theorem column_sq {u : E (m+k)} (hu : ‖u‖ = 1) :
    ‖column m k u‖ ^ 2 = 1 - ‖signal m k u‖ ^ 2 + (‖signal m k u‖ ^ 2) ^ 2 := by
  have he : inner ℝ (pad (Nat.le_succ k) (trailing m k u)) (axis k) = 0 := by
    rw [axis, EuclideanSpace.inner_single_right]
    simp [pad]
  have hsplit := norm_split (m := m) (k := k) u
  rw [hu, one_pow] at hsplit
  rw [column, norm_add_sq_real, inner_smul_right, he, LinearIsometry.norm_map, norm_smul,
    show ‖axis k‖ = 1 by simp [axis], mul_one, Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
  linarith

theorem stacked_frobSq {u : E (m+k)} (hu : ‖u‖ = 1) :
    frobSq (stacked m k (proj u, signal m k u)) =
      1 - ‖signal m k u‖ ^ 2 + (‖signal m k u‖ ^ 2) ^ 2 := by
  rw [stacked_eq, frobSq_rankOne _ hu, column_sq hu]

theorem stacked_floor {u : E (m+k)} (hu : ‖u‖ = 1) :
    3 / 4 ≤ frobSq (stacked m k (proj u, signal m k u)) := by
  rw [stacked_frobSq hu]
  nlinarith [sq_nonneg (‖signal m k u‖ ^ 2 - 1 / 2)]

/-- Clamping the denominator makes the generator continuous on every input pair. -/
def generator (m k : ℕ) (p : Reading m k) : E (m+k) →L[ℝ] E (k+1) :=
  (max (Real.sqrt (frobSq (stacked m k p))) (Real.sqrt 3 / 2))⁻¹ • stacked m k p

theorem continuous_generator : Continuous (generator m k) := by
  have h := (continuous_frobSq.comp (continuous_stacked (m := m) (k := k))).sqrt
  exact ((h.max continuous_const).inv₀ fun _ =>
    (lt_of_lt_of_le (by positivity : 0 < Real.sqrt 3 / 2) (le_max_right _ _)).ne').smul
      continuous_stacked

theorem generator_exact {u : E (m+k)} (hu : ‖u‖ = 1) (x : E (m+k)) :
    ‖generator m k (proj u, signal m k u) x‖ ^ 2 = (inner ℝ u x) ^ 2 := by
  have hlo := stacked_floor (m := m) (k := k) hu
  rw [stacked_eq, frobSq_rankOne _ hu] at hlo
  have hmin : Real.sqrt 3 / 2 ≤ ‖column m k u‖ := by
    nlinarith [Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 3), norm_nonneg (column m k u)]
  have hp : 0 < ‖column m k u‖ := lt_of_lt_of_le (by positivity) hmin
  rw [generator, stacked_eq, frobSq_rankOne _ hu, Real.sqrt_sq (norm_nonneg _),
    max_eq_left hmin, ContinuousLinearMap.smul_apply, rankOne_apply, norm_smul,
    norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hp), Real.norm_eq_abs,
    mul_left_comm, inv_mul_cancel₀ hp.ne', mul_one, sq_abs]

/-! ## Sharp threshold for the noiseless quadratic model -/

/-- For any choice of the m signals, a narrow generator makes error exactly one
on some unit input paired with its own direction. -/
theorem unit_error (hm : 1 ≤ m) (hd : r + m ≤ n)
    (s : UnitSphere n → E m) (hs : Continuous s)
    (H : ((E n →L[ℝ] E n) × E m) → E n →L[ℝ] E r)
    (hH : ContinuousOn H (Set.range fun u : UnitSphere n => (proj u.val, s u))) :
    ∃ u : UnitSphere n,
      |‖H (proj u.val, s u) u.val‖ ^ 2 - (inner ℝ u.val u.val) ^ 2| = 1 := by
  obtain ⟨u, hz⟩ := killed_direction_with_scalars hm hd s hs H hH
  exact ⟨u, by simp [hz, norm_eq_of_mem_sphere u]⟩

/-- With 1 ≤ m ≤ n the minimum width for exact recovery is n-m+1. The
existential quantifier on the signal is essential for the constructive direction.
The generator can even be chosen continuous on the full space of input pairs. -/
theorem exact_threshold (hm : 1 ≤ m) (hmn : m ≤ n) :
    (∃ (s : UnitSphere n → E m), Continuous s ∧
      ∃ (H : ((E n →L[ℝ] E n) × E m) → E n →L[ℝ] E r), Continuous H ∧
        ∀ (u : UnitSphere n) (x : E n),
          ‖H (proj u.val, s u) x‖ ^ 2 = (inner ℝ u.val x) ^ 2) ↔ n < r + m := by
  constructor
  · rintro ⟨s, hs, H, hH, hfit⟩
    by_contra! hd
    obtain ⟨u, he⟩ := unit_error hm hd s hs H hH.continuousOn
    rw [hfit, sub_self, abs_zero] at he
    exact zero_ne_one he
  · intro hd
    obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le hmn
    let L := pad (show k+1 ≤ r by omega)
    refine ⟨fun u => signal m k u.val, (signal m k).continuous.comp continuous_subtype_val,
      fun p => L.toContinuousLinearMap.comp (generator m k p),
      continuous_const.clm_comp continuous_generator, ?_⟩
    intro u x
    rw [ContinuousLinearMap.comp_apply, LinearIsometry.coe_toContinuousLinearMap,
      L.norm_map, generator_exact (norm_eq_of_mem_sphere u)]

#print axioms antipodal_zero
#print axioms killed_direction_with_scalars
#print axioms stacked_eq
#print axioms stacked_frobSq
#print axioms stacked_floor
#print axioms continuous_generator
#print axioms generator_exact
#print axioms unit_error
#print axioms exact_threshold

end Muat.QuadraticWidth.SideInformation
