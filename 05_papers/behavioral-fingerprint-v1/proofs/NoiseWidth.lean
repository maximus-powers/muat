import ScalarWidth

/-! Exact projectors and Euclidean ball noise. In singular coordinates k modes
are retained, t input and s output coordinates remain. As in ScalarWidth,
the tail rows come first. All continuity claims concern feasible readings. -/

noncomputable section
namespace Muat.QuadraticWidth.SideInformation.Noise

open InnerProductSpace

variable {n d r k t s : ℕ} {η δ : ℝ}

/-- The column of D when b estimates the retained coordinates of u. -/
def v (u : E (k+t)) (b : E k) : E (t+1) :=
  pad (Nat.le_succ t) (trailing k t u) + inner ℝ b (signal k t u) • axis t

theorem stack_rank (u : E (k+t)) (b : E k) :
    stacked k t (proj u, b) = rankOne ℝ (v u b) u := by
  unfold stacked proj
  rw [comp_rankOne]
  simp only [rows, ContinuousLinearMap.add_apply, ContinuousLinearMap.comp_apply,
    LinearIsometry.coe_toContinuousLinearMap, rankOne_apply, v]

theorem column_norm (u : E (k+t)) (b : E k) :
    ‖v u b‖ ^ 2 = ‖trailing k t u‖ ^ 2 + (inner ℝ b (signal k t u)) ^ 2 := by
  have h : inner ℝ (pad (Nat.le_succ t) (trailing k t u)) (axis t) = 0 := by
    rw [axis, EuclideanSpace.inner_single_right]
    simp [pad]
  rw [v, norm_add_sq_real, inner_smul_right, h, LinearIsometry.norm_map, norm_smul,
    show ‖axis t‖ = 1 by simp [axis], mul_one, Real.norm_eq_abs, sq_abs]
  ring

theorem positive_dot {a b : E k} (ha : ‖a‖ = 1) (hb : ‖b - a‖ < 1) :
    0 < inner ℝ b a := by
  have h := (sq_lt_sq₀ (norm_nonneg _) zero_le_one).mpr hb
  rw [norm_sub_sq_real, ha] at h
  nlinarith [sq_nonneg ‖b‖]

theorem nonvanishing {u : E (k+t)} {b : E k}
    (hu : ‖u‖ = 1) (hb : ‖b - signal k t u‖ < 1) : v u b ≠ 0 := by
  intro hz
  have h := column_norm u b
  rw [hz, norm_zero, zero_pow (by decide : 2 ≠ 0)] at h
  have hc : ‖trailing k t u‖ ^ 2 = 0 := by
    linarith [sq_nonneg ‖trailing k t u‖, sq_nonneg (inner ℝ b (signal k t u))]
  have ha := norm_split (m := k) (k := t) u
  rw [hu, hc, add_zero] at ha
  have hp := positive_dot ((sq_eq_sq₀ (norm_nonneg _) zero_le_one).mp ha.symm) hb
  linarith [sq_pos_of_pos hp]

theorem frob_pos {u : E (k+t)} {b : E k}
    (hu : ‖u‖ = 1) (hb : ‖b - signal k t u‖ < 1) :
    0 < frobSq (stacked k t (proj u, b)) := by
  rw [stack_rank, frobSq_rankOne _ hu]
  exact sq_pos_of_pos (norm_pos_iff.mpr (nonvanishing hu hb))

def normalized (k t : ℕ) (p : Reading k t) : E (k+t) →L[ℝ] E (t+1) :=
  (Real.sqrt (frobSq (stacked k t p)))⁻¹ • stacked k t p

theorem normalized_rank {u : E (k+t)} {b : E k} (hu : ‖u‖ = 1) :
    normalized k t (proj u, b) = rankOne ℝ (‖v u b‖⁻¹ • v u b) u := by
  rw [normalized, stack_rank, frobSq_rankOne _ hu, Real.sqrt_sq (norm_nonneg _)]
  apply ContinuousLinearMap.ext
  intro x
  rw [ContinuousLinearMap.smul_apply, rankOne_apply, rankOne_apply, smul_comm]

theorem normalized_exact {u : E (k+t)} {b : E k}
    (hu : ‖u‖ = 1) (hb : ‖b - signal k t u‖ < 1) :
    let H := normalized k t (proj u, b)
    (ContinuousLinearMap.adjoint H).comp H = proj u ∧ ‖H‖ = 1 ∧
      ∀ x, ‖H x‖ ^ 2 = (inner ℝ u x) ^ 2 := by
  have hw : ‖‖v u b‖⁻¹ • v u b‖ = 1 := norm_smul_inv_norm (nonvanishing hu hb)
  dsimp only
  rw [normalized_rank hu]
  refine ⟨?_, ?_, fun x => ?_⟩
  · rw [adjoint_rankOne, rankOne_comp_rankOne, real_inner_self_eq_norm_sq,
      hw, one_pow, one_smul, proj]
  · rw [norm_rankOne, hw, hu, one_mul]
  · rw [rankOne_apply, norm_smul, hw, mul_one, Real.norm_eq_abs, sq_abs]

/-- At fixed x the difference is signed. Its absolute maximum is attained at u = x. -/
def G (u x : E n) := (1 + inner ℝ u x) ^ 2

theorem sign_gap (u x : E n) : G u x - G (-u) x = 4 * inner ℝ u x := by
  unfold G
  rw [inner_neg_left]
  ring

theorem sign_extremum {x : E n} (hx : ‖x‖ = 1) :
    (∀ u : E n, ‖u‖ = 1 → |G u x - G (-u) x| ≤ 4) ∧ G x x - G (-x) x = 4 := by
  constructor
  · intro u hu
    rw [sign_gap, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 4)]
    have h := abs_real_inner_le_norm u x
    rw [hu, hx] at h
    linarith
  · rw [sign_gap, real_inner_self_eq_norm_sq, hx, one_pow, mul_one]

/-- Finite-dimensional measurements with any number of output coordinates. -/
abbrev Obs (n d : ℕ) := (E n →L[ℝ] E n) × E d

def feasible (A : E n →L[ℝ] E d) (η : ℝ) : Set (Obs n d) :=
  {p | ∃ u e, ‖u‖ = 1 ∧ ‖e‖ ≤ η ∧ p = (proj u, A u + e)}

def Exact (A : E n →L[ℝ] E d) (η : ℝ) (r : ℕ) : Prop :=
  ∃ H : Obs n d → E n →L[ℝ] E r, ContinuousOn H (feasible A η) ∧
    ∀ u e, ‖u‖ = 1 → ‖e‖ ≤ η → ∀ x, ‖H (proj u, A u + e) x‖ ^ 2 = (inner ℝ u x) ^ 2

variable {A : E (k+t) →L[ℝ] E (k+s)} {σ : Fin k → ℝ}

/-- Invert the retained gains only. δ will be their positive lower bound. -/
def recover (σ : Fin k → ℝ) (s : ℕ) (z : E (k+s)) : E k :=
  WithLp.toLp 2 fun i => signal k s z i / σ i

theorem continuous_recover : Continuous (recover σ s) := by
  apply (PiLp.continuous_toLp 2 (fun _ : Fin k => ℝ)).comp
  exact continuous_pi fun i =>
    ((PiLp.continuous_apply 2 _ i).comp (signal k s).continuous).div_const (σ i)

theorem inverse_error (hη : 0 ≤ η) (hδ : η < δ) (hg : ∀ i, δ ≤ σ i)
    (hA : ∀ u i, signal k s (A u) i = σ i * signal k t u i)
    (u : E (k+t)) {e : E (k+s)} (he : ‖e‖ ≤ η) :
    ‖recover σ s (A u + e) - signal k t u‖ ≤ η / δ ∧ η / δ < 1 := by
  have hd := hη.trans_lt hδ
  refine ⟨(le_div_iff₀ hd).mpr ?_, (div_lt_one hd).mpr hδ⟩
  apply le_trans _ he
  apply (sq_le_sq₀ (mul_nonneg (norm_nonneg _) hd.le) (norm_nonneg _)).mp
  rw [mul_pow, norm_split (m := k) (k := s) e]
  apply le_trans _ (le_add_of_nonneg_right (sq_nonneg _))
  rw [EuclideanSpace.norm_sq_eq, EuclideanSpace.norm_sq_eq, Finset.sum_mul]
  apply Finset.sum_le_sum
  intro i _
  have hi := hd.trans_le (hg i)
  have heq : (recover σ s (A u + e) - signal k t u) i = signal k s e i / σ i := by
    change signal k s (A u + e) i / σ i - signal k t u i = _
    rw [map_add, PiLp.add_apply, hA u i, add_div, mul_div_cancel_left₀ _ hi.ne', add_sub_cancel_left]
  rw [heq, ← mul_pow, norm_div, Real.norm_of_nonneg hi.le]
  apply (sq_le_sq₀ (by positivity) (norm_nonneg _)).mpr
  exact (mul_le_mul_of_nonneg_left (hg i) (by positivity)).trans_eq
    (div_mul_cancel₀ _ hi.ne')

def decode (σ : Fin k → ℝ) (t s : ℕ) (p : Obs (k+t) (k+s)) :=
  normalized k t (p.1, recover σ s p.2)

theorem ball_exact (hη : 0 ≤ η) (hδ : η < δ) (hg : ∀ i, δ ≤ σ i)
    (hA : ∀ u i, signal k s (A u) i = σ i * signal k t u i)
    {u : E (k+t)} {e : E (k+s)} (hu : ‖u‖ = 1) (he : ‖e‖ ≤ η) :
    let H := decode σ t s (proj u, A u + e)
    (ContinuousLinearMap.adjoint H).comp H = proj u ∧ ‖H‖ = 1 ∧
      ∀ x, ‖H x‖ ^ 2 = (inner ℝ u x) ^ 2 := by
  obtain ⟨h₁, h₂⟩ := inverse_error hη hδ hg hA u he
  exact normalized_exact hu (h₁.trans_lt h₂)

theorem continuous_decode (hη : 0 ≤ η) (hδ : η < δ) (hg : ∀ i, δ ≤ σ i)
    (hA : ∀ u i, signal k s (A u) i = σ i * signal k t u i) :
    ContinuousOn (decode σ t s) (feasible A η) := by
  let D : Obs (k+t) (k+s) → E (k+t) →L[ℝ] E (t+1) :=
    fun p => stacked k t (p.1, recover σ s p.2)
  have hc : Continuous D := continuous_stacked.comp
    (continuous_fst.prodMk (continuous_recover.comp continuous_snd))
  refine (((continuous_frobSq.comp hc).sqrt.continuousOn.inv₀ ?_).smul hc.continuousOn)
  rintro _ ⟨u, e, hu, he, rfl⟩
  obtain ⟨h₁, h₂⟩ := inverse_error hη hδ hg hA u he
  exact (Real.sqrt_pos_of_pos (frob_pos hu (h₁.trans_lt h₂))).ne'

theorem upper (hη : 0 ≤ η) (hδ : η < δ) (hg : ∀ i, δ ≤ σ i)
    (hA : ∀ u i, signal k s (A u) i = σ i * signal k t u i)
    (hr : t + 1 ≤ r) : Exact A η r := by
  let L := pad hr
  refine ⟨fun p => L.toContinuousLinearMap.comp (decode σ t s p),
    continuousOn_const.clm_comp (continuous_decode hη hδ hg hA), ?_⟩
  intro u e hu he x
  rw [ContinuousLinearMap.comp_apply, LinearIsometry.coe_toContinuousLinearMap, L.norm_map]
  exact (ball_exact hη hδ hg hA hu he).2.2 x

theorem projector_upper {B : E n →L[ℝ] E d} (hr : n ≤ r) : Exact B η r := by
  refine ⟨fun p => (pad hr).toContinuousLinearMap.comp p.1,
    (continuous_const.clm_comp continuous_fst).continuousOn, ?_⟩
  intro u e hu he x
  simp only [ContinuousLinearMap.comp_apply, LinearIsometry.coe_toContinuousLinearMap,
    LinearIsometry.norm_map, proj, rankOne_apply, norm_smul, hu, mul_one, Real.norm_eq_abs, sq_abs]

/-- If a continuous m-scalar reading can be turned into a feasible measurement
for each direction, the imported noiseless obstruction applies to this slice. -/
theorem lower_slice {B : E n →L[ℝ] E d} {m : ℕ} (hm : 1 ≤ m)
    (f : UnitSphere n → E m) (hf : Continuous f) (T : E m → E d) (hT : Continuous T)
    (hc : ∀ u : UnitSphere n, ‖T (f u) - B u.val‖ ≤ η)
    (h : Exact B η r) : n < r + m := by
  obtain ⟨H, hH, hfit⟩ := h
  by_contra! hd
  let lift : Obs n m → Obs n d := fun p => (p.1, T p.2)
  have hl : Continuous lift := continuous_fst.prodMk (hT.comp continuous_snd)
  have hcomp : ContinuousOn (H ∘ lift)
      (Set.range fun u : UnitSphere n => (proj u.val, f u)) := by
    apply hH.comp hl.continuousOn
    rintro _ ⟨u, rfl⟩
    refine ⟨u.val, T (f u) - B u.val, norm_eq_of_mem_sphere u, hc u, ?_⟩
    simp [lift]
  obtain ⟨u, hu⟩ := unit_error hm hd f hf (H ∘ lift) hcomp
  have h₁ := hfit u.val (T (f u) - B u.val) (norm_eq_of_mem_sphere u) (hc u) u.val
  rw [add_sub_cancel] at h₁
  change |‖H (proj u.val, T (f u)) u.val‖ ^ 2 - (inner ℝ u.val u.val) ^ 2| = 1 at hu
  rw [h₁, sub_self, abs_zero] at hu
  exact zero_ne_one hu

/-- Restore the leading output coordinates with a zero tail. -/
def keep (s : ℕ) (a : E k) : E (k+s) :=
  EuclideanSpace.finAddEquivProd.symm (a, (0 : E s))

theorem continuous_keep : Continuous (keep (k := k) s) :=
  EuclideanSpace.finAddEquivProd.symm.continuous.comp
    (continuous_id.prodMk continuous_const)

theorem cancel_cost (z : E (k+s)) :
    ‖keep s (signal k s z) - z‖ = ‖trailing k s z‖ := by
  have h := (EuclideanSpace.finAddEquivProd (𝕜 := ℝ) (n := k) (m := s)).apply_symm_apply
    (signal k s z, (0 : E s))
  have h₁ := congrArg Prod.fst h
  have h₂ := congrArg Prod.snd h
  change signal k s (keep s (signal k s z)) = signal k s z at h₁
  change trailing k s (keep s (signal k s z)) = 0 at h₂
  apply (sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)).mp
  rw [norm_split (m := k) (k := s), map_sub, map_sub, h₁, h₂, sub_self, zero_sub,
    norm_neg, norm_zero, zero_pow (by decide : 2 ≠ 0), zero_add]

/-- The discarded block may be rectangular. Equality at the noise radius is allowed. -/
theorem cancel_bound (hη : 0 ≤ η)
    (htail : ∀ u, ‖trailing k s (A u)‖ ≤ η * ‖trailing k t u‖)
    (u : UnitSphere (k+t)) : ‖keep s (signal k s (A u.val)) - A u.val‖ ≤ η := by
  rw [cancel_cost]
  apply (htail _).trans
  apply mul_le_of_le_one_right hη
  apply (sq_le_sq₀ (norm_nonneg _) zero_le_one).mp
  have hs := norm_split (m := k) (k := t) u.val
  rw [norm_eq_of_mem_sphere u] at hs
  linarith [sq_nonneg ‖signal k t u.val‖]

theorem lower (hη : 0 ≤ η)
    (htail : ∀ u, ‖trailing k s (A u)‖ ≤ η * ‖trailing k t u‖)
    (h : Exact A η r) : k + t - (k - 1) ≤ r := by
  have hc := cancel_bound hη htail
  by_cases hk : 1 ≤ k
  · have hdim := lower_slice hk (fun u : UnitSphere (k+t) => signal k s (A u.val))
      ((signal k s).continuous.comp (A.continuous.comp continuous_subtype_val))
      (keep s) continuous_keep hc h
    omega
  · -- No retained coordinates. A dummy constant scalar gives the n-row bound.
    have hk₀ : k = 0 := by omega
    subst k
    have hdim := lower_slice (show 1 ≤ 1 by decide)
      (fun _ : UnitSphere (0+t) => (0 : E 1)) continuous_const
      (fun _ => keep s (0 : E 0)) continuous_const (by
        intro u
        have hh := hc u
        rw [show signal 0 s (A u.val) = 0 from Subsingleton.elim _ _] at hh
        exact hh) h
    omega

/-- Sharp threshold in singular coordinates. The head gains are at least δ > η,
and the tail block has norm at most η. For an empty head choose any δ > η.
Natural subtraction k - 1 is truncated at zero. -/
theorem exact_threshold_ball (hη : 0 ≤ η) (hδ : η < δ) (hg : ∀ i, δ ≤ σ i)
    (hA : ∀ u i, signal k s (A u) i = σ i * signal k t u i)
    (htail : ∀ u, ‖trailing k s (A u)‖ ≤ η * ‖trailing k t u‖) :
    Exact A η r ↔ k + t - (k - 1) ≤ r := by
  refine ⟨lower hη htail, fun hr => ?_⟩
  by_cases hk : k = 0
  · exact projector_upper (by omega)
  · exact upper hη hδ hg hA (by omega)

/-- Singular values are indexed by input coordinates, with zeros for a kernel.
The tail energy identity allows any output dimension, including no tail rows. -/
theorem singular_threshold (sv : Fin (k+t) → ℝ) (hη : 0 ≤ η)
    (hhead : ∀ i : Fin k, η < sv (Fin.castAdd t i))
    (htail : ∀ i : Fin t, sv (Fin.natAdd k i) ∈ Set.Icc 0 η)
    (hA : ∀ u i, signal k s (A u) i = sv (Fin.castAdd t i) * signal k t u i)
    (henergy : ∀ u, ‖trailing k s (A u)‖ ^ 2 =
      ∑ i : Fin t, (sv (Fin.natAdd k i) * trailing k t u i) ^ 2) :
    Exact A η r ↔ k + t - ((Finset.univ.filter fun i => η < sv i).card - 1) ≤ r := by
  have count : (Finset.univ.filter fun i => η < sv i).card = k := by
    rw [Finset.card_filter, Fin.sum_univ_add]
    simp [hhead, fun i => not_lt.mpr (htail i).2]
  rw [count]
  have gap : ∃ δ, η < δ ∧ ∀ i : Fin k, δ ≤ sv (Fin.castAdd t i) := by
    by_cases hk : k = 0
    · subst k
      exact ⟨η + 1, by linarith, fun i => Fin.elim0 i⟩
    obtain ⟨i, _, hi⟩ := Finset.exists_min_image Finset.univ
      (fun i : Fin k => sv (Fin.castAdd t i)) ⟨⟨0, by omega⟩, Finset.mem_univ _⟩
    exact ⟨_, hhead i, fun j => hi j (Finset.mem_univ j)⟩
  obtain ⟨δ, hδ, hg⟩ := gap
  apply exact_threshold_ball hη hδ hg hA
  intro u
  apply (sq_le_sq₀ (norm_nonneg _) (mul_nonneg hη (norm_nonneg _))).mp
  rw [henergy, mul_pow, EuclideanSpace.norm_sq_eq, Finset.mul_sum]
  apply Finset.sum_le_sum
  intro i _
  rw [mul_pow, Real.norm_eq_abs, sq_abs]
  exact mul_le_mul_of_nonneg_right ((sq_le_sq₀ (htail i).1 hη).mpr (htail i).2) (sq_nonneg _)

/-- Transport a decoder through orthogonal changes of coordinates, including
the projector, the noise ball and the test input. -/
theorem pullback {n' d' : ℕ} {B : E n →L[ℝ] E d} {C : E n' →L[ℝ] E d'}
    (U : E n ≃ₗᵢ[ℝ] E n') (V : E d ≃ₗᵢ[ℝ] E d') (h : ∀ u, C (U u) = V (B u))
    (hc : Exact C η r) : Exact B η r := by
  obtain ⟨H, hH, fit⟩ := hc
  let L := U.toContinuousLinearEquiv.toContinuousLinearMap
  let M := U.symm.toContinuousLinearEquiv.toContinuousLinearMap
  let F : Obs n d → Obs n' d' := fun p => (L.comp (p.1.comp M), V p.2)
  have hF : Continuous F :=
    (continuous_const.clm_comp (continuous_fst.clm_comp continuous_const)).prodMk
      (V.continuous.comp continuous_snd)
  have hread (u : E n) (e : E d) :
      F (proj u, B u + e) = (proj (U u), C (U u) + V e) := by
    refine Prod.ext ?_ ?_
    · apply ContinuousLinearMap.ext
      intro x
      change U (proj u (U.symm x)) = proj (U u) x
      rw [proj, proj, rankOne_apply, rankOne_apply, map_smul, U.inner_map_eq_flip]
    · change V (B u + e) = _
      rw [map_add, h]
  refine ⟨fun p => (H (F p)).comp L, (hH.comp hF.continuousOn ?_).clm_comp continuousOn_const, ?_⟩
  · rintro _ ⟨u, e, hu, he, rfl⟩
    exact ⟨U u, V e, (U.norm_map u).trans hu, (V.norm_map e).trans_le he, hread u e⟩
  · intro u e hu he x
    change ‖H (F (proj u, B u + e)) (U x)‖ ^ 2 = _
    rw [hread, fit _ _ ((U.norm_map u).trans hu) ((V.norm_map e).trans_le he), U.inner_map_map]

theorem orthogonal_iff {n' d' : ℕ} {B : E n →L[ℝ] E d} {C : E n' →L[ℝ] E d'}
    (U : E n ≃ₗᵢ[ℝ] E n') (V : E d ≃ₗᵢ[ℝ] E d') (h : ∀ u, C (U u) = V (B u)) :
    Exact B η r ↔ Exact C η r := by
  refine ⟨pullback U.symm V.symm ?_, pullback U V h⟩
  intro u
  rw [← U.apply_symm_apply u, h, V.symm_apply_apply, U.symm_apply_apply]

#print axioms stack_rank
#print axioms column_norm
#print axioms positive_dot
#print axioms nonvanishing
#print axioms frob_pos
#print axioms normalized_rank
#print axioms normalized_exact
#print axioms sign_gap
#print axioms sign_extremum
#print axioms continuous_recover
#print axioms inverse_error
#print axioms ball_exact
#print axioms continuous_decode
#print axioms upper
#print axioms projector_upper
#print axioms lower_slice
#print axioms continuous_keep
#print axioms cancel_cost
#print axioms cancel_bound
#print axioms lower
#print axioms exact_threshold_ball
#print axioms singular_threshold
#print axioms pullback
#print axioms orthogonal_iff

end Muat.QuadraticWidth.SideInformation.Noise
