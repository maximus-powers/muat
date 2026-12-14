import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.InnerProductSpace.LinearMap
import Mathlib.Tactic

/-! Exact feasibility radii for noisy gain and a bounded sum of squares. -/

noncomputable section
namespace Muat.QuadraticWidth

open InnerProductSpace

abbrev E (n : ℕ) := EuclideanSpace ℝ (Fin n)
abbrev Panel (n : ℕ) := (E n →L[ℝ] E n) × ℝ
abbrev Decoder (n r : ℕ) := Panel n → E n →L[ℝ] E r
variable {n r : ℕ} {η b e : ℝ}

def proj (u : E n) : E n →L[ℝ] E n := rankOne ℝ u u

@[simp] theorem proj_neg (u : E n) : proj (-u) = proj u := by
  ext x
  simp only [proj, rankOne_apply, inner_neg_left, neg_smul, smul_neg, neg_neg]

theorem continuous_proj : Continuous (proj (n := n)) := by
  exact (rankOne (E := E n) (F := E n) ℝ).continuous.clm_apply continuous_id

/-- The full domain of readings. The real coordinate is a noisy gain. -/
def panels (n : ℕ) : Set (Panel n) :=
  {p | (∃ u : E n, ‖u‖ = 1 ∧ proj u = p.1) ∧ p.2 ∈ Set.Icc (0:ℝ) 1}

def Fits (η e : ℝ) (F : Panel n → E n → ℝ) : Prop :=
  ∀ p ∈ panels n, ∀ a ∈ Set.Icc (0:ℝ) 1, |p.2 - a| ≤ η →
    ∀ x : E n, ‖x‖ = 1 → |F p x - a * ‖p.1 x‖ ^ 2| ≤ e

def output (H : Decoder n r) (p : Panel n) (x : E n) : ℝ := ‖H p x‖ ^ 2

def Admissible (b : ℝ) (H : Decoder n r) : Prop :=
  ∀ p ∈ panels n, ∀ x : E n, ‖x‖ = 1 → output H p x ≤ b

/-- Zero padding as a linear isometric embedding, used on both sides of the threshold. -/
def pad (h : n ≤ r) : E n →ₗᵢ[ℝ] E r where
  toFun v := WithLp.toLp 2 fun i : Fin r => if hi : i.val < n then v ⟨i.val, hi⟩ else 0
  map_add' x y := by
    ext i
    by_cases hi : i.val < n <;> simp [hi]
  map_smul' c x := by
    ext i
    by_cases hi : i.val < n <;> simp [hi]
  norm_map' v := by
    apply (sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)).mp
    rw [EuclideanSpace.norm_sq_eq, EuclideanSpace.norm_sq_eq]
    symm
    refine Fintype.sum_of_injective _ (Fin.castLE_injective h) _ _ ?_ ?_
    · intro i hi
      have hv : ¬ i.val < n := fun lt => hi ⟨⟨i.val, lt⟩, rfl⟩
      simp [hv]
    · intro i
      simp [i.isLt]

theorem proj_self {u : E n} (hu : ‖u‖ = 1) : proj u u = u := by
  simp [proj, hu]

theorem projected_le {p : Panel n} (hp : p ∈ panels n) {x : E n} (hx : ‖x‖ = 1) :
    ‖p.1 x‖ ^ 2 ≤ 1 := by
  obtain ⟨u, hu, he⟩ := hp.1
  have h : ‖p.1 x‖ ≤ 1 := by
    simpa [← he, proj, hu, hx] using (p.1.le_opNorm x)
  nlinarith [norm_nonneg (p.1 x)]

def gain (η b t : ℝ) := min b (if η ≤ 1/2 then t else 1/2)

theorem gain_bounds (hb : 0 ≤ b) {t : ℝ} (ht : t ∈ Set.Icc (0:ℝ) 1) :
    0 ≤ gain η b t ∧ gain η b t ≤ b := by
  unfold gain
  refine ⟨le_min hb ?_, min_le_left _ _⟩
  split <;> first | exact ht.1 | norm_num

theorem gain_accuracy {a t : ℝ} (ha : a ∈ Set.Icc (0:ℝ) 1)
    (ht : |t - a| ≤ η) :
    |gain η b t - a| ≤ max (min η (1/2)) (1-b) := by
  rcases ha with ⟨ha, ha'⟩
  have lo := le_max_left (min η (1/2)) (1-b)
  have hi := le_max_right (min η (1/2)) (1-b)
  unfold gain
  rcases abs_le.mp ht with ⟨ht₁, ht₂⟩
  split
  · rename_i h
    rw [min_eq_left h] at lo hi ⊢
    rw [abs_le]
    constructor
    · rw [le_sub_iff_add_le, le_min_iff]
      constructor <;> linarith
    · linarith [min_le_right b t]
  · rename_i h
    rw [min_eq_right (le_of_not_ge h)] at lo hi ⊢
    rw [abs_le]
    constructor
    · rw [le_sub_iff_add_le, le_min_iff]
      constructor <;> linarith
    · linarith [min_le_right b (1/2:ℝ)]

def ideal (η b : ℝ) (p : Panel n) (x : E n) := gain η b p.2 * ‖p.1 x‖ ^ 2

theorem ideal_fits (he : max (min η (1/2)) (1-b) ≤ e) :
    Fits η e (ideal (n := n) η b) := by
  intro p hp a ha hpa x hx
  unfold ideal
  rw [← sub_mul, abs_mul, abs_of_nonneg (sq_nonneg ‖p.1 x‖)]
  exact (mul_le_of_le_one_right (abs_nonneg _) (projected_le hp hx)).trans
    ((gain_accuracy ha hpa).trans he)

theorem ideal_admissible (hb : 0 ≤ b) {H : Decoder n r}
    (h : ∀ p ∈ panels n, ∀ x, output H p x = ideal η b p x) : Admissible b H := by
  intro p hp x hx
  rw [h p hp]
  exact (mul_le_of_le_one_right (gain_bounds hb hp.2).1 (projected_le hp hx)).trans
    (gain_bounds hb hp.2).2

theorem unit_exists (hn : 0 < n) : ∃ u : E n, ‖u‖ = 1 :=
  ⟨EuclideanSpace.single ⟨0, hn⟩ 1, by simp⟩

theorem observation_radius (hn : 0 < n) (hη : 0 ≤ η) :
    (∃ F : Panel n → E n → ℝ, Fits η e F) ↔ min η (1/2) ≤ e := by
  constructor
  · rintro ⟨F, hF⟩
    obtain ⟨u, hu⟩ := unit_exists hn
    let d := min η (1/2)
    have hd : 0 ≤ d := le_min hη (by norm_num)
    have hm : d ≤ 1/2 := min_le_right _ _
    have he : d ≤ η := min_le_left _ _
    let p : Panel n := (proj u, 1/2)
    have hp : p ∈ panels n := ⟨⟨u, hu, rfl⟩, by norm_num [p]⟩
    have h (a : ℝ) (ha : a ∈ Set.Icc (0:ℝ) 1) (hs : |1/2-a| ≤ η) :
        |F p u - a| ≤ e := by
      simpa only [p, proj_self hu, hu, one_pow, mul_one] using hF p hp a ha hs u hu
    have h₁ := h (1/2-d) (by constructor <;> linarith) (by rw [abs_le]; constructor <;> linarith)
    have h₂ := h (1/2+d) (by constructor <;> linarith) (by rw [abs_le]; constructor <;> linarith)
    change d ≤ e
    linarith [(abs_le.mp h₁).2, (abs_le.mp h₂).1]
  · intro he
    exact ⟨ideal η 1, ideal_fits (max_le he (by linarith [le_min hη (show (0:ℝ) ≤ 1/2 by norm_num)]))⟩

theorem cap_lower (hn : 0 < n) (hη : 0 ≤ η) {H : Decoder n r} (hc : Admissible b H)
    (hf : Fits η e (output H)) : max (min η (1/2)) (1-b) ≤ e := by
  obtain ⟨u, hu⟩ := unit_exists hn
  have hp : (proj u, 1) ∈ panels n := ⟨⟨u, hu, rfl⟩, by norm_num⟩
  have err := hf _ hp 1 (by simp) (by simpa using hη) u hu
  simp only [proj_self hu, hu, one_pow, one_mul] at err
  exact max_le ((observation_radius hn hη).mp ⟨_, hf⟩) (by linarith [hc _ hp u hu, (abs_le.mp err).1])

theorem fit_of_output {H : Decoder n r} (hb : 0 ≤ b)
    (he : max (min η (1/2)) (1-b) ≤ e)
    (h : ∀ p ∈ panels n, ∀ x, output H p x = ideal η b p x) :
    Admissible b H ∧ Fits η e (output H) := by
  refine ⟨ideal_admissible hb h, ?_⟩
  intro p hp a ha hat x hx
  rw [h p hp]
  exact ideal_fits he p hp a ha hat x hx

/-- An arbitrary choice of orientation suffices to fit the best capped gain with one row. -/
theorem representation_radius (hn : 0 < n) (hr : 0 < r) (hη : 0 ≤ η) (hb : 0 ≤ b) :
    (∃ H : Decoder n r, Admissible b H ∧ Fits η e (output H)) ↔
      max (min η (1/2)) (1-b) ≤ e := by
  constructor
  · rintro ⟨H, hc, hf⟩
    exact cap_lower hn hη hc hf
  intro he
  obtain ⟨v, hv⟩ := unit_exists hr
  classical
  let dir (p : Panel n) : E n :=
    if h : p ∈ panels n then Classical.choose h.1 else 0
  let H : Decoder n r := fun p => Real.sqrt (gain η b p.2) • rankOne ℝ v (dir p)
  refine ⟨H, fit_of_output hb he ?_⟩
  intro p hp x
  have hd : ‖dir p‖ = 1 ∧ proj (dir p) = p.1 := by
    simpa only [dir, dif_pos hp] using Classical.choose_spec hp.1
  simp only [ideal, output, H, ContinuousLinearMap.smul_apply, ← hd.2, proj,
    rankOne_apply, norm_smul, hv, hd.1, mul_one, mul_pow, Real.norm_eq_abs, sq_abs,
    Real.sq_sqrt (gain_bounds hb hp.2).1]

theorem wide_feasible (hw : n ≤ r) (hb : 0 ≤ b)
    (he : max (min η (1/2)) (1-b) ≤ e) :
    ∃ H : Decoder n r, ContinuousOn H (panels n) ∧ Admissible b H ∧ Fits η e (output H) := by
  let H : Decoder n r := fun p =>
    Real.sqrt (gain η b p.2) • (pad hw).toContinuousLinearMap.comp p.1
  refine ⟨H, Continuous.continuousOn ?_, fit_of_output hb he ?_⟩
  · have g : Continuous (fun p : Panel n => gain η b p.2) := by
      unfold gain
      split <;> fun_prop
    exact g.sqrt.smul (continuous_const.clm_comp continuous_fst)
  · intro p hp x
    simp only [ideal, output, H, ContinuousLinearMap.smul_apply, ContinuousLinearMap.comp_apply,
      LinearIsometry.coe_toContinuousLinearMap, LinearIsometry.norm_map, norm_smul,
      mul_pow, Real.norm_eq_abs, sq_abs, Real.sq_sqrt (gain_bounds hb hp.2).1]

theorem zero_feasible (hb : 0 ≤ b) (he : 1 ≤ e) :
    ∃ H : Decoder n r, ContinuousOn H (panels n) ∧ Admissible b H ∧ Fits η e (output H) := by
  refine ⟨fun _ => 0, continuousOn_const, ?_, ?_⟩
  · intro p _ x _
    simpa [output] using hb
  · intro p hp a ha _ x hx
    have h : 0 ≤ a * ‖p.1 x‖^2 := mul_nonneg ha.1 (sq_nonneg _)
    have h' := (mul_le_of_le_one_right ha.1 (projected_le hp hx)).trans ha.2
    simpa [output, abs_of_nonneg h] using h'.trans he

end Muat.QuadraticWidth
