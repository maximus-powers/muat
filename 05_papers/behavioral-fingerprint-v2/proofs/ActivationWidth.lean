import QuadraticWidth
import Mathlib.Probability.CDF
import Mathlib.Probability.Distributions.Gaussian.Real

/-! Section 8.3 formalization: ReLU, monotone, GELU, and Transformer FFN width bounds.

On the space of rank-one orthogonal projectors `P = u uᵀ` (`‖u‖ = 1`) in `ℝⁿ` with target
`|⟨u, x⟩|` on the closed unit ball:
- `monotone_width_lower` and `monotone_width_const_half`: Corollary 6 lower bound (`1 / 2`)
  for any nondecreasing activation with `h ≤ n` hidden units and biases.
- `relu_width_exact`: Corollary 6 upper bound (`0`) for ReLU with `h ≥ n + 1` hidden units.
- `ffn_width_lower`: Transformer FFN block lower bound (`1 / 2`) for any coordinatewise
  activation with an affine skip and `h < n` hidden units.
- `gelu_width_approx`: Exact Gaussian GELU uniform approximation to arbitrary `ε > 0`
  with `h ≥ n + 1` hidden units. -/

noncomputable section
namespace Muat.ActivationWidth

open InnerProductSpace MeasureTheory ProbabilityTheory Set
open Muat.QuadraticWidth

/-- The set of rank-one orthogonal projectors onto unit directions in `ℝⁿ`. -/
def projSet (n : ℕ) : Set (E n →L[ℝ] E n) :=
  {P | ∃ u : E n, ‖u‖ = 1 ∧ P = proj u}

/-- Single-hidden-layer scalar network with activation `σ`, output bias `b`,
output weights `c`, input weights `w`, and hidden biases `a`. -/
def net {n h : ℕ} (σ : ℝ → ℝ) (b : ℝ) (c : Fin h → ℝ) (w : Fin h → E n)
    (a : Fin h → ℝ) (x : E n) : ℝ :=
  b + ∑ i : Fin h, c i * σ (inner ℝ (w i) x + a i)

/-- Rectified linear unit `t ↦ max t 0`. -/
def relu (t : ℝ) : ℝ := max t 0

/-- Position-wise Transformer FFN block with affine skip `A x + b` and
coordinatewise activation `σ`. -/
def ffn {n h : ℕ} (σ : ℝ → ℝ) (A : E n →L[ℝ] ℝ) (b : ℝ) (C : Fin h → ℝ)
    (W : E n →L[ℝ] E h) (a : Fin h → ℝ) (x : E n) : ℝ :=
  A x + b + ∑ i : Fin h, C i * σ ((W x) i + a i)

/-- Exact Gaussian error linear unit `t ↦ t · Φ(t)` where `Φ` is the standard normal CDF. -/
def gelu (t : ℝ) : ℝ := t * cdf (gaussianReal 0 1) t

private lemma proj_mem_projSet {n : ℕ} {u : E n} (hu : ‖u‖ = 1) : proj u ∈ projSet n :=
  ⟨u, hu, rfl⟩

/-! ## Corollary 6 lower bound: any nondecreasing activation with `h ≤ n` units -/

private lemma monotone_scaled_comp {σ : ℝ → ℝ} (hσ : Monotone σ) {c d a : ℝ}
    (hcd : 0 ≤ c * d) : Monotone (fun t : ℝ => c * σ (t * d + a)) := by
  intro t₁ t₂ ht
  rcases lt_trichotomy c 0 with hc | rfl | hc
  · have hd : d ≤ 0 := nonpos_of_mul_nonneg_right hcd hc
    have harg : t₂ * d + a ≤ t₁ * d + a := by nlinarith
    exact mul_le_mul_of_nonpos_left (hσ harg) hc.le
  · simp
  · have hd : 0 ≤ d := nonneg_of_mul_nonneg_right hcd hc
    have harg : t₁ * d + a ≤ t₂ * d + a := by nlinarith
    exact mul_le_mul_of_nonneg_left (hσ harg) hc.le

private lemma antitone_scaled_comp {σ : ℝ → ℝ} (hσ : Monotone σ) {c d a : ℝ}
    (hcd : c * d ≤ 0) : Antitone (fun t : ℝ => c * σ (t * d + a)) := by
  have hm : Monotone (fun t : ℝ => (-c) * σ (t * d + a)) :=
    monotone_scaled_comp hσ (by linarith)
  intro t₁ t₂ ht
  have hle := hm ht
  linarith

private lemma exists_same_sign_slopes {n h : ℕ} (hn : 1 ≤ n) (hh : h ≤ n)
    {c : (E n →L[ℝ] E n) → Fin h → ℝ} {w : (E n →L[ℝ] E n) → Fin h → E n}
    (hc : ContinuousOn c (projSet n)) (hw : ContinuousOn w (projSet n)) :
    ∃ u : E n, ‖u‖ = 1 ∧
      ((∀ i : Fin h, 0 ≤ c (proj u) i * inner ℝ (w (proj u) i) u) ∨
       (∀ i : Fin h, c (proj u) i * inner ℝ (w (proj u) i) u ≤ 0)) := by
  cases h with
  | zero =>
    obtain ⟨u, hu⟩ := unit_exists (by omega : 0 < n)
    exact ⟨u, hu, Or.inl fun i => Fin.elim0 i⟩
  | succ m =>
    cases m with
    | zero =>
      obtain ⟨u, hu⟩ := unit_exists (by omega : 0 < n)
      refine ⟨u, hu, ?_⟩
      rcases le_total 0 (c (proj u) 0 * inner ℝ (w (proj u) 0) u) with hs | hs
      · exact Or.inl fun i => by rw [Fin.eq_zero i]; exact hs
      · exact Or.inr fun i => by rw [Fin.eq_zero i]; exact hs
    | succ m =>
      obtain ⟨k, rfl⟩ : ∃ k, n = k + 2 := ⟨n - 2, by omega⟩
      have hm : m + 1 ≤ k + 1 := by omega
      have hproj : Continuous (fun u : SphereOddDegree.Sphere (k + 1) => proj u.val) :=
        continuous_proj.comp continuous_subtype_val
      have hrange : ∀ u : SphereOddDegree.Sphere (k + 1), proj u.val ∈ projSet (k + 2) :=
        fun u => proj_mem_projSet (norm_eq_of_mem_sphere u)
      have hcS : Continuous (fun u : SphereOddDegree.Sphere (k + 1) => c (proj u.val)) :=
        hc.comp_continuous hproj hrange
      have hwS : Continuous (fun u : SphereOddDegree.Sphere (k + 1) => w (proj u.val)) :=
        hw.comp_continuous hproj hrange
      let slope (u : SphereOddDegree.Sphere (k + 1)) (i : Fin (m + 2)) : ℝ :=
        c (proj u.val) i * inner ℝ (w (proj u.val) i) u.val
      have hslope (i : Fin (m + 2)) : Continuous (fun u => slope u i) :=
        ((continuous_apply i).comp hcS).mul
          (((continuous_apply i).comp hwS).inner continuous_subtype_val)
      let gFun (u : SphereOddDegree.Sphere (k + 1)) : E (k + 1) :=
        WithLp.toLp 2 fun j : Fin (k + 1) =>
          if hj : j.val < m + 1 then
            slope u ⟨j.val + 1, by omega⟩ - slope u 0
          else 0
      have hg : Continuous gFun := by
        refine (PiLp.continuous_toLp 2 _).comp ?_
        refine continuous_pi fun j => ?_
        by_cases hj : j.val < m + 1
        · simp only [hj, ↓reduceDIte]
          exact (hslope ⟨j.val + 1, by omega⟩).sub (hslope 0)
        · simp only [hj, ↓reduceDIte]
          exact continuous_const
      obtain ⟨u, hu⟩ := SphereOddDegree.borsuk_ulam (n := k) ⟨gFun, hg⟩
      have hodd : gFun (-u) = -gFun u := by
        ext j
        change (if hj : j.val < m + 1 then
          slope (-u) ⟨j.val + 1, by omega⟩ - slope (-u) 0 else 0) =
          -(if hj : j.val < m + 1 then
            slope u ⟨j.val + 1, by omega⟩ - slope u 0 else 0)
        by_cases hj : j.val < m + 1
        · simp only [hj, ↓reduceDIte, slope]
          have hneg : (-u).val = -u.val := rfl
          rw [hneg, proj_neg, inner_neg_right, inner_neg_right]
          ring
        · simp [hj]
      have hzero : gFun u = 0 := by
        have h2 : (2 : ℝ) • gFun u = 0 := by
          rw [two_smul]
          exact eq_neg_iff_add_eq_zero.mp (hu.trans hodd)
        exact (smul_eq_zero.mp h2).resolve_left (by norm_num)
      have hall : ∀ i : Fin (m + 2), slope u i = slope u 0 := by
        intro i
        cases i using Fin.cases with
        | zero => rfl
        | succ r =>
          have hj : r.val < m + 1 := r.isLt
          have hcoord := congrArg (fun v : E (k + 1) => v ⟨r.val, by omega⟩) hzero
          change (if h' : r.val < m + 1 then
            slope u ⟨r.val + 1, by omega⟩ - slope u 0 else 0) = 0 at hcoord
          rw [dif_pos hj] at hcoord
          exact sub_eq_zero.mp hcoord
      refine ⟨u.val, norm_eq_of_mem_sphere u, ?_⟩
      rcases le_total 0 (slope u 0) with hs | hs
      · exact Or.inl fun i => by change 0 ≤ slope u i; rw [hall i]; exact hs
      · exact Or.inr fun i => by change slope u i ≤ 0; rw [hall i]; exact hs

/-- **Corollary 6 (lower bound).** Any continuous generator of a width-`h ≤ n` single-hidden-layer
network with a nondecreasing activation `σ` and biases incurs uniform error at least `1 / 2`
against `|⟨u, x⟩|` on the closed unit ball. Continuity is needed only for `c` and `w`. -/
theorem monotone_width_lower {n h : ℕ} (hn : 1 ≤ n) (hh : h ≤ n)
    {σ : ℝ → ℝ} (hσ : Monotone σ)
    (b : (E n →L[ℝ] E n) → ℝ)
    (c : (E n →L[ℝ] E n) → Fin h → ℝ)
    (w : (E n →L[ℝ] E n) → Fin h → E n)
    (a : (E n →L[ℝ] E n) → Fin h → ℝ)
    (hc : ContinuousOn c (projSet n))
    (hw : ContinuousOn w (projSet n))
    {e : ℝ}
    (hfit : ∀ u : E n, ‖u‖ = 1 → ∀ x : E n, ‖x‖ ≤ 1 →
      |net σ (b (proj u)) (c (proj u)) (w (proj u)) (a (proj u)) x - (|inner ℝ u x|)| ≤ e) :
    1 / 2 ≤ e := by
  obtain ⟨u, hu, hsign⟩ := exists_same_sign_slopes hn hh hc hw
  let φ (t : ℝ) : ℝ := net σ (b (proj u)) (c (proj u)) (w (proj u)) (a (proj u)) (t • u)
  have hφ_eq (t : ℝ) :
      φ t = b (proj u) + ∑ i : Fin h,
        c (proj u) i * σ (t * inner ℝ (w (proj u) i) u + a (proj u) i) := by
    simp only [φ, net, real_inner_smul_right]
  have h0 : |φ 0 - 0| ≤ e := by
    simpa [φ, inner_zero_right] using hfit u hu 0 (by simp)
  have h1 : |φ 1 - 1| ≤ e := by
    simpa [φ, real_inner_self_eq_norm_sq, hu] using hfit u hu u hu.le
  have hm1 : |φ (-1) - 1| ≤ e := by
    have hnu : ‖-u‖ ≤ 1 := by rw [norm_neg]; exact hu.le
    simpa [φ, inner_neg_right, real_inner_self_eq_norm_sq, hu] using hfit u hu (-u) hnu
  rcases hsign with hpos | hneg
  · have hmono : Monotone φ := by
      intro t₁ t₂ ht
      rw [hφ_eq t₁, hφ_eq t₂]
      exact add_le_add le_rfl (Finset.sum_le_sum fun i _ => monotone_scaled_comp hσ (hpos i) ht)
    have hle : φ (-1) ≤ φ 0 := hmono (by norm_num)
    linarith [(abs_le.mp h0).2, (abs_le.mp hm1).1]
  · have hanti : Antitone φ := by
      intro t₁ t₂ ht
      rw [hφ_eq t₁, hφ_eq t₂]
      exact add_le_add le_rfl (Finset.sum_le_sum fun i _ => antitone_scaled_comp hσ (hneg i) ht)
    have hle : φ 1 ≤ φ 0 := hanti (by norm_num)
    linarith [(abs_le.mp h0).2, (abs_le.mp h1).1]

/-- The constant `1 / 2` network attains uniform error `1 / 2` for `|⟨u, x⟩|` on the unit ball. -/
theorem monotone_width_const_half {n h : ℕ} (σ : ℝ → ℝ) :
    ∃ (b : (E n →L[ℝ] E n) → ℝ)
      (c : (E n →L[ℝ] E n) → Fin h → ℝ)
      (w : (E n →L[ℝ] E n) → Fin h → E n)
      (a : (E n →L[ℝ] E n) → Fin h → ℝ),
      ContinuousOn b (projSet n) ∧ ContinuousOn c (projSet n) ∧
      ContinuousOn w (projSet n) ∧ ContinuousOn a (projSet n) ∧
      ∀ u : E n, ‖u‖ = 1 → ∀ x : E n, ‖x‖ ≤ 1 →
        |net σ (b (proj u)) (c (proj u)) (w (proj u)) (a (proj u)) x - (|inner ℝ u x|)| ≤ 1 / 2 := by
  refine ⟨fun _ => 1 / 2, fun _ _ => 0, fun _ _ => 0, fun _ _ => 0,
    continuousOn_const, continuousOn_const, continuousOn_const, continuousOn_const, ?_⟩
  intro u hu x hx
  simp only [net, zero_mul, Finset.sum_const_zero, add_zero]
  have hle : |inner ℝ u x| ≤ 1 := by
    calc
      |inner ℝ u x| ≤ ‖u‖ * ‖x‖ := abs_real_inner_le_norm u x
      _ ≤ 1 * 1 := by rw [hu]; exact mul_le_mul_of_nonneg_left hx zero_le_one
      _ = 1 := one_mul 1
  rw [abs_le]
  constructor <;> linarith [abs_nonneg (inner ℝ u x)]

/-! ## Corollary 6 upper bound: exact ReLU realization with `h ≥ n + 1` units -/

private def reluDir {n h : ℕ} (P : E n →L[ℝ] E n) (i : Fin h) : E n :=
  if hi : i.val < n then P (EuclideanSpace.single ⟨i.val, hi⟩ 1)
  else if i.val = n then -∑ j : Fin n, P (EuclideanSpace.single j 1)
  else 0

private def reluCoeff {n h : ℕ} (u : E n) (i : Fin h) : ℝ :=
  if hi : i.val < n then u ⟨i.val, hi⟩
  else if i.val = n then -∑ j : Fin n, u j
  else 0

private def reluNormSum {n h : ℕ} (P : E n →L[ℝ] E n) : ℝ :=
  ∑ i : Fin h, ‖reluDir (h := h) P i‖

private lemma continuous_reluDir {n h : ℕ} :
    Continuous (reluDir (n := n) (h := h)) := by
  refine continuous_pi fun i => ?_
  unfold reluDir
  split_ifs
  · exact continuous_id.clm_apply continuous_const
  · exact (continuous_finset_sum _ fun _ _ => continuous_id.clm_apply continuous_const).neg
  · exact continuous_const

private lemma continuous_reluNormSum {n h : ℕ} :
    Continuous (reluNormSum (n := n) (h := h)) :=
  continuous_finset_sum _ fun i _ => ((continuous_apply i).comp continuous_reluDir).norm

private lemma reluDir_proj {n h : ℕ} (u : E n) (i : Fin h) :
    reluDir (h := h) (proj u) i = reluCoeff (h := h) u i • u := by
  have hsingle (j : Fin n) : proj u (EuclideanSpace.single j 1) = u j • u := by
    simp [proj, rankOne_apply, EuclideanSpace.inner_single_right]
  unfold reluDir reluCoeff
  split_ifs with h1 h2
  · exact hsingle ⟨i.val, h1⟩
  · simp_rw [hsingle, ← Finset.sum_smul, neg_smul]
  · simp

private lemma sum_reluCoeff {n h : ℕ} (hh : n + 1 ≤ h) (u : E n) :
    ∑ i : Fin h, reluCoeff (h := h) u i = 0 := by
  let S₁ : Finset (Fin h) := Finset.univ.filter fun i : Fin h => i.val < n
  let i₀ : Fin h := ⟨n, by omega⟩
  have hsub : ∀ i : Fin h, i ∉ insert i₀ S₁ → reluCoeff (h := h) u i = 0 := by
    intro i hi
    have hne : i.val ≠ n := fun hval => hi (by rw [show i = i₀ from Fin.ext hval]; exact Finset.mem_insert_self _ _)
    have hlt : ¬ i.val < n := fun hval => hi (Finset.mem_insert_of_mem (Finset.mem_filter.mpr ⟨Finset.mem_univ _, hval⟩))
    simp [reluCoeff, hlt, hne]
  rw [← Finset.sum_subset (Finset.subset_univ (insert i₀ S₁)) (fun i _ hi => hsub i hi)]
  have hnotmem : i₀ ∉ S₁ := by simp [S₁, i₀]
  rw [Finset.sum_insert hnotmem]
  have hi₀ : reluCoeff (h := h) u i₀ = -∑ j : Fin n, u j := by simp [reluCoeff, i₀]
  have hS₁ : ∑ i ∈ S₁, reluCoeff (h := h) u i = ∑ j : Fin n, u j := by
    refine Finset.sum_bij (fun (i : Fin h) (hi : i ∈ S₁) =>
        (⟨i.val, (Finset.mem_filter.mp hi).2⟩ : Fin n)) ?_ ?_ ?_ ?_
    · intro _ _; exact Finset.mem_univ _
    · intro a ha b hb hab
      exact Fin.ext (by simpa using congrArg Fin.val hab)
    · intro j _
      refine ⟨⟨j.val, by omega⟩, Finset.mem_filter.mpr ⟨Finset.mem_univ _, j.isLt⟩, rfl⟩
    · intro i hi
      simp [reluCoeff, (Finset.mem_filter.mp hi).2]
  rw [hi₀, hS₁, neg_add_cancel]

private lemma reluNormSum_proj {n h : ℕ} {u : E n} (hu : ‖u‖ = 1) :
    reluNormSum (h := h) (proj u) = ∑ i : Fin h, |reluCoeff (h := h) u i| := by
  unfold reluNormSum
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [reluDir_proj, norm_smul, Real.norm_eq_abs, hu, mul_one]

private lemma one_le_reluNormSum {n h : ℕ} (hh : n + 1 ≤ h) {u : E n} (hu : ‖u‖ = 1) :
    1 ≤ reluNormSum (h := h) (proj u) := by
  rw [reluNormSum_proj hu]
  have hsq : (1 : ℝ) = ∑ j : Fin n, |u j| ^ 2 := by
    have hnorm := EuclideanSpace.norm_sq_eq u
    rw [hu, one_pow] at hnorm
    simpa only [Real.norm_eq_abs] using hnorm
  have hle_sum : ∑ j : Fin n, |u j| ^ 2 ≤ ∑ j : Fin n, |u j| := by
    refine Finset.sum_le_sum fun j _ => ?_
    have hj : |u j| ≤ 1 := by
      simpa only [Real.norm_eq_abs, hu] using PiLp.norm_apply_le u j
    nlinarith [abs_nonneg (u j)]
  let emb : Fin n ↪ Fin h := ⟨fun j => ⟨j.val, by omega⟩, fun a b hab => Fin.ext (by simpa using hab)⟩
  have hmap : ∑ j : Fin n, |u j| = ∑ i ∈ Finset.univ.map emb, |reluCoeff (h := h) u i| := by
    rw [Finset.sum_map]
    refine Finset.sum_congr rfl fun j _ => ?_
    simp [emb, reluCoeff, j.isLt]
  have hsub : ∑ i ∈ Finset.univ.map emb, |reluCoeff (h := h) u i| ≤
      ∑ i : Fin h, |reluCoeff (h := h) u i| :=
    Finset.sum_le_univ_sum_of_nonneg fun i => abs_nonneg _
  linarith

private lemma relu_eq_half_add_abs (t : ℝ) : relu t = (t + |t|) / 2 := by
  unfold relu
  rcases le_total 0 t with ht | ht
  · rw [max_eq_left ht, abs_of_nonneg ht]; ring
  · rw [max_eq_right ht, abs_of_nonpos ht]; ring

private lemma relu_sum_exact {n h : ℕ} (hh : n + 1 ≤ h) {u : E n} (hu : ‖u‖ = 1) (x : E n) :
    net relu 0 (fun _ => 2 / max (reluNormSum (h := h) (proj u)) 1)
      (reluDir (h := h) (proj u)) (fun _ => 0) x = |inner ℝ u x| := by
  have hS1 : 1 ≤ reluNormSum (h := h) (proj u) := one_le_reluNormSum hh hu
  have hSpos : 0 < reluNormSum (h := h) (proj u) := lt_of_lt_of_le zero_lt_one hS1
  rw [max_eq_left hS1]
  simp only [net, zero_add, add_zero, ← Finset.mul_sum]
  have hsum : ∑ i : Fin h, relu (inner ℝ (reluDir (h := h) (proj u) i) x) =
      reluNormSum (h := h) (proj u) * |inner ℝ u x| / 2 := by
    calc
      ∑ i : Fin h, relu (inner ℝ (reluDir (h := h) (proj u) i) x)
          = ∑ i : Fin h, (reluCoeff (h := h) u i * inner ℝ u x +
              |reluCoeff (h := h) u i * inner ℝ u x|) / 2 := by
            refine Finset.sum_congr rfl fun i _ => ?_
            rw [reluDir_proj, real_inner_smul_left, relu_eq_half_add_abs]
      _ = ((∑ i : Fin h, reluCoeff (h := h) u i) * inner ℝ u x +
            (∑ i : Fin h, |reluCoeff (h := h) u i|) * |inner ℝ u x|) / 2 := by
            simp_rw [abs_mul, ← Finset.sum_div, Finset.sum_add_distrib, ← Finset.sum_mul]
      _ = reluNormSum (h := h) (proj u) * |inner ℝ u x| / 2 := by
            rw [sum_reluCoeff hh u, zero_mul, zero_add, ← reluNormSum_proj hu]
  rw [hsum]
  field_simp [hSpos.ne']

/-- **Corollary 6 (upper bound).** For `h ≥ n + 1`, ReLU admits a globally continuous
parameter map on `projSet n` realizing `|⟨u, x⟩|` with zero error for every unit `u`
and every `x ∈ ℝⁿ`. -/
theorem relu_width_exact {n h : ℕ} (hh : n + 1 ≤ h) :
    ∃ (b : (E n →L[ℝ] E n) → ℝ)
      (c : (E n →L[ℝ] E n) → Fin h → ℝ)
      (w : (E n →L[ℝ] E n) → Fin h → E n)
      (a : (E n →L[ℝ] E n) → Fin h → ℝ),
      ContinuousOn b (projSet n) ∧ ContinuousOn c (projSet n) ∧
      ContinuousOn w (projSet n) ∧ ContinuousOn a (projSet n) ∧
      ∀ u : E n, ‖u‖ = 1 → ∀ x : E n,
        net relu (b (proj u)) (c (proj u)) (w (proj u)) (a (proj u)) x = |inner ℝ u x| := by
  let cMap : (E n →L[ℝ] E n) → Fin h → ℝ :=
    fun P _ => 2 / max (reluNormSum (h := h) P) 1
  have hcCont : Continuous cMap := by
    refine continuous_pi fun _ => continuous_const.div
      (continuous_reluNormSum.max continuous_const) fun P =>
      (lt_of_lt_of_le zero_lt_one (le_max_right _ _)).ne'
  refine ⟨fun _ => 0, cMap, reluDir (h := h), fun _ _ => 0,
    continuousOn_const, hcCont.continuousOn, continuous_reluDir.continuousOn, continuousOn_const, ?_⟩
  intro u hu x
  exact relu_sum_exact hh hu x

/-! ## Section 8.3 Transformer FFN block lower bound for arbitrary activations -/

private lemma exists_ffn_killed {n h : ℕ} (hn : 1 ≤ n) (hh : h < n)
    {W : (E n →L[ℝ] E n) → (E n →L[ℝ] E h)} (hW : ContinuousOn W (projSet n)) :
    ∃ u : E n, ‖u‖ = 1 ∧ W (proj u) u = 0 := by
  match n with
  | 0 => omega
  | 1 =>
    have hh0 : h = 0 := by omega
    subst hh0
    obtain ⟨u, hu⟩ := unit_exists (show 0 < 1 by decide)
    exact ⟨u, hu, Subsingleton.elim _ _⟩
  | k + 2 =>
    let H : Decoder (k + 2) h := fun p => W p.1
    have hH : ContinuousOn H (panels (k + 2)) :=
      hW.comp continuous_fst.continuousOn fun p hp => by
        obtain ⟨u, hu, he⟩ := hp.1
        exact ⟨u, hu, he.symm⟩
    exact killed_direction hh hH

/-- **Section 8.3 (Transformer FFN lower bound).** For ANY coordinatewise activation `σ`
(not necessarily monotone or continuous), any position-wise FFN block with an affine skip
and `h < n` hidden units whose input projection `W` varies continuously on `projSet n`
incurs uniform error at least `1 / 2` against `|⟨u, x⟩|` on the closed unit ball. -/
theorem ffn_width_lower {n h : ℕ} (hn : 1 ≤ n) (hh : h < n)
    (σ : ℝ → ℝ)
    (A : (E n →L[ℝ] E n) → (E n →L[ℝ] ℝ))
    (b : (E n →L[ℝ] E n) → ℝ)
    (C : (E n →L[ℝ] E n) → Fin h → ℝ)
    (W : (E n →L[ℝ] E n) → (E n →L[ℝ] E h))
    (a : (E n →L[ℝ] E n) → Fin h → ℝ)
    (hW : ContinuousOn W (projSet n))
    {e : ℝ}
    (hfit : ∀ u : E n, ‖u‖ = 1 → ∀ x : E n, ‖x‖ ≤ 1 →
      |ffn σ (A (proj u)) (b (proj u)) (C (proj u)) (W (proj u)) (a (proj u)) x - (|inner ℝ u x|)| ≤ e) :
    1 / 2 ≤ e := by
  obtain ⟨u, hu, hz⟩ := exists_ffn_killed hn hh hW
  let F (x : E n) : ℝ :=
    ffn σ (A (proj u)) (b (proj u)) (C (proj u)) (W (proj u)) (a (proj u)) x
  have hzneg : W (proj u) (-u) = 0 := by rw [map_neg, hz, neg_zero]
  have hz0 : W (proj u) 0 = 0 := map_zero _
  have hmid : F u + F (-u) = 2 * F 0 := by
    simp only [F, ffn, hz, hzneg, hz0, map_neg, map_zero]
    ring
  have h0 : |F 0 - 0| ≤ e := by
    simpa [F, inner_zero_right] using hfit u hu 0 (by simp)
  have h1 : |F u - 1| ≤ e := by
    simpa [F, real_inner_self_eq_norm_sq, hu] using hfit u hu u hu.le
  have hm1 : |F (-u) - 1| ≤ e := by
    have hnu : ‖-u‖ ≤ 1 := by rw [norm_neg]; exact hu.le
    simpa [F, inner_neg_right, real_inner_self_eq_norm_sq, hu] using hfit u hu (-u) hnu
  linarith [(abs_le.mp h0).2, (abs_le.mp h1).1, (abs_le.mp hm1).1]

/-! ## Section 8.3 exact Gaussian GELU upper bound with `h ≥ n + 1` units -/

private lemma gaussian_tail_le {s : ℝ} (hs : 0 ≤ s) :
    (gaussianReal 0 1).real (Ici s) ≤ Real.exp (-(s ^ 2) / 2) := by
  let μ := gaussianReal 0 1
  have hmgf : mgf id μ s = Real.exp (s ^ 2 / 2) := by
    simpa using congrFun (mgf_id_gaussianReal (μ := 0) (v := 1)) s
  have hint : Integrable (fun x : ℝ => Real.exp (s * id x)) μ :=
    integrable_exp_mul_gaussianReal s
  have hch : μ.real {x : ℝ | s ≤ x} ≤ Real.exp (-s * s) * mgf id μ s :=
    measure_ge_le_exp_mul_mgf (μ := μ) (X := id) (t := s) s hs hint
  rw [hmgf, ← Real.exp_add] at hch
  have hexp : -s * s + s ^ 2 / 2 = -(s ^ 2) / 2 := by ring
  rw [hexp] at hch
  exact hch

private lemma mul_exp_neg_sq_div_two_le_one (s : ℝ) :
    s * Real.exp (-(s ^ 2) / 2) ≤ 1 := by
  have hle : s ≤ Real.exp (s ^ 2 / 2) := by
    have hexp := Real.add_one_le_exp (s ^ 2 / 2)
    nlinarith [sq_nonneg (s - 1)]
  calc
    s * Real.exp (-(s ^ 2) / 2) ≤ Real.exp (s ^ 2 / 2) * Real.exp (-(s ^ 2) / 2) :=
      mul_le_mul_of_nonneg_right hle (Real.exp_pos _).le
    _ = 1 := by
      rw [← Real.exp_add]
      have h0 : s ^ 2 / 2 + -(s ^ 2) / 2 = 0 := by ring
      rw [h0, Real.exp_zero]

/-- Uniform pointwise distance between exact Gaussian GELU and ReLU is at most `1`. -/
theorem gelu_relu_bound (t : ℝ) : |gelu t - relu t| ≤ 1 := by
  let μ := gaussianReal 0 1
  rcases le_total 0 t with ht | ht
  · have hpart : μ.real (Iic t) + μ.real (Ioi t) = 1 := by
      have h := measureReal_add_measureReal_compl (μ := μ) (s := Iic t) measurableSet_Iic
      rw [compl_Iic, probReal_univ] at h
      exact h
    have htail : 1 - cdf μ t ≤ Real.exp (-(t ^ 2) / 2) := by
      rw [cdf_eq_real]
      have hsub : μ.real (Ioi t) ≤ μ.real (Ici t) :=
        measureReal_mono Ioi_subset_Ici_self
      linarith [gaussian_tail_le ht]
    have hdiff : gelu t - relu t = -(t * (1 - cdf μ t)) := by
      simp only [gelu, relu, max_eq_left ht]
      ring
    rw [hdiff, abs_neg, abs_of_nonneg (mul_nonneg ht (sub_nonneg.mpr (cdf_le_one μ t)))]
    exact (mul_le_mul_of_nonneg_left htail ht).trans (mul_exp_neg_sq_div_two_le_one t)
  · let s := -t
    have hs : 0 ≤ s := neg_nonneg.mpr ht
    have hmap : μ.map (fun x : ℝ => -x) = μ := by
      simpa [μ] using gaussianReal_map_neg (μ := 0) (v := 1)
    have hsym : μ (Iic (-s)) = μ (Ici s) := by
      calc
        μ (Iic (-s)) = (μ.map (fun x : ℝ => -x)) (Iic (-s)) := by rw [hmap]
        _ = μ (Ici s) := by
          rw [Measure.map_apply measurable_neg measurableSet_Iic]
          congr 1
          ext x
          simp
    have hcdf : cdf μ t ≤ Real.exp (-(s ^ 2) / 2) := by
      rw [cdf_eq_real, show t = -s by simp [s], measureReal_def, hsym, ← measureReal_def]
      exact gaussian_tail_le hs
    have hdiff : gelu t - relu t = -(s * cdf μ t) := by
      simp only [gelu, relu, max_eq_right ht, s]
      ring
    rw [hdiff, abs_neg, abs_of_nonneg (mul_nonneg hs (cdf_nonneg μ t))]
    exact (mul_le_mul_of_nonneg_left hcdf hs).trans (mul_exp_neg_sq_div_two_le_one s)

/-- Rescaled exact Gaussian GELU approximates ReLU uniformly on `ℝ` with error at most `1 / c`. -/
theorem gelu_scaled_approx {c : ℝ} (hc : 0 < c) (t : ℝ) :
    |gelu (c * t) / c - relu t| ≤ 1 / c := by
  have hhom : relu (c * t) = c * relu t := by
    simp only [relu]
    simpa [mul_zero] using (mul_max_of_nonneg t 0 hc.le).symm
  have hrewrite : gelu (c * t) / c - relu t = (gelu (c * t) - relu (c * t)) / c := by
    rw [hhom]
    field_simp [hc.ne']
  rw [hrewrite, abs_div, abs_of_pos hc]
  exact div_le_div_of_nonneg_right (gelu_relu_bound (c * t)) hc.le

/-- **Section 8.3 (exact Gaussian GELU upper bound).** For `h ≥ n + 1` and every `ε > 0`,
exact Gaussian GELU admits a globally continuous parameter map on `projSet n` approximating
`|⟨u, x⟩|` uniformly to within `ε` for every unit `u` and every `x ∈ ℝⁿ`. -/
theorem gelu_width_approx {n h : ℕ} (hh : n + 1 ≤ h) {ε : ℝ} (hε : 0 < ε) :
    ∃ (b : (E n →L[ℝ] E n) → ℝ)
      (c : (E n →L[ℝ] E n) → Fin h → ℝ)
      (w : (E n →L[ℝ] E n) → Fin h → E n)
      (a : (E n →L[ℝ] E n) → Fin h → ℝ),
      ContinuousOn b (projSet n) ∧ ContinuousOn c (projSet n) ∧
      ContinuousOn w (projSet n) ∧ ContinuousOn a (projSet n) ∧
      ∀ u : E n, ‖u‖ = 1 → ∀ x : E n,
        |net gelu (b (proj u)) (c (proj u)) (w (proj u)) (a (proj u)) x - (|inner ℝ u x|)| ≤ ε := by
  have hh_pos : (0 : ℝ) < (h : ℝ) := by exact_mod_cast (show 0 < h by omega)
  let scale : ℝ := (2 * (h : ℝ)) / ε
  have hscale : 0 < scale := by positivity
  let cMap : (E n →L[ℝ] E n) → Fin h → ℝ :=
    fun P _ => (2 / max (reluNormSum (h := h) P) 1) / scale
  let wMap : (E n →L[ℝ] E n) → Fin h → E n :=
    fun P i => scale • reluDir (h := h) P i
  have hcCont : Continuous cMap := by
    refine continuous_pi fun _ =>
      (continuous_const.div (continuous_reluNormSum.max continuous_const) fun P =>
        (lt_of_lt_of_le zero_lt_one (le_max_right _ _)).ne').div_const scale
  have hwCont : Continuous wMap := by
    refine continuous_pi fun i => continuous_const.smul ((continuous_apply i).comp continuous_reluDir)
  refine ⟨fun _ => 0, cMap, wMap, fun _ _ => 0,
    continuousOn_const, hcCont.continuousOn, hwCont.continuousOn, continuousOn_const, ?_⟩
  intro u hu x
  have hS1 : 1 ≤ reluNormSum (h := h) (proj u) := one_le_reluNormSum hh hu
  let coeff : ℝ := 2 / max (reluNormSum (h := h) (proj u)) 1
  have hcoeff_nonneg : 0 ≤ coeff := by
    dsimp only [coeff]
    positivity
  have hcoeff_le : coeff ≤ 2 := by
    dsimp only [coeff]
    rw [max_eq_left hS1]
    exact div_le_self zero_le_two hS1
  have hexact := relu_sum_exact hh hu x
  rw [← hexact]
  simp only [net, cMap, wMap, zero_add, add_zero]
  rw [← Finset.sum_sub_distrib]
  have hterm (i : Fin h) :
      coeff / scale * gelu (inner ℝ (scale • reluDir (h := h) (proj u) i) x) -
        coeff * relu (inner ℝ (reluDir (h := h) (proj u) i) x) =
      coeff * (gelu (scale * inner ℝ (reluDir (h := h) (proj u) i) x) / scale -
        relu (inner ℝ (reluDir (h := h) (proj u) i) x)) := by
    rw [real_inner_smul_left]
    ring
  calc
    |∑ i : Fin h,
        (coeff / scale * gelu (inner ℝ (scale • reluDir (h := h) (proj u) i) x) -
          coeff * relu (inner ℝ (reluDir (h := h) (proj u) i) x))|
        ≤ ∑ i : Fin h,
            |coeff / scale * gelu (inner ℝ (scale • reluDir (h := h) (proj u) i) x) -
              coeff * relu (inner ℝ (reluDir (h := h) (proj u) i) x)| :=
          Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ _i : Fin h, 2 * (1 / scale) := by
          refine Finset.sum_le_sum fun i _ => ?_
          rw [hterm i, abs_mul, abs_of_nonneg hcoeff_nonneg]
          exact mul_le_mul hcoeff_le (gelu_scaled_approx hscale _)
            (abs_nonneg _) zero_le_two
    _ = ε := by
          simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, scale]
          field_simp [hh_pos.ne', hε.ne']

#print axioms monotone_width_lower
#print axioms monotone_width_const_half
#print axioms relu_width_exact
#print axioms ffn_width_lower
#print axioms gelu_relu_bound
#print axioms gelu_scaled_approx
#print axioms gelu_width_approx

end Muat.ActivationWidth
