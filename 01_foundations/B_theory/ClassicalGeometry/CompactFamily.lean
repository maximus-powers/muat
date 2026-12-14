import ClassicalGeometry.FinitePanel
import ClassicalGeometry.DecoderTransfer
import Mathlib.Topology.ContinuousMap.Compact

namespace Muat.ClassicalGeometry

open Set
open scoped BigOperators

noncomputable section

/-- A finite dictionary with a writable linear output head. -/
def basisHead {E : Type*} [AddCommMonoid E] [Module ℝ E]
    {ι : Type*} [Fintype ι] (b : ι → E) (w : ι → ℝ) : E :=
  ∑ i, w i • b i

/-- Density of the finite linear span, written in coefficient form. -/
private def DenseBasisHeads {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] (B : Set E) : Prop :=
  ∀ t : E, ∀ e > (0 : ℝ), ∃ n : ℕ, ∃ b : Fin n → B, ∃ a : Fin n → ℝ,
    dist (basisHead (fun i => (b i : E)) a) t < e

private theorem finite_heads_of_dense_span {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {B : Set E} (dense : Dense (Submodule.span ℝ B : Set E)) : DenseBasisHeads B := by
  classical
  intro t e he
  obtain ⟨y, hy, hclose⟩ := dense.exists_dist_lt t he
  obtain ⟨a, ha⟩ := (Finsupp.mem_span_iff_linearCombination ℝ B y).mp hy
  let equiv := Fintype.equivFin ↥a.support
  let b (i : Fin (Fintype.card ↥a.support)) : B := (equiv.symm i).val
  refine ⟨_, b, fun i => a (b i), ?_⟩
  have expansion : basisHead (fun i => (b i : E)) (fun i => a (b i)) = y := by
    rw [← ha, Finsupp.linearCombination_apply, Finsupp.sum, ← Finset.sum_attach,
      Finset.attach_eq_univ]
    exact equiv.symm.sum_comp (fun i : a.support => a i.val • (i.val : E))
  rwa [expansion, dist_comm]

/-- Uniform coefficient errors propagate through a fixed linear head. -/
theorem basisHead_stable {E ι : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [Fintype ι] (b : ι → E) (u v : ι → ℝ) :
    dist (basisHead b u) (basisHead b v) ≤ dist u v * ∑ i, ‖b i‖ := by
  rw [dist_eq_norm, basisHead, basisHead, ← Finset.sum_sub_distrib, Finset.mul_sum]
  apply (norm_sum_le _ _).trans
  apply Finset.sum_le_sum
  intro i _
  rw [← sub_smul, norm_smul, ← dist_eq_norm]
  exact mul_le_mul_of_nonneg_right (dist_le_pi_dist u v i) (norm_nonneg _)

private def tent {Y : Type*} [PseudoMetricSpace Y] (r : ℝ) (a y : Y) : ℝ :=
  max 0 (r - dist y a)

private theorem tent_continuous {Y : Type*} [PseudoMetricSpace Y] (r : ℝ) (a : Y) :
    Continuous (tent r a) := by unfold tent; fun_prop

/-- A finite ball cover with normalized distance bumps. Positive coefficients
are supported where the corresponding observations lie strictly within radius r. -/
private theorem finite_tents {Y : Type*} [PseudoMetricSpace Y] [CompactSpace Y]
    (r : ℝ) (hr : 0 < r) :
    ∃ s : Finset Y, ∃ ψ : s → Y → ℝ,
      (∀ i, Continuous (ψ i)) ∧ (∀ i y, 0 ≤ ψ i y) ∧
      (∀ y, ∑ i, ψ i y = 1) ∧ (∀ i y, ψ i y ≠ 0 → dist y i < r) := by
  classical
  obtain ⟨s, hs⟩ := isCompact_univ.elim_finite_subcover (fun i : Y => Metric.ball i r)
    (fun _ => Metric.isOpen_ball) (by intro y _; exact mem_iUnion.mpr ⟨y, Metric.mem_ball_self hr⟩)
  have hit (y : Y) : ∃ i : s, dist y i < r := by
    obtain ⟨i, hi⟩ := mem_iUnion.mp (hs (mem_univ y))
    obtain ⟨his, h⟩ := mem_iUnion.mp hi
    exact ⟨⟨i, his⟩, h⟩
  let den (y : Y) := ∑ i : s, tent r i.val y
  have pos (y : Y) : 0 < den y := by
    obtain ⟨i, hi⟩ := hit y
    apply Finset.sum_pos' (fun j _ => le_max_left _ _) ⟨i, Finset.mem_univ _, ?_⟩
    exact lt_of_lt_of_le (sub_pos.mpr hi) (le_max_right ..)
  have hc : Continuous den := continuous_finset_sum _ (fun i _ => tent_continuous r i.val)
  refine ⟨s, fun i y => tent r i.val y / den y, ?_, ?_, ?_, ?_⟩
  · intro i; exact (tent_continuous r i.val).div hc (fun y => (pos y).ne')
  · intro i y; exact div_nonneg (le_max_left ..) (pos y).le
  · intro y; rw [← Finset.sum_div]; exact div_self (pos y).ne'
  · intro i y hi
    by_contra! h
    exact hi (by simp [tent, max_eq_left (sub_nonpos.mpr h)])

private theorem convex_head_error {E ι : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [Fintype ι] (a : ι → ℝ) (v : ι → E) (t : E) (e : ℝ)
    (ha : ∀ i, 0 ≤ a i) (h1 : ∑ i, a i = 1)
    (hnear : ∀ i, a i ≠ 0 → dist (v i) t ≤ e) :
    dist (∑ i, a i • v i) t ≤ e := by
  calc
    _ = ‖∑ i, a i • (v i - t)‖ := by
      rw [dist_eq_norm]
      simp_rw [smul_sub]
      rw [Finset.sum_sub_distrib, ← Finset.sum_smul, h1, one_smul]
    _ ≤ ∑ i, ‖a i • (v i - t)‖ := norm_sum_le _ _
    _ ≤ ∑ i, a i * e := by
      apply Finset.sum_le_sum
      intro i _
      by_cases h : a i = 0
      · simp [h]
      · rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (ha i), ← dist_eq_norm]
        exact mul_le_mul_of_nonneg_left (hnear i h) (ha i)
    _ = _ := by rw [← Finset.sum_mul, h1, one_mul]

/-- Tensor the partitions on readings and requests. Each pair of centers
contributes one local dictionary to the common finite receiver. -/
theorem blend_finite_heads {J Y Q E : Type*} [PseudoMetricSpace Y] [CompactSpace Y]
    [PseudoMetricSpace Q] [CompactSpace Q]
    [NormedAddCommGroup E] [NormedSpace ℝ E] {B : Set E} (dense : Dense (Submodule.span ℝ B : Set E))
    (read : J → Y × Q) (onto : Function.Surjective read) (T : J → E)
    {r e : ℝ} (hr : 0 < r) (he : 0 < e)
    (near : ∀ a b, dist (read a) (read b) < r → dist (T a) (T b) ≤ e) :
    ∃ M : ℕ, ∃ basis : Fin M → B, ∃ Φ : Y × Q → Fin M → ℝ, Continuous Φ ∧
      ∀ j, dist (basisHead (fun i => (basis i : E)) (Φ (read j))) (T j) ≤ 2*e := by
  classical
  obtain ⟨s, ρ, hρ, ρnonneg, ρsum, ρnear⟩ := finite_tents r hr (Y := Y)
  obtain ⟨t, κ, hκ, κnonneg, κsum, κnear⟩ := finite_tents r hr (Y := Q)
  let ψ (i : s × t) (z : Y × Q) := ρ i.1 z.1 * κ i.2 z.2
  have hψ (i : s × t) : Continuous (ψ i) :=
    ((hρ i.1).comp continuous_fst).mul ((hκ i.2).comp continuous_snd)
  have hn (i : s × t) (z : Y × Q) : 0 ≤ ψ i z := mul_nonneg (ρnonneg ..) (κnonneg ..)
  have h1 (z : Y × Q) : ∑ i, ψ i z = 1 := by
    simp only [Fintype.sum_prod_type, ψ, ← Finset.mul_sum, κsum, mul_one, ρsum]
  have hs (i : s × t) (z : Y × Q) (hi : ψ i z ≠ 0) :
      dist z (i.1.val, i.2.val) < r := by
    rw [Prod.dist_eq, max_lt_iff]
    exact ⟨ρnear _ _ (left_ne_zero_of_mul hi), κnear _ _ (right_ne_zero_of_mul hi)⟩
  choose center hcenter using (fun i : s × t => onto (i.1.val, i.2.val))
  choose n b a happ using (fun i : s × t => finite_heads_of_dense_span dense (T (center i)) e he)
  let Γ := (i : s × t) × Fin (n i)
  let equiv := Fintype.equivFin Γ
  let basis (k : Fin (Fintype.card Γ)) := b (equiv.symm k).1 (equiv.symm k).2
  let Φ (y : Y × Q) (k : Fin (Fintype.card Γ)) :=
    ψ (equiv.symm k).1 y * a (equiv.symm k).1 (equiv.symm k).2
  refine ⟨_, basis, Φ, continuous_pi (fun k => (hψ _).mul continuous_const), ?_⟩
  intro j
  let v (i : s × t) := basisHead (fun k => (b i k : E)) (a i)
  have blend : basisHead (fun i => (basis i : E)) (Φ (read j)) = ∑ i, ψ i (read j) • v i := by
    unfold basisHead Φ basis
    rw [equiv.symm.sum_comp (fun ij : Γ => (ψ ij.1 (read j) * a ij.1 ij.2) • (b ij.1 ij.2 : E))]
    rw [← Finset.univ_sigma_univ, Finset.sum_sigma]
    simp [v, basisHead, Finset.smul_sum, mul_smul]
  rw [blend]
  apply convex_head_error _ _ _ _ (fun i => hn i _) (h1 _)
  intro i hi
  have hd := hs i (read j) hi
  rw [← hcenter i, dist_comm] at hd
  exact (dist_triangle _ (T (center i)) _).trans (by linarith [happ i, near (center i) j hd])

/-- External evaluations indexed by a finite panel. -/
def panelReading {K : Type*} [TopologicalSpace K] (P : Finset K) (f : C(K, ℝ)) : P → ℝ :=
  fun p => f p

/-- All attainable observations of a subject family. -/
abbrev PanelImage {K : Type*} [TopologicalSpace K] (F : Set C(K, ℝ)) (P : Finset K) :=
  ↥(panelReading P '' F)

/-- Read the subject externally and pass the request through to the decoder. -/
def panelRequest {K Q : Type*} [TopologicalSpace K] (F : Set C(K, ℝ)) (P : Finset K)
    (j : F × Q) : PanelImage F P × Q :=
  (⟨panelReading P j.1, ⟨j.1, j.1.property, rfl⟩⟩, j.2)

/-- Every compact family of continuous functions admits finite-panel synthesis for
every continuous target operator. The finite receiver dictionary and its continuous
weight map are chosen before the uniformly dense decoder class. -/
theorem general_compact_muat {K Q : Type*} [MetricSpace K] [CompactSpace K] [Nonempty K]
    [MetricSpace Q] [CompactSpace Q] (F : Set C(K, ℝ)) (hF : IsCompact F)
    (T : F × Q → C(K, ℝ)) (hT : Continuous T) (B : Set C(K, ℝ))
    (dense : Dense (Submodule.span ℝ B : Set C(K, ℝ)))
    {ε : ℝ} (hε : 0 < ε) :
    ∃ P : Finset K, ∃ M : ℕ, ∃ b : Fin M → B, ∃ Φ : PanelImage F P × Q → Fin M → ℝ,
      Continuous Φ ∧
      (∀ j, dist (basisHead (fun i => (b i : C(K, ℝ))) (Φ (panelRequest F P j))) (T j) ≤ ε/2) ∧
      ∀ D : Set (PanelImage F P × Q → Fin M → ℝ), UniformDecoderDense D → ∃ H ∈ D,
        (⨆ jx : (F × Q) × K, |(basisHead (fun i => (b i : C(K, ℝ)))
          (H (panelRequest F P jx.1))) jx.2 - T jx.1 jx.2|) < ε := by
  classical
  letI : CompactSpace F := isCompact_iff_compactSpace.mp hF
  have he : 0 < ε / 4 := by positivity
  obtain ⟨η, hη, hmod⟩ := Metric.uniformContinuous_iff.mp
    (CompactSpace.uniformContinuous_of_continuous hT) (ε / 4) he
  obtain ⟨P, δ, hδ, hp⟩ := compact_family_finite_panel F hF hη
  have hc : Continuous (panelReading P) :=
    continuous_pi fun p => ContinuousEvalConst.continuous_eval_const (p : K)
  letI : CompactSpace (PanelImage F P) := isCompact_iff_compactSpace.mp (hF.image hc)
  let read : F × Q → PanelImage F P × Q := panelRequest F P
  have onto : Function.Surjective read := by
    rintro ⟨⟨_, f, hf, rfl⟩, q⟩
    exact ⟨(⟨f, hf⟩, q), rfl⟩
  have near (a b : F × Q) (hd : dist (read a) (read b) < min η δ) : dist (T a) (T b) ≤ ε/4 := by
    apply (hmod ?_).le
    rw [Prod.dist_eq, max_lt_iff] at hd ⊢
    refine ⟨hp _ _ (fun p ph => ?_), hd.2.trans_le (min_le_left ..)⟩
    rw [← Real.dist_eq]
    exact (dist_le_pi_dist (panelReading P a.1) (panelReading P b.1) ⟨p, ph⟩).trans_lt
      (hd.1.trans_le (min_le_right ..))
  obtain ⟨M, b, Φ, hΦ, blend⟩ := blend_finite_heads dense read onto T (lt_min hη hδ) he near
  let basis := fun i => (b i : C(K, ℝ))
  have interp (j : F × Q) : dist (basisHead basis (Φ (read j))) (T j) ≤ ε/2 := by
    linarith only [blend j]
  refine ⟨P, M, b, Φ, hΦ, interp, ?_⟩
  intro D hdense
  let L := ∑ i, ‖basis i‖
  have hL : 0 ≤ L := Finset.sum_nonneg fun i _ => norm_nonneg _
  have hLp : 0 < L + 1 := by linarith
  obtain ⟨H, hH, close⟩ := hdense Φ hΦ _ (div_pos he hLp)
  refine ⟨H, hH, ?_⟩
  have bound (j : F × Q) (x : K) :
      |basisHead basis (H (read j)) x - T j x| ≤ 3 * ε / 4 := by
    have w := (lt_div_iff₀ hLp).mp (close (read j))
    have hs : dist (basisHead basis (H (read j))) (basisHead basis (Φ (read j))) ≤
        dist (H (read j)) (Φ (read j)) * L := basisHead_stable ..
    rw [← Real.dist_eq]
    apply (ContinuousMap.dist_apply_le_dist x).trans
    apply (dist_triangle _ (basisHead basis (Φ (read j))) _).trans
    nlinarith only [w, hs, interp j, dist_nonneg (x := H (read j)) (y := Φ (read j))]
  exact (Real.iSup_le (fun jx : (F × Q) × K => bound jx.1 jx.2) (by positivity)).trans_lt
    (by linarith)

end
end Muat.ClassicalGeometry
