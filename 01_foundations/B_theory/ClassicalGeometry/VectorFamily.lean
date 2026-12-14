import ClassicalGeometry.CompactFamily

namespace Muat.ClassicalGeometry

open Set
open scoped BigOperators

noncomputable section

/-- A spatial probe reads every output coordinate at the same input. -/
def vectorPanelReading {K : Type*} [TopologicalSpace K] {d : ℕ} (P : Finset K)
    (f : C(K, Fin d → ℝ)) : P → Fin d → ℝ := fun p => f p

abbrev VectorPanelImage {K : Type*} [TopologicalSpace K] {d : ℕ}
    (F : Set C(K, Fin d → ℝ)) (P : Finset K) := ↥(vectorPanelReading P '' F)

def vectorPanelRequest {K Q : Type*} [TopologicalSpace K] {d : ℕ}
    (F : Set C(K, Fin d → ℝ)) (P : Finset K) (j : F × Q) : VectorPanelImage F P × Q :=
  (⟨vectorPanelReading P j.1, ⟨j.1, j.1.property, rfl⟩⟩, j.2)

private def coordinate {K : Type*} [TopologicalSpace K] {d : ℕ}
    (f : C(K, Fin d → ℝ)) (i : Fin d) : C(K, ℝ) :=
  ⟨fun x => f x i, (continuous_apply i).comp f.continuous⟩

private theorem coordinate_dist {K : Type*} [MetricSpace K] [CompactSpace K] {d : ℕ}
    (f g : C(K, Fin d → ℝ)) (i : Fin d) : dist (coordinate f i) (coordinate g i) ≤ dist f g := by
  apply ContinuousMap.dist_le dist_nonneg |>.mpr
  intro x
  exact (dist_le_pi_dist (f x) (g x) i).trans (ContinuousMap.dist_apply_le_dist x)

/-- Concatenate the coordinate dictionaries and insert zeros outside each row's block. -/
private theorem common_bank {K Y : Type*} [TopologicalSpace K] [TopologicalSpace Y]
    {d : ℕ} {B : Set C(K, ℝ)} (n : Fin d → ℕ) (b : ∀ i, Fin (n i) → B)
    (a : ∀ i, Y → Fin (n i) → ℝ) (ha : ∀ i, Continuous (a i)) :
    ∃ M : ℕ, ∃ bank : Fin M → B, ∃ Φ : Y → Fin d → Fin M → ℝ, Continuous Φ ∧
      ∀ z i, basisHead (fun k => (bank k : C(K, ℝ))) (Φ z i) =
        basisHead (fun k => (b i k : C(K, ℝ))) (a i z) := by
  classical
  let Γ := (i : Fin d) × Fin (n i)
  let v := Fintype.equivFin Γ
  let bank (k : Fin (Fintype.card Γ)) := (b (v.symm k).1 (v.symm k).2)
  let row (z : Y) (i : Fin d) (j : Γ) := if j.1 = i then a j.1 z j.2 else 0
  refine ⟨_, bank, fun z i k => row z i (v.symm k), continuous_pi (fun i => continuous_pi
    (fun k => ?_)), ?_⟩
  · by_cases h : (v.symm k).1 = i
    · simpa [row, h] using (continuous_apply (v.symm k).2).comp (ha (v.symm k).1)
    · simpa [row, h] using (continuous_const : Continuous (fun _ : Y => (0 : ℝ)))
  · intro z i
    unfold basisHead bank
    rw [v.symm.sum_comp (fun j : Γ => row z i j • (b j.1 j.2 : C(K, ℝ)))]
    rw [← Finset.univ_sigma_univ, Finset.sum_sigma]
    rw [Finset.sum_eq_single i]
    · simp [row]
    · intro j _ h
      simp [row, h]
    · simp

/-- A compact vector-valued subject family needs one spatial panel. At each tolerance a
single scalar dictionary and a continuous matrix of coefficients serve all output channels.
Every uniformly dense matrix-decoder class then contains one decoder with strict joint error. -/
theorem vector_compact_muat {K Q : Type*} [MetricSpace K] [CompactSpace K] [Nonempty K]
    [MetricSpace Q] [CompactSpace Q] {d : ℕ}
    (F : Set C(K, Fin d → ℝ)) (hF : IsCompact F)
    (T : F × Q → C(K, Fin d → ℝ)) (hT : Continuous T) (B : Set C(K, ℝ))
    (dense : Dense (Submodule.span ℝ B : Set C(K, ℝ))) {ε : ℝ} (hε : 0 < ε) :
    ∃ P : Finset K, ∃ M : ℕ, ∃ b : Fin M → B,
    ∃ Φ : VectorPanelImage F P × Q → Fin d → Fin M → ℝ, Continuous Φ ∧
      (∀ j x i, |(basisHead (fun k => (b k : C(K, ℝ))) (Φ (vectorPanelRequest F P j) i)) x -
        T j x i| ≤ ε/2) ∧
      ∀ D : Set (VectorPanelImage F P × Q → Fin d → Fin M → ℝ), UniformDecoderDense D → ∃ H ∈ D,
        (⨆ t : ((F × Q) × K) × Fin d, |(basisHead (fun k => (b k : C(K, ℝ)))
          (H (vectorPanelRequest F P t.1.1) t.2)) t.1.2 - T t.1.1 t.1.2 t.2|) < ε := by
  classical
  letI : CompactSpace F := isCompact_iff_compactSpace.mp hF
  have he : 0 < ε / 4 := by positivity
  obtain ⟨η, hη, hmod⟩ := Metric.uniformContinuous_iff.mp
    (CompactSpace.uniformContinuous_of_continuous hT) (ε / 4) he
  obtain ⟨P, δ, hδ, hp⟩ := compact_metric_family_finite_panel F hF hη
  have hc : Continuous (vectorPanelReading P (d := d)) :=
    continuous_pi fun p => ContinuousEvalConst.continuous_eval_const (p : K)
  letI : CompactSpace (VectorPanelImage F P) := isCompact_iff_compactSpace.mp (hF.image hc)
  let read : F × Q → VectorPanelImage F P × Q := vectorPanelRequest F P
  have onto : Function.Surjective read := by
    rintro ⟨⟨_, f, hf, rfl⟩, q⟩
    exact ⟨(⟨f, hf⟩, q), rfl⟩
  have near (a b : F × Q) (hd : dist (read a) (read b) < min η δ) :
      dist (T a) (T b) ≤ ε/4 := by
    apply (hmod ?_).le
    rw [Prod.dist_eq, max_lt_iff] at hd ⊢
    simp only [read, vectorPanelRequest, Subtype.dist_eq] at hd ⊢
    have panel := lt_of_lt_of_le hd.1 (min_le_right η δ)
    refine ⟨hp a.1 b.1 (fun p ph => ?_), hd.2.trans_le (min_le_left η δ)⟩
    exact (dist_pi_lt_iff hδ).mp panel ⟨p, ph⟩
  choose n b a ha happrox using (fun i : Fin d =>
    blend_finite_heads dense read onto (fun j => coordinate (T j) i) (lt_min hη hδ) he
      (fun j j' hj => (coordinate_dist _ _ i).trans (near j j' hj)))
  obtain ⟨M, bank, Φ, hΦ, hbank⟩ := common_bank n b a ha
  let basis := fun k => (bank k : C(K, ℝ))
  have hinterp (j : F × Q) (i : Fin d) :
      dist (basisHead basis (Φ (read j) i)) (coordinate (T j) i) ≤ ε/2 := by
    rw [show basisHead basis (Φ (read j) i) = _ from hbank (read j) i]
    linarith only [happrox i j]
  refine ⟨P, M, bank, Φ, hΦ, ?_, ?_⟩
  · intro j x i
    rw [← Real.dist_eq]
    exact (ContinuousMap.dist_apply_le_dist x).trans (hinterp j i)
  · intro D hdense
    let L := ∑ k, ‖basis k‖
    have hL : 0 ≤ L := Finset.sum_nonneg fun k _ => norm_nonneg _
    have hLp : 0 < L + 1 := by linarith
    obtain ⟨H, hH, close⟩ := hdense Φ hΦ _ (div_pos he hLp)
    refine ⟨H, hH, ?_⟩
    have point (j : F × Q) (x : K) (i : Fin d) :
        |basisHead basis (H (read j) i) x - T j x i| ≤ 3*ε/4 := by
      rw [← Real.dist_eq]
      have w := (lt_div_iff₀ hLp).mp (close (read j))
      have row := dist_le_pi_dist (H (read j)) (Φ (read j)) i
      have hs := (basisHead_stable basis (H (read j) i) (Φ (read j) i)).trans
        (mul_le_mul_of_nonneg_right row hL)
      exact (ContinuousMap.dist_apply_le_dist x).trans ((dist_triangle _ (basisHead basis
        (Φ (read j) i)) (coordinate (T j) i)).trans (by
          change _ ≤ dist (H (read j)) (Φ (read j)) * L at hs
          linarith only [hs, hinterp j i, w, dist_nonneg (x := H (read j)) (y := Φ (read j))]))
    exact (Real.iSup_le (fun t : ((F × Q) × K) × Fin d => point t.1.1 t.1.2 t.2)
      (by positivity)).trans_lt (by linarith)

end
end Muat.ClassicalGeometry
