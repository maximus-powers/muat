import ClassicalGeometry.DecoderTransfer
import Mathlib.Analysis.Normed.Affine.AddTorsor

namespace Muat.ClassicalGeometry
open Set

/-- The section is defined on the closed noise tube. The receiver estimate holds
on a closed tube about the image of that entire domain, including boundary weights. -/
theorem noisy_decoder_pullback_bound {Z W X : Type*} [PseudoMetricSpace Z] [PseudoMetricSpace W]
    (S : Set Z) (w H : Z → W) (R : W → X → ℝ) (T : Z → X → ℝ)
    {η e ρ Lw LR : ℝ} (hη : 0 ≤ η) (he : 0 ≤ e) (heρ : e ≤ ρ)
    (hLw : 0 ≤ Lw) (hLR : 0 ≤ LR)
    (U : Set Z) (noiseTube : ∀ z ∈ S, ∀ y, dist y z ≤ η → y ∈ U)
    (B : Set W) (weightTube : ∀ y ∈ U, ∀ v, dist v (w y) ≤ ρ → v ∈ B)
    (sectionLip : ∀ y ∈ U, ∀ z ∈ U, dist (w y) (w z) ≤ Lw * dist y z)
    (receiverLip : ∀ v ∈ B, ∀ u ∈ B, ∀ x, |R v x - R u x| ≤ LR * dist v u)
    (approximation : ∀ y ∈ U, dist (H y) (w y) ≤ e)
    (exactTarget : ∀ z ∈ S, ∀ x, R (w z) x = T z x)
    {z y : Z} (hz : z ∈ S) (hy : dist y z ≤ η) :
    (⨆ x, |R (H y) x - T z x|) ≤ LR * (Lw * η + e) := by
  have hzU := noiseTube z hz z (by simpa using hη)
  have hyU := noiseTube z hz y hy
  have hzB := weightTube z hzU (w z) (by simpa using he.trans heρ)
  have hyB := weightTube y hyU (H y) ((approximation y hyU).trans heρ)
  have hw := (dist_triangle (H y) (w y) (w z)).trans
    (add_le_add (approximation y hyU) ((sectionLip y hyU z hzU).trans
      (mul_le_mul_of_nonneg_left hy hLw)))
  apply Real.iSup_le _ (by positivity)
  intro x
  rw [← exactTarget _ hz]
  exact (receiverLip _ hyB _ hzB x).trans (mul_le_mul_of_nonneg_left (by linarith only [hw]) hLR)

/-- Two compatible readings have an explicit common noise realization; no deterministic
prediction at that midpoint can beat half their target separation. -/
theorem noisy_probe_minimax_floor {E V : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [PseudoMetricSpace V] (s₁ s₂ : E) (t₁ t₂ : V) {η : ℝ} (h : dist s₁ s₂ ≤ 2 * η) :
    dist (midpoint ℝ s₁ s₂) s₁ ≤ η ∧ dist (midpoint ℝ s₁ s₂) s₂ ≤ η ∧
    ∀ g : E → V, dist t₁ t₂ / 2 ≤
      max (dist (g (midpoint ℝ s₁ s₂)) t₁) (dist (g (midpoint ℝ s₁ s₂)) t₂) := by
  constructor
  · rw [dist_midpoint_left]; norm_num; linarith
  constructor
  · rw [dist_midpoint_right]; norm_num; linarith
  intro g
  let v := g (midpoint ℝ s₁ s₂)
  change dist t₁ t₂ / 2 ≤ max (dist v t₁) (dist v t₂)
  have ht := dist_triangle t₁ v t₂
  rw [dist_comm t₁ v] at ht
  linarith [le_max_left (dist v t₁) (dist v t₂), le_max_right (dist v t₁) (dist v t₂)]

end Muat.ClassicalGeometry
