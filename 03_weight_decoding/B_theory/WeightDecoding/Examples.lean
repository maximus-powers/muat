import ClassicalGeometry.SynthesisKit

namespace Muat.WeightDecoding

open ClassicalGeometry

/-- One shared scalar weight drives two output channels whose targets differ by two. -/
def pairedChannels : SynthesisProblem ℝ ℝ ℝ Bool where
  observe := id
  target := fun z channel => if channel then z + 2 else z
  realize := fun w _ => w

/-- The middle weight balances the two channel errors at residual one. -/
noncomputable def pairedCertificate : WeightCertificate pairedChannels 1 := by
  refine WeightCertificate.ofLipschitzTube _ zero_le_one (fun z : ℝ => z + 1)
    (continuous_id.add continuous_const) ?_ Set.univ (ρ := 1) (L := 1) zero_lt_one zero_le_one
    (fun _ _ _ => Set.mem_univ _) ?_
  · intro z channel
    cases channel <;> norm_num [pairedChannels, abs_le]
  · intro u _ v _ _
    simp [pairedChannels, Real.dist_eq]

/-- Uniform decoder density yields a single decoder for both output channels. -/
theorem paired_channel_synthesis {D : Set (ℝ → ℝ)} (dense : UniformDecoderDense D)
    {t : ℝ} (ht : 0 < t) :
    ∃ H ∈ D, ∀ z channel, |H z - pairedChannels.target z channel| ≤ 1 + t/2 := by
  obtain ⟨H, hH, h, _⟩ := pairedCertificate.synthesize dense ht
  exact ⟨H, hH, h⟩

end Muat.WeightDecoding
