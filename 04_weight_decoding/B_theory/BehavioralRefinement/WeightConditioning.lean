import ClassicalGeometry.SynthesisKit

namespace Muat.BehavioralRefinement

open ClassicalGeometry

noncomputable section

/-- On the single probe the internal feature is w, while the readout loses its sign. -/
def reading (w : ℝ) : ℝ := w ^ 2 - 1

def residual (z w : ℝ) : ℝ := z - reading w

/-- The second block writes a multiple of the signed feature into the output. -/
def sharedStream (w v : ℝ) : ℝ := reading w + v * w

theorem first_step_indistinguishable (z : ℝ) :
    reading 1 = reading (-1) ∧ residual z 1 = residual z (-1) := by
  norm_num [residual, reading]

def worstError (z : ℝ) (H : ℝ → ℝ → ℝ) : ℝ :=
  max |z - sharedStream 1 (H z (residual z 1))|
      |z - sharedStream (-1) (H z (residual z (-1)))|

/-- No regularity assumption on the decoder is needed. -/
theorem residual_only_step2_lower_bound (z : ℝ) (H : ℝ → ℝ → ℝ) :
    |z| ≤ worstError z H := by
  norm_num [worstError, sharedStream, residual, reading]
  have h := abs_add_le (z - H z z) (z + H z z)
  rw [show z - H z z + (z + H z z) = 2 * z by ring, abs_mul,
    abs_of_pos (by norm_num : (0 : ℝ) < 2)] at h
  by_contra! hsmall
  linarith [hsmall.1, hsmall.2]

/-- Emitting zero attains the positive minimax bound. Ignoring the residual cannot help. -/
theorem open_loop_and_residual_only_obstruction {z : ℝ} (hz : z ≠ 0)
    (D : ℝ → ℝ) (H : ℝ → ℝ → ℝ) :
    0 < |z| ∧ worstError z (fun _ _ => 0) = |z| ∧
    |z| ≤ worstError z (fun x _ => D x) ∧ |z| ≤ worstError z H := by
  exact ⟨abs_pos.mpr hz, by norm_num [worstError, sharedStream, reading],
    residual_only_step2_lower_bound _ _, residual_only_step2_lower_bound _ _⟩

/-- The input triple records the target, written weight and measured residual. -/
def refiner (p : ℝ × ℝ × ℝ) : ℝ := p.2.1 * p.2.2

theorem weight_conditioned_step2_exact :
    Continuous refiner ∧ ∀ z w : ℝ, w = 1 ∨ w = -1 →
      |z - sharedStream w (refiner (z, w, residual z w))| = 0 := by
  refine ⟨continuous_snd.fst.mul continuous_snd.snd, ?_⟩
  intro z w hw
  rcases hw with rfl | rfl <;> norm_num [sharedStream, reading, refiner, residual]

/-- Freeze the written weight and certify the receiver for every real target. -/
def secondBlock (w : ℝ) : SynthesisProblem ℝ (ℝ × ℝ × ℝ) ℝ Unit where
  observe := fun z => (z, w, residual z w)
  target := fun z _ => z
  realize := fun v _ => sharedStream w v

def secondBlockCertificate (w : ℝ) (hw : w = 1 ∨ w = -1) :
    WeightCertificate (secondBlock w) 0 := by
  apply WeightCertificate.ofExact _ refiner weight_conditioned_step2_exact.1
  · intro z _
    exact (sub_eq_zero.mp (abs_eq_zero.mp (weight_conditioned_step2_exact.2 z w hw))).symm
  · intro e he
    refine ⟨e, he, ?_⟩
    intro p v hv _
    change |sharedStream w v - sharedStream w (refiner p)| ≤ e
    rw [Real.dist_eq] at hv
    have h : |w| = 1 := by rcases hw with rfl | rfl <;> norm_num
    rw [sharedStream, sharedStream, add_sub_add_left_eq_sub, ← sub_mul, abs_mul, h, mul_one]
    exact hv.le

/-- A single continuous decoder supplies certified weights for both receivers. -/
theorem weight_conditioned_exact_recovery :
    ∃ R : ℝ × ℝ × ℝ → ℝ, Continuous R ∧ ∀ w : ℝ, w = 1 ∨ w = -1 →
      ∃ c : WeightCertificate (secondBlock w) 0, c.weights = R :=
  ⟨refiner, weight_conditioned_step2_exact.1, fun w hw => ⟨secondBlockCertificate w hw, rfl⟩⟩

end

end Muat.BehavioralRefinement
