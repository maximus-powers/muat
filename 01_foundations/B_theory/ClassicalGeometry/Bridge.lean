import Mathlib.Data.Matrix.Hadamard
import Mathlib.Data.Real.Basic
import Mathlib.Tactic

/-! A spectral bridge uses a common anchor space (the rows of both left frames).
Its output maps parameters in the source frame to parameters in the target frame. -/

namespace Muat.ClassicalGeometry

open Matrix
open scoped Matrix

variable {p dA dB kA kB : ℕ}

abbrev RealMatrix (m n : ℕ) := Matrix (Fin m) (Fin n) ℝ
local notation "Mat" => RealMatrix

/-- Entrywise modulation of an overlap matrix by the target and source singular values. -/
def spectralModulation (sB : Fin kB → ℝ) (sA : Fin kA → ℝ)
    (g : ℝ → ℝ → ℝ) (C : Mat kB kA) : Mat kB kA :=
  fun i j => g (sB i) (sA j) * C i j

/-- The right frames determine the parameter coordinates; the left frames meet at the anchors. -/
def spectralBridge (UB : Mat p kB) (UA : Mat p kA) (VB : Mat dB kB) (VA : Mat dA kA)
    (sB : Fin kB → ℝ) (sA : Fin kA → ℝ) (g : ℝ → ℝ → ℝ) : Mat dB dA :=
  VB * spectralModulation sB sA g (UBᵀ * UA) * VAᵀ

/-- Active changes of parameter coordinates act on the two sides of the bridge.
The multiplication identity itself holds even for nonorthogonal matrices. -/
theorem spectralBridge_change_coordinates (UB : Mat p kB) (UA : Mat p kA)
    (VB : Mat dB kB) (VA : Mat dA kA) (sB : Fin kB → ℝ) (sA : Fin kA → ℝ)
    (g : ℝ → ℝ → ℝ) (QB : Mat dB dB) (QA : Mat dA dA) :
    spectralBridge UB UA (QB * VB) (QA * VA) sB sA g =
      QB * spectralBridge UB UA VB VA sB sA g * QAᵀ := by
  simp [spectralBridge, Matrix.transpose_mul, Matrix.mul_assoc]

/-- For orthogonal coordinate changes one recovers the original entries by pulling back. -/
theorem spectralBridge_orthogonal_pullback (UB : Mat p kB) (UA : Mat p kA)
    (VB : Mat dB kB) (VA : Mat dA kA) (sB : Fin kB → ℝ) (sA : Fin kA → ℝ)
    (g : ℝ → ℝ → ℝ) (QB : Mat dB dB) (QA : Mat dA dA)
    (hB : QBᵀ * QB = 1) (hA : QAᵀ * QA = 1) :
    QBᵀ * spectralBridge UB UA (QB * VB) (QA * VA) sB sA g * QA =
      spectralBridge UB UA VB VA sB sA g := by
  rw [spectralBridge_change_coordinates]
  calc
    _ = (QBᵀ * QB) * spectralBridge UB UA VB VA sB sA g * (QAᵀ * QA) := by
      simp only [Matrix.mul_assoc]
    _ = _ := by simp [hB, hA]

/-- A common orthogonal re-expression of the anchor measurements preserves their overlaps. -/
theorem spectralBridge_common_anchors (UB : Mat p kB) (UA : Mat p kA)
    (VB : Mat dB kB) (VA : Mat dA kA) (sB : Fin kB → ℝ) (sA : Fin kA → ℝ)
    (g : ℝ → ℝ → ℝ) (Q : Mat p p) (hQ : Qᵀ * Q = 1) :
    spectralBridge (Q * UB) (Q * UA) VB VA sB sA g =
      spectralBridge UB UA VB VA sB sA g := by
  have h : (Q * UB)ᵀ * (Q * UA) = UBᵀ * UA := by
    rw [Matrix.transpose_mul]
    calc
      _ = UBᵀ * (Qᵀ * Q) * UA := by simp only [Matrix.mul_assoc]
      _ = _ := by simp [hQ]
  simp only [spectralBridge, h]

/-- A mode change mixes columns only within a level set of singular values. -/
def preservesSpectrum {k : ℕ} (s : Fin k → ℝ) (Q : Mat k k) : Prop :=
  ∀ i j, Q i j ≠ 0 → s i = s j

private theorem modulation_rotate (sB : Fin kB → ℝ) (sA : Fin kA → ℝ)
    (g : ℝ → ℝ → ℝ) (C : Mat kB kA) (RB : Mat kB kB) (RA : Mat kA kA)
    (hB : preservesSpectrum sB RB) (hA : preservesSpectrum sA RA) :
    spectralModulation sB sA g (RBᵀ * C * RA) =
      RBᵀ * spectralModulation sB sA g C * RA := by
  ext i j
  simp only [spectralModulation, Matrix.mul_apply, Matrix.transpose_apply, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro a _
  rw [Finset.sum_mul, Finset.sum_mul, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro b _
  by_cases hb : RB b i = 0
  · simp [hb]
  by_cases ha : RA a j = 0
  · simp [ha]
  rw [hB b i hb, hA a j ha]
  ring

/-- Simultaneously rotate the left and right singular frames of each model. Independent
orthogonal rotations inside repeated-value blocks preserve the bridge entry by entry. -/
theorem spectralBridge_mode_rotation (UB : Mat p kB) (UA : Mat p kA)
    (VB : Mat dB kB) (VA : Mat dA kA) (sB : Fin kB → ℝ) (sA : Fin kA → ℝ)
    (g : ℝ → ℝ → ℝ) (RB : Mat kB kB) (RA : Mat kA kA)
    (hBB : RB * RBᵀ = 1) (hAA : RA * RAᵀ = 1)
    (hB : preservesSpectrum sB RB) (hA : preservesSpectrum sA RA) :
    spectralBridge (UB * RB) (UA * RA) (VB * RB) (VA * RA) sB sA g =
      spectralBridge UB UA VB VA sB sA g := by
  have h : (UB * RB)ᵀ * (UA * RA) = RBᵀ * (UBᵀ * UA) * RA := by
    simp [Matrix.transpose_mul, Matrix.mul_assoc]
  unfold spectralBridge
  rw [h, modulation_rotate _ _ _ _ _ _ hB hA, Matrix.transpose_mul]
  calc
    _ = VB * (RB * RBᵀ) * spectralModulation sB sA g (UBᵀ * UA) * (RA * RAᵀ) * VAᵀ := by
      simp only [Matrix.mul_assoc]
    _ = _ := by simp [hBB, hAA]

private theorem diagonal_sign {k : ℕ} (s t : Fin k → ℝ) (ht : ∀ i, t i ^ 2 = 1) :
    Matrix.diagonal t * (Matrix.diagonal t)ᵀ = 1 ∧ preservesSpectrum s (Matrix.diagonal t) := by
  constructor
  · ext i j
    by_cases h : i = j
    · subst j
      simpa [Matrix.diagonal_mul, pow_two] using ht i
    · simp [Matrix.diagonal_mul, Matrix.diagonal_apply_ne _ h, Matrix.one_apply, h]
  · intro i j hij
    by_contra h
    have hne : i ≠ j := fun he => h (congrArg s he)
    exact hij (Matrix.diagonal_apply_ne _ hne)

/-- Independent choices of sign for every singular mode cancel exactly, in every entry. -/
theorem spectralBridge_sign_invariance (UB : Mat p kB) (UA : Mat p kA)
    (VB : Mat dB kB) (VA : Mat dA kA) (sB : Fin kB → ℝ) (sA : Fin kA → ℝ)
    (g : ℝ → ℝ → ℝ) (tB : Fin kB → ℝ) (tA : Fin kA → ℝ)
    (hB : ∀ i, tB i ^ 2 = 1) (hA : ∀ j, tA j ^ 2 = 1) :
    spectralBridge (UB * Matrix.diagonal tB) (UA * Matrix.diagonal tA)
        (VB * Matrix.diagonal tB) (VA * Matrix.diagonal tA) sB sA g =
      spectralBridge UB UA VB VA sB sA g :=
  spectralBridge_mode_rotation _ _ _ _ _ _ _ _ _
    (diagonal_sign sB tB hB).1 (diagonal_sign sA tA hA).1
    (diagonal_sign sB tB hB).2 (diagonal_sign sA tA hA).2

/-- In a two-mode repeated singular block, an index-dependent mask can change the bridge
under a mode swap, even when the singular values coincide. Positions zero and one play
different roles in the mask. -/
theorem index_mask_breaks_degenerate_rotation :
    ∃ (Q M : Mat 2 2) (s : Fin 2 → ℝ),
      (∀ i j, s i = s j) ∧ preservesSpectrum s Q ∧ Q * Qᵀ = 1 ∧
      Q * M.hadamard (Qᵀ * (1 : Mat 2 2)) ≠ M.hadamard 1 := by
  let Q : Mat 2 2 := ![![0,1], ![1,0]]
  let M : Mat 2 2 := ![![1,0], ![0,0]]
  refine ⟨Q, M, fun _ => 1, fun _ _ => rfl, fun _ _ _ => rfl, ?_, ?_⟩
  · ext i j
    fin_cases i <;> fin_cases j <;>
      norm_num [Q, Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply, Fin.sum_univ_two]
  · intro h
    have h00 := congrArg (fun A : Mat 2 2 => A 0 0) h
    norm_num [Q, M, Matrix.mul_apply, Matrix.hadamard_apply, Matrix.transpose_apply,
      Matrix.one_apply, Fin.sum_univ_two] at h00

end Muat.ClassicalGeometry
