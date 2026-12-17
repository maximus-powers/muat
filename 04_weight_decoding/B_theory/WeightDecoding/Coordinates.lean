import WeightDecoding.OrthogonalQR
import Mathlib.Data.Real.Sqrt

namespace Muat.WeightDecoding

open Matrix
noncomputable section

variable {d m K : ℕ}

/-- Squared Euclidean norm on coordinates. -/
def energy (x : Fin d → ℝ) : ℝ := x ⬝ᵥ x

theorem energy_nonneg (x : Fin d → ℝ) : 0 ≤ energy x :=
  Finset.sum_nonneg (s := Finset.univ) fun i _ => mul_self_nonneg (x i)

theorem Orthogonal.energy_eq {Q : Mat d d} (q : Orthogonal Q) (x : Fin d → ℝ) :
    energy (Q *ᵥ x) = energy x := by
  unfold energy
  rw [dotProduct_mulVec, ← mulVec_transpose, mulVec_mulVec, q.left, one_mulVec]

def rms (eps : ℝ) (x : Fin d → ℝ) : ℝ := Real.sqrt (energy x / d + eps)

theorem rms_pos {eps : ℝ} (he : 0 < eps) (x : Fin d → ℝ) : 0 < rms eps x :=
  Real.sqrt_pos.mpr (add_pos_of_nonneg_of_pos
    (div_nonneg (energy_nonneg x) (Nat.cast_nonneg d)) he)

def rmsnorm (eps : ℝ) (gain x : Fin d → ℝ) : Fin d → ℝ :=
  fun i => gain i * ((rms eps x)⁻¹ * x i)

theorem gain_folding (W : Mat m d) (eps : ℝ) (gain x : Fin d → ℝ) :
    (W * diagonal gain) *ᵥ rmsnorm eps 1 x = W *ᵥ rmsnorm eps gain x := by
  rw [← mulVec_mulVec]
  apply congrArg (fun v => W *ᵥ v)
  funext i
  simp [mulVec_diagonal, rmsnorm]

theorem rmsnorm_equivariant {Q : Mat d d} (q : Orthogonal Q) (eps : ℝ) (x : Fin d → ℝ) :
    rmsnorm eps 1 (Q *ᵥ x) = Q *ᵥ rmsnorm eps 1 x := by
  have unit (v : Fin d → ℝ) : rmsnorm eps 1 v = (rms eps v)⁻¹ • v := by
    funext i
    simp [rmsnorm]
  rw [unit, unit, mulVec_smul]
  simp only [rms, q.energy_eq]

/-- Restrict a fixed ordering of modes to its first d coordinates. -/
def truncate (h : d ≤ K) (x : Fin K → ℝ) : Fin d → ℝ := fun i => x (i.castLE h)

def pad (_h : d ≤ K) (x : Fin d → ℝ) : Fin K → ℝ :=
  fun i => if hi : i.val < d then x ⟨i.val, hi⟩ else 0

theorem truncate_pad (h : d ≤ K) (x : Fin d → ℝ) : truncate h (pad h x) = x := by
  funext i
  simp [truncate, pad, i.isLt]

theorem truncate_tower (h : d ≤ m) (g : m ≤ K) (x : Fin K → ℝ) :
    truncate h (truncate g x) = truncate (h.trans g) x := rfl

private theorem truncate_sum (h : d ≤ K) (x : Fin K → ℝ) :
    energy (truncate h x) =
      ∑ i ∈ Finset.univ.image (Fin.castLE h), x i * x i := by
  have inj : Function.Injective (Fin.castLE h) := fun _ _ e => Fin.ext (congrArg (Fin.val (n := K)) e)
  rw [Finset.sum_image inj.injOn]
  rfl

theorem truncate_contracts (h : d ≤ K) (x : Fin K → ℝ) :
    energy (truncate h x) ≤ energy x := by
  rw [truncate_sum]
  exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _)
    (fun i _ _ => mul_self_nonneg (x i))

theorem pad_isometry (h : d ≤ K) (x : Fin d → ℝ) : energy (pad h x) = energy x := by
  have e := truncate_sum h (pad h x)
  rw [truncate_pad] at e
  rw [e]
  symm
  apply Finset.sum_subset (Finset.subset_univ _)
  intro i _ hi
  have out : ¬i.val < d := fun lt => hi (Finset.mem_image.mpr
    ⟨⟨i.val, lt⟩, Finset.mem_univ _, Fin.ext rfl⟩)
  simp [pad, out]

end
end Muat.WeightDecoding
