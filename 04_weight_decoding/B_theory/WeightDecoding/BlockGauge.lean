import WeightDecoding.OrthogonalQR
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic

namespace Muat.WeightDecoding

noncomputable section

section Bilinear

variable {E F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F]

/-- A single SwiGLU contribution. The nonlinear gate is fixed while the
linear branch u and output column v are rescaled reciprocally. -/
def channel (gate : ℝ) (eval : E →ₗ[ℝ] ℝ) (u : E) (v : F) : F :=
  (gate * eval u) • v

theorem channel_preserved (gate : ℝ) (eval : E →ₗ[ℝ] ℝ) (u : E) (v : F)
    {a : ℝ} (ha : a ≠ 0) :
    channel gate eval (a • u) (a⁻¹ • v) = channel gate eval u v := by
  unfold channel
  rw [map_smul, smul_eq_mul, smul_smul]
  congr 1
  field_simp
  ring

theorem block_preserved {k : ℕ} (gate : Fin k → ℝ) (eval : E →ₗ[ℝ] ℝ)
    (u : Fin k → E) (v : Fin k → F) (a : Fin k → ℝ) (ha : ∀ i, a i ≠ 0) :
    ∑ i, channel (gate i) eval (a i • u i) ((a i)⁻¹ • v i) =
      ∑ i, channel (gate i) eval (u i) (v i) :=
  Finset.sum_congr rfl fun i _ => channel_preserved _ _ _ _ (ha i)

def Balanced (anchor : E →ₗ[ℝ] ℝ) (u : E) (v : F) : Prop :=
  ‖u‖ = ‖v‖ ∧ 0 < anchor u

variable (anchor : E →ₗ[ℝ] ℝ) (u : E) (v : F)

/-- The anchor may, for instance, select a fixed nonzero entry of u. -/
def balanceScale : ℝ :=
  let r := Real.sqrt (‖v‖ / ‖u‖)
  if 0 < anchor u then r else -r

private theorem balance_iff {a : ℝ} (ha : a ≠ 0) :
    Balanced anchor (a • u) (a⁻¹ • v) ↔ a ^ 2 * ‖u‖ = ‖v‖ ∧ 0 < a * anchor u := by
  rw [Balanced, norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs,
    abs_inv, eq_inv_mul_iff_mul_eq₀ (abs_ne_zero.mpr ha), ← mul_assoc,
    ← sq, sq_abs, map_smul, smul_eq_mul]

theorem balance_exists (hu : anchor u ≠ 0) (hv : v ≠ 0) :
    balanceScale anchor u v ≠ 0 ∧
      Balanced anchor (balanceScale anchor u v • u) ((balanceScale anchor u v)⁻¹ • v) := by
  have un : u ≠ 0 := fun h => hu (by rw [h, map_zero])
  have pos := div_pos (norm_pos_iff.mpr hv) (norm_pos_iff.mpr un)
  have root := Real.sqrt_pos.mpr pos
  have eq := Real.sq_sqrt pos.le
  have e := (eq_div_iff (norm_ne_zero_iff.mpr un)).mp eq
  unfold balanceScale
  dsimp only
  split
  · exact ⟨root.ne', (balance_iff anchor u v root.ne').mpr ⟨e, mul_pos root (by assumption)⟩⟩
  · rename_i hn
    have neg := neg_lt_zero.mpr root
    exact ⟨neg.ne, (balance_iff anchor u v neg.ne).mpr
      ⟨by rw [neg_sq, e], mul_pos_of_neg_of_neg neg (lt_of_le_of_ne (le_of_not_gt hn) hu)⟩⟩

theorem balance_unique {a b : ℝ} (ha : a ≠ 0) (hb : b ≠ 0)
    (fa : Balanced anchor (a • u) (a⁻¹ • v))
    (fb : Balanced anchor (b • u) (b⁻¹ • v)) : a = b := by
  obtain ⟨ea, pa⟩ := (balance_iff anchor u v ha).mp fa
  obtain ⟨eb, pb⟩ := (balance_iff anchor u v hb).mp fb
  have un : u ≠ 0 := by
    intro h
    simp [h] at pa
  have eq := mul_right_cancel₀ (norm_ne_zero_iff.mpr un) (ea.trans eb.symm)
  rcases eq_or_eq_neg_of_sq_eq_sq _ _ eq with h | h
  · exact h
  · rw [h, neg_mul] at pa
    linarith

/-- A balanced pair is independent of the initial signed scale. -/
theorem balance_invariant {a b t : ℝ} (ha : a ≠ 0) (hb : b ≠ 0) (ht : t ≠ 0)
    (fa : Balanced anchor (a • u) (a⁻¹ • v))
    (fb : Balanced anchor (b • t • u) (b⁻¹ • t⁻¹ • v)) :
    (b • t • u, b⁻¹ • t⁻¹ • v) = (a • u, a⁻¹ • v) := by
  rw [smul_smul, smul_smul, ← mul_inv] at fb ⊢
  rw [balance_unique anchor u v (mul_ne_zero hb ht) ha fb fa]

end Bilinear

def rot (θ : ℝ) : Mat 2 2 :=
  !![Real.cos θ, -Real.sin θ; Real.sin θ, Real.cos θ]

theorem rot_mul (θ φ : ℝ) : rot θ * rot φ = rot (θ + φ) := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [rot, Matrix.mul_apply, Fin.sum_univ_two, Real.cos_add, Real.sin_add] <;> ring

theorem rot_special_orthogonal (θ : ℝ) : Orthogonal (rot θ) ∧ (rot θ).det = 1 := by
  have tr : (rot θ).transpose = rot (-θ) := by
    ext i j
    fin_cases i <;> fin_cases j <;> simp [rot]
  have z : rot 0 = 1 := by
    ext i j
    fin_cases i <;> fin_cases j <;> simp [rot, Matrix.one_apply]
  constructor
  · constructor <;> rw [tr, rot_mul] <;> simp [z]
  · simp [rot, Matrix.det_fin_two, ← sq, add_comm, Real.sin_sq_add_cos_sq]

theorem rot_commute (θ φ : ℝ) :
    rot θ * rot φ = rot (φ + θ) ∧ rot (φ + θ) = rot φ * rot θ := by
  rw [rot_mul, rot_mul, add_comm θ φ]
  exact ⟨rfl, rfl⟩

end
end Muat.WeightDecoding
