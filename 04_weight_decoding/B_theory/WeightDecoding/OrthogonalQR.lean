import Mathlib.Data.Matrix.Mul
import Mathlib.Tactic

namespace Muat.WeightDecoding

open Matrix
noncomputable section

abbrev Mat (m n : ℕ) := Matrix (Fin m) (Fin n) ℝ

variable {d : ℕ} {Q P R S : Mat d d}

structure Orthogonal (Q : Mat d d) : Prop where
  left : Qᵀ * Q = 1
  right : Q * Qᵀ = 1

theorem Orthogonal.transpose (h : Orthogonal Q) : Orthogonal Qᵀ :=
  ⟨by rw [transpose_transpose, h.right], by rw [transpose_transpose, h.left]⟩

theorem Orthogonal.mul (h : Orthogonal Q) (g : Orthogonal P) : Orthogonal (Q * P) := by
  constructor
  · rw [transpose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc _ Q, h.left, one_mul, g.left]
  · rw [transpose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc P, g.right, one_mul, h.right]

structure PositiveUpper (R : Mat d d) : Prop where
  upper : ∀ i j, j < i → R i j = 0
  positive : ∀ i, 0 < R i i

/-- In column j only the diagonal term survives if the row vanishes before j. -/
private theorem column_step (r : PositiveUpper R) (e : Q * R = S) (i j : Fin d)
    (prev : ∀ k, k < j → Q i k = 0) : Q i j * R j j = S i j := by
  rw [← e, Matrix.mul_apply, Finset.sum_eq_single j]
  · intro k _ ne
    rcases lt_or_gt_of_ne ne with lt | gt
    · rw [prev k lt, zero_mul]
    · rw [r.upper k j gt, mul_zero]
  · simp

private theorem upper_quotient (r : PositiveUpper R) (s : PositiveUpper S)
    (e : Q * R = S) (i j : Fin d) (lt : j < i) : Q i j = 0 := by
  induction j using WellFoundedLT.induction with
  | ind j ih =>
    have a := column_step r e i j (fun k hk => ih k hk (hk.trans lt))
    rw [s.upper i j lt] at a
    exact (mul_eq_zero.mp a).resolve_right (r.positive j).ne'

/-- Uniqueness of both Iwasawa-QR factors. Strict positivity already excludes
singular triangular factors, so no inverse is needed in the hypotheses. -/
theorem qr_unique (q : Orthogonal Q) (p : Orthogonal P)
    (r : PositiveUpper R) (s : PositiveUpper S) (eq : Q * R = P * S) :
    Q = P ∧ R = S := by
  let A := Pᵀ * Q
  have a : A * R = S := by
    unfold A
    rw [Matrix.mul_assoc, eq, ← Matrix.mul_assoc, p.left, one_mul]
  have b : Aᵀ * S = R := by
    unfold A
    rw [transpose_mul, transpose_transpose, Matrix.mul_assoc, ← eq,
      ← Matrix.mul_assoc, q.left, one_mul]
  have ha := upper_quotient r s a
  have hb := upper_quotient s r b
  have idA : A = 1 := by
    ext i j
    rw [Matrix.one_apply]
    rcases lt_trichotomy i j with lt | h | gt
    · rw [if_neg lt.ne]
      exact hb j i lt
    · subst j
      rw [if_pos rfl]
      have f := column_step r a i i (ha i)
      have g := column_step s b i i (hb i)
      rw [transpose_apply] at g
      have t : (A i i - 1) * (R i i + S i i) = 0 := by linarith
      exact sub_eq_zero.mp ((mul_eq_zero.mp t).resolve_right
        (add_pos (r.positive i) (s.positive i)).ne')
    · rw [if_neg gt.ne', ha i j gt]
  constructor
  · calc
      Q = P * A := by unfold A; rw [← Matrix.mul_assoc, p.right, one_mul]
      _ = P := by rw [idA, mul_one]
  · rwa [idA, one_mul] at a

end
end Muat.WeightDecoding
