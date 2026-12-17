import WeightDecoding.Coordinates

namespace Muat.WeightDecoding

open Matrix
noncomputable section

/-- Trunk width d, input and output dimensions n and m, internal block width k,
and L residual layers. The nonlinearities live outside the weight space. -/
@[ext] structure Weights (d n m k L : ℕ) where
  embed : Mat d n
  down : Fin L → Mat k d
  up : Fin L → Mat d k
  head : Mat m d

variable {d n m k L : ℕ}

abbrev Blocks (k L : ℕ) := Fin L → (Fin k → ℝ) → (Fin k → ℝ)

namespace Weights

variable (w : Weights d n m k L) (eps : ℝ) (f : Blocks k L) (x : Fin n → ℝ)

def transport (Q : Mat d d) (v : Weights d n m k L) : Weights d n m k L where
  embed := Q * v.embed
  down i := v.down i * Qᵀ
  up i := Q * v.up i
  head := v.head * Qᵀ

@[simp] theorem transport_one : transport 1 w = w := by
  ext <;> simp [transport]

theorem transport_mul (P Q : Mat d d) :
    transport P (transport Q w) = transport (P * Q) w := by
  ext <;> simp [transport, transpose_mul, Matrix.mul_assoc]

/-- Stop after the last layer, so every natural prefix length is defined. -/
def state : ℕ → Fin d → ℝ
  | 0 => w.embed *ᵥ x
  | t + 1 =>
    let h := state t
    if i : t < L then
      h + w.up ⟨t, i⟩ *ᵥ f ⟨t, i⟩ (w.down ⟨t, i⟩ *ᵥ rmsnorm eps 1 h)
    else h

def readout : Fin m → ℝ := w.head *ᵥ w.state eps f x L

variable {Q : Mat d d}

private theorem cancel_frame (q : Orthogonal Q) (A : Mat m d) (v : Fin d → ℝ) :
    (A * Qᵀ) *ᵥ (Q *ᵥ v) = A *ᵥ v := by
  rw [mulVec_mulVec, Matrix.mul_assoc, q.left, Matrix.mul_one]

theorem state_transport (q : Orthogonal Q) (t : ℕ) :
    (transport Q w).state eps f x t = Q *ᵥ w.state eps f x t := by
  induction t with
  | zero => simp [state, transport, mulVec_mulVec]
  | succ t ih =>
    simp only [state, ih]
    by_cases i : t < L
    · simp only [dif_pos i, rmsnorm_equivariant q, mulVec_add]
      simp only [transport, cancel_frame q]
      rw [mulVec_mulVec]
    · simp only [dif_neg i]

theorem readout_transport (q : Orthogonal Q) :
    (transport Q w).readout eps f x = w.readout eps f x := by
  unfold readout
  rw [state_transport w eps f x q]
  exact cancel_frame q _ _

instance : Zero (Weights d n m k L) := ⟨⟨0, 0, 0, 0⟩⟩

instance : Add (Weights d n m k L) where
  add v u := ⟨v.embed + u.embed, v.down + u.down, v.up + u.up, v.head + u.head⟩

@[simp] theorem add_zero_weights : w + 0 = w := by
  change Weights.mk (w.embed + 0) (w.down + 0) (w.up + 0) (w.head + 0) = w
  simp

end Weights
end
end Muat.WeightDecoding
