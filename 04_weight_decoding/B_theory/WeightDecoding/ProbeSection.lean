import WeightDecoding.ResidualGauge

namespace Muat.WeightDecoding

open Matrix Weights
noncomputable section

variable {d n m k L : ℕ} {Q : Mat d d}

def Covariant (C : Weights d n m k L → Mat d d) : Prop :=
  ∀ Q, Orthogonal Q → ∀ w, C (transport Q w) = Q * C w

/-- Columns are residual responses to a fixed input bank. Right multiplication
by a fixed observation matrix forms probe cross-moments. -/
def probeCross {p : ℕ} (eps : ℝ) (f : Blocks k L) (t : ℕ)
    (bank : Fin p → Fin n → ℝ) (obs : Mat p d) (w : Weights d n m k L) : Mat d d :=
  (Matrix.of fun i j => w.state eps f (bank j) t i) * obs

theorem probeCross_covariant {p : ℕ} (eps : ℝ) (f : Blocks k L) (t : ℕ)
    (bank : Fin p → Fin n → ℝ) (obs : Mat p d) :
    Covariant (probeCross (m := m) eps f t bank obs) := by
  intro Q q w
  unfold probeCross
  rw [← Matrix.mul_assoc]
  apply congrArg (fun A : Mat d p => A * obs)
  ext i j
  rw [Matrix.of_apply, state_transport w eps f _ q]
  rfl

/-- A factorization witness is required only at the weights under study. -/
structure ProbeFrame (C : Weights d n m k L → Mat d d) (w : Weights d n m k L) where
  U : Mat d d
  R : Mat d d
  orth : Orthogonal U
  upper : PositiveUpper R
  factor : U * R = C w

namespace ProbeFrame

variable {C : Weights d n m k L → Mat d d} {w : Weights d n m k L}
    (a : ProbeFrame C w) (b : ProbeFrame C (transport Q w))

/-- Transporting one witness proves existence throughout the orbit. -/
def move (c : Covariant C) (q : Orthogonal Q) (frame : ProbeFrame C w) :
    ProbeFrame C (transport Q w) where
  U := Q * frame.U
  R := frame.R
  orth := q.mul frame.orth
  upper := frame.upper
  factor := by rw [Matrix.mul_assoc, frame.factor, c Q q w]

theorem factor_equivariant (c : Covariant C) (q : Orthogonal Q) :
    b.U = Q * a.U ∧ b.R = a.R :=
  qr_unique b.orth (q.mul a.orth) b.upper a.upper
    (b.factor.trans (move c q a).factor.symm)

/-- Express all weights in the probe frame. -/
def piP (frame : ProbeFrame C w) := transport frame.Uᵀ w

theorem section_invariant (c : Covariant C) (q : Orthogonal Q) : b.piP = a.piP := by
  unfold piP
  rw [transport_mul, (factor_equivariant a b c q).1, transpose_mul,
    Matrix.mul_assoc, q.left, mul_one]

theorem section_cross (c : Covariant C) : C a.piP = a.R := by
  rw [piP, c _ a.orth.transpose, ← a.factor, ← Matrix.mul_assoc, a.orth.left, one_mul]

theorem section_idempotent (c : Covariant C) (b' : ProbeFrame C a.piP) :
    b'.piP = a.piP :=
  section_invariant a b' c a.orth.transpose

theorem section_readout (eps : ℝ) (f : Blocks k L) (x : Fin n → ℝ) :
    a.piP.readout eps f x = w.readout eps f x :=
  readout_transport w eps f x a.orth.transpose

theorem reconstruct : transport a.U a.piP = w := by
  rw [piP, transport_mul, a.orth.right, transport_one]

/-- Add a weight differential in canonical coordinates and return to the
original frame, retaining the pre-edit witness. -/
def edit (frame : ProbeFrame C w) (delta : Weights d n m k L) :=
  transport frame.U (frame.piP + delta)

theorem edit_zero : a.edit 0 = w := by
  rw [edit, add_zero_weights, reconstruct]

theorem edit_transport (c : Covariant C) (q : Orthogonal Q) (delta : Weights d n m k L) :
    b.edit delta = transport Q (a.edit delta) := by
  unfold edit
  rw [section_invariant a b c q, (factor_equivariant a b c q).1, transport_mul]

theorem edit_readout (c : Covariant C) (q : Orthogonal Q) (delta : Weights d n m k L)
    (eps : ℝ) (f : Blocks k L) (x : Fin n → ℝ) :
    (b.edit delta).readout eps f x = (a.edit delta).readout eps f x := by
  rw [edit_transport a b c q, readout_transport _ eps f x q]

end ProbeFrame
end
end Muat.WeightDecoding
