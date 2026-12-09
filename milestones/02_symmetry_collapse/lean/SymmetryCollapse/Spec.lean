import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Data.Fin.VecNotation
import Mathlib.Data.Fintype.Perm
import Mathlib.Data.Matrix.Basic
import Mathlib.Data.Matrix.Notation
import Mathlib.Data.Real.Basic
import Mathlib.Topology.Basic
import ProbeTomography.Spec

noncomputable section

namespace Muat.SymmetryCollapse

open scoped BigOperators
open Muat.ProbeTomography

def InPairwiseAnchorChamber {d p : ℕ} (anchors : Fin d → Fin p → ℝ) (δ : ℝ)
    (w : Fin d → Fin p → ℝ) : Prop :=
  ∀ i j : Fin d, i < j →
    dotVec (fun k => w i k - w j k) (fun k => anchors i k - anchors j k) ≥ δ

def InVoronoiLAPChamber {d p : ℕ} (anchors : Fin d → Fin p → ℝ) (δ : ℝ)
    (w : Fin d → Fin p → ℝ) : Prop :=
  ∀ π : Equiv.Perm (Fin d), π ≠ Equiv.refl (Fin d) →
    (∑ i : Fin d, dotVec (fun k => w i k - w (π i) k) (anchors i)) ≥ δ

def denseB1Eval (n₀ n₁ : Fin 5 → ℝ) (p : Mat2 × ℝ) : ℝ :=
  let dot5 := fun n : Fin 5 → ℝ =>
    n 0 * p.1 0 0 + n 1 * p.1 0 1 + n 2 * p.1 1 0 + n 3 * p.1 1 1 + n 4 * p.2
  (relu (dot5 n₀) + relu (dot5 n₁)) / 2

def denseB1Lift (z : ℝ × ℝ) : Fin 2 → Fin 5 → ℝ :=
  ![![1, z.2, z.1, z.1 * z.2, 1], ![1, z.2, z.1, z.1 * z.2, -1]]

def denseB1Swap (w : Fin 2 → Fin 5 → ℝ) : Fin 2 → Fin 5 → ℝ :=
  ![w 1, w 0]

def denseB1Anchors : Fin 2 → Fin 5 → ℝ :=
  ![![0, 0, 0, 0, 1], ![0, 0, 0, 0, -1]]

def plainHeadLogit {d : ℕ} (WQ WK : Matrix (Fin d) (Fin d) ℝ)
    (q k : Fin d → ℝ) : ℝ :=
  ∑ i : Fin d, ∑ j : Fin d, q i * (WQ * WK.transpose) i j * k j

def ropeHeadLogit {d : ℕ} (R WQ WK : Matrix (Fin d) (Fin d) ℝ)
    (q k : Fin d → ℝ) : ℝ :=
  ∑ i : Fin d, ∑ j : Fin d, q i * (WQ * R * WK.transpose) i j * k j

abbrev PairwiseAnchorMarginRefutedD3Stmt : Prop :=
  ∃ (anchors w : Fin 3 → Fin 2 → ℝ) (π : Equiv.Perm (Fin 3)),
    π ≠ Equiv.refl (Fin 3) ∧
    InPairwiseAnchorChamber anchors 1 w ∧
    InPairwiseAnchorChamber anchors 1 (fun i => w (π i))

abbrev VoronoiLAPUniquenessStmt : Prop :=
  ∀ {d p : ℕ} (anchors : Fin d → Fin p → ℝ) (δ : ℝ), 0 < δ →
    ∀ (w : Fin d → Fin p → ℝ) (π : Equiv.Perm (Fin d)),
      InVoronoiLAPChamber anchors δ w →
      InVoronoiLAPChamber anchors δ (fun i => w (π i)) →
      π = Equiv.refl (Fin d)

abbrev Witness2S2CollapseAndGap4LiftStmt : Prop :=
  ∀ z : ℝ × ℝ, z ∈ UnitSquare →
    let w := denseB1Lift z
    let wSwap := denseB1Swap w
    let wAvg : Fin 2 → Fin 5 → ℝ := fun i k => (w i k + wSwap i k) / 2
    (∀ p : Mat2 × ℝ, denseB1Eval (w 0) (w 1) p = bilinearSpec z p) ∧
    (∀ p : Mat2 × ℝ, denseB1Eval (wSwap 0) (wSwap 1) p = bilinearSpec z p) ∧
    (∀ wCand : Fin 2 → Fin 5 → ℝ,
      ((∑ i : Fin 2, ∑ k : Fin 5, (wAvg i k - w i k) ^ 2) +
        (∑ i : Fin 2, ∑ k : Fin 5, (wAvg i k - wSwap i k) ^ 2)) ≤
      ((∑ i : Fin 2, ∑ k : Fin 5, (wCand i k - w i k) ^ 2) +
        (∑ i : Fin 2, ∑ k : Fin 5, (wCand i k - wSwap i k) ^ 2))) ∧
    denseB1Eval (wAvg 0) (wAvg 1) (matZero, 1) = 0 ∧
    bilinearSpec z (matZero, 1) = (1 : ℝ) / 2 ∧
    InVoronoiLAPChamber denseB1Anchors 4 w

abbrev AttentionHeadGaugeScopeStmt : Prop :=
  (∀ {d : ℕ} (WQ WK M Minv : Matrix (Fin d) (Fin d) ℝ),
    M * Minv = 1 →
    ∀ q k : Fin d → ℝ,
      plainHeadLogit (WQ * M) (WK * Minv.transpose) q k = plainHeadLogit WQ WK q k) ∧
  (∀ {d : ℕ} (R WQ WK M Minv : Matrix (Fin d) (Fin d) ℝ),
    M * Minv = 1 → M * R = R * M →
    ∀ q k : Fin d → ℝ,
      ropeHeadLogit R (WQ * M) (WK * Minv.transpose) q k = ropeHeadLogit R WQ WK q k) ∧
  (let R : Matrix (Fin 2) (Fin 2) ℝ := ![![0, -1], ![1, 0]]
   let M : Matrix (Fin 2) (Fin 2) ℝ := ![![2, 0], ![0, 1]]
   let Minv : Matrix (Fin 2) (Fin 2) ℝ := ![![(1 : ℝ) / 2, 0], ![0, 1]]
   M * Minv = 1 ∧
   ropeHeadLogit R (1 * M) (1 * Minv.transpose) ![1, 0] ![0, 1] = -2 ∧
   ropeHeadLogit R 1 1 ![1, 0] ![0, 1] = -1) ∧
  (∀ {d : ℕ} (R WQ WK : Matrix (Fin d) (Fin d) ℝ) (q k : Fin d → ℝ),
    ropeHeadLogit R (-WQ) (-WK) q k = ropeHeadLogit R WQ WK q k ∧
    ((1 : ℝ) / 2) • WQ + ((1 : ℝ) / 2) • (-WQ) = 0)

abbrev NoContinuousS2QuotientSection2DStmt : Prop :=
  ¬ ∃ sel : (ℝ × ℝ) × (ℝ × ℝ) → (ℝ × ℝ) × (ℝ × ℝ),
    Continuous sel ∧
    (∀ u v : ℝ × ℝ, sel (u, v) = sel (v, u)) ∧
    (∀ u v : ℝ × ℝ, sel (u, v) = (u, v) ∨ sel (u, v) = (v, u))

end Muat.SymmetryCollapse
