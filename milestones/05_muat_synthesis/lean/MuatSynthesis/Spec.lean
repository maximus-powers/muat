import AdditiveSuperposition.Spec
import ComputeLeverage.Spec
import Mathlib.Order.Interval.Finset.Nat
import ProbeTomography.Spec
import SymmetryCollapse.Spec

noncomputable section

namespace Muat.Synthesis

open scoped BigOperators
open Muat.ProbeTomography
open Muat.SymmetryCollapse
open Muat.AdditiveSuperposition

def reluHingeInterp (f : ℝ → ℝ) (a h : ℝ) (K : ℕ) (x : ℝ) : ℝ :=
  let knot := fun k : ℕ => a + (k : ℝ) * h
  let slope := fun k : ℕ => (f (knot (k + 1)) - f (knot k)) / h
  f a + slope 0 * (x - a) +
    ∑ k ∈ Finset.Ico 1 K, (slope k - slope (k - 1)) * relu (x - knot k)

def reluSquareSpline (m : ℕ) (s : ℝ) : ℝ :=
  reluHingeInterp (fun t => t ^ 2) (-1) (1 / (m : ℝ)) (3 * m) s

def reluMulSpline (m : ℕ) (x y : ℝ) : ℝ :=
  (reluSquareSpline m (x + y) - reluSquareSpline m (x - y)) / 4

def reluRecipSpline (m : ℕ) (a : ℝ) : ℝ :=
  reluHingeInterp (fun t => 1 / t) 1 (1 / (m : ℝ)) m a

def twoRayReLUMetaDecoder (m : ℕ) (sProbes : ℝ × ℝ) (q : ℝ) : ℝ × ℝ :=
  let vHat := clip01 sProbes.2
  let a' := 1 + q
  let invHat := reluRecipSpline m a'
  let bHat := invHat + reluMulSpline m vHat invHat
  (a', bHat)

def bilinearReLUMetaDecoder (m : ℕ) (sProbes : ℝ × ℝ) (q : ℝ) : Fin 2 → Fin 5 → ℝ :=
  let vHat := clip01 sProbes.2
  let qvHat := reluMulSpline m q vHat
  ![![1, vHat, q, qvHat, 1], ![1, vHat, q, qvHat, -1]]

def widthOneShallowReLU (c₀ wOut bIn : ℝ) (n : Fin 5 → ℝ) (p : Mat2 × ℝ) : ℝ :=
  let dot5 :=
    n 0 * p.1 0 0 + n 1 * p.1 0 1 + n 2 * p.1 1 0 + n 3 * p.1 1 1 + n 4 * p.2
  c₀ + wOut * relu (dot5 + bIn)

abbrev ReLUSplineCircuitAccuracyStmt : Prop :=
  ∀ m : ℕ, 1 ≤ m →
    (Finset.Ico 1 (3 * m)).card = 3 * m - 1 ∧
    (Finset.Ico 1 m).card = m - 1 ∧
    (∀ s : ℝ, -1 ≤ s → s ≤ 2 →
      0 ≤ reluSquareSpline m s - s ^ 2 ∧
      reluSquareSpline m s - s ^ 2 ≤ 1 / (4 * (m : ℝ) ^ 2)) ∧
    (∀ a : ℝ, 1 ≤ a → a ≤ 2 →
      (1 : ℝ) / 2 ≤ reluRecipSpline m a ∧
      reluRecipSpline m a ≤ 1 ∧
      0 ≤ reluRecipSpline m a - 1 / a ∧
      reluRecipSpline m a - 1 / a ≤ 1 / (4 * (m : ℝ) ^ 2))

abbrev MuatDualWitnessSynthesisStmt : Prop :=
  ∀ (m : ℕ) (η : ℝ), 1 ≤ m → 0 ≤ η →
    (∀ (z : ℝ × ℝ) (δ₁ δ₂ q : ℝ),
      z ∈ UnitSquare → 0 ≤ q → q ≤ 1 → |δ₂| ≤ η →
      let sMeas := twoRayProbes (twoRaySpec z)
      let sNoisy := (sMeas.1 + δ₁, sMeas.2 + δ₂)
      let wHat := twoRayReLUMetaDecoder m sNoisy q
      (∀ x ∈ TwoRayD1, twoRayGraph wHat x = twoRaySpec (q, z.2) x) ∧
      (∀ x ∈ TwoRayD2,
        |twoRayGraph wHat x - twoRaySpec z x| ≤ η + 5 / (4 * (m : ℝ) ^ 2)) ∧
      (∀ x ∈ TwoRayDomain,
        |twoRayGraph wHat x - twoRaySpec (q, z.2) x| ≤ η + 5 / (4 * (m : ℝ) ^ 2))) ∧
    (∀ (z : ℝ × ℝ) (δ₁ δ₂ q : ℝ),
      z ∈ UnitSquare → 0 ≤ q → q ≤ 1 → |δ₂| ≤ η →
      let sMeas := bilinearProbes (bilinearSpec z)
      let sNoisy := (sMeas.1 + δ₁, sMeas.2 + δ₂)
      let wHat := bilinearReLUMetaDecoder m sNoisy q
      InVoronoiLAPChamber denseB1Anchors 4 wHat ∧
      (∀ p ∈ BilinearDomain,
        |denseB1Eval (wHat 0) (wHat 1) p - bilinearSpec (q, z.2) p| ≤
          2 * η + 1 / (8 * (m : ℝ) ^ 2)) ∧
      (∀ p ∈ BilinearProtectedDomain,
        |denseB1Eval (wHat 0) (wHat 1) p - bilinearSpec z p| ≤ η)) ∧
    (∀ (z : ℝ × ℝ) (δ₁ δ₂ : ℝ),
      z ∈ UnitSquare → |δ₁| ≤ η → |δ₂| ≤ η →
      let sMeas := bilinearProbes (bilinearSpec z)
      let sNoisy := (sMeas.1 + δ₁, sMeas.2 + δ₂)
      let wCopy := bilinearReLUMetaDecoder m sNoisy (clip01 sNoisy.1)
      ∀ p ∈ BilinearDomain,
        |denseB1Eval (wCopy 0) (wCopy 1) p - bilinearSpec z p| ≤
          4 * η + 1 / (8 * (m : ℝ) ^ 2))

abbrev Witness2WidthOneCapacityFloorStmt : Prop :=
  ∀ (z : ℝ × ℝ) (c₀ wOut bIn : ℝ) (n : Fin 5 → ℝ),
    z ∈ UnitSquare →
    ∃ p ∈ BilinearDomain,
      (1 : ℝ) / 4 ≤ |widthOneShallowReLU c₀ wOut bIn n p - bilinearSpec z p|

abbrev DiscreteQuantizedTargetFloorStmt : Prop :=
  ∀ {Θdisc : Type} [TopologicalSpace Θdisc] [DiscreteTopology Θdisc]
    (Dquant : ℝ × ℝ → Θdisc) (Rdisc : Θdisc → (ℝ × ℝ → ℝ)),
    Continuous Dquant →
    (∀ z₁ ∈ UnitSquare, ∀ z₂ ∈ UnitSquare, Dquant z₁ = Dquant z₂) ∧
    (∃ z ∈ UnitSquare, ∃ x ∈ TwoRayDomain,
      (1 : ℝ) / 2 ≤ |Rdisc (Dquant z) x - twoRaySpec z x|)

abbrev MuatBoundaryTaxonomyStmt : Prop :=
  FiberRadiusPointwiseLowerBoundStmt ∧
  FiberRadiusExtremumStmt ∧
  OneScalarSquareLowerBoundStmt ∧
  DropSmoothnessSpikeStmt ∧
  AxisOnlyInteractionNonIdentifiabilityStmt ∧
  Witness2WidthOneCapacityFloorStmt ∧
  DiscreteQuantizedTargetFloorStmt ∧
  PairwiseAnchorMarginRefutedD3Stmt ∧
  DualModeAndOrderedHistoryStmt

end Muat.Synthesis
