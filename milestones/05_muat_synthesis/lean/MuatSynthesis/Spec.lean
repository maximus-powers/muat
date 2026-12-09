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
  reluHingeInterp (fun t => t ^ 2) (-1) (1 / (m : ℝ)) (4 * m) s

def reluMulSpline (m : ℕ) (x y : ℝ) : ℝ :=
  (reluSquareSpline m (x + y) - reluSquareSpline m (x - y)) / 4

def reluRecipSpline (m : ℕ) (a : ℝ) : ℝ :=
  reluHingeInterp (fun t => 1 / t) 1 (1 / (m : ℝ)) m a

def twoRayReLUMetaDecoder (m : ℕ) (sProbes : ℝ × ℝ) (q : ℝ) : ℝ × ℝ :=
  let vHat := clip01 sProbes.2
  let a' := 1 + q
  let invHat := reluRecipSpline m a'
  let bHat := reluMulSpline m (1 + vHat) invHat
  (a', bHat)

def bilinearReLUMetaDecoder (m : ℕ) (sProbes : ℝ × ℝ) (q : ℝ) : Fin 2 → Fin 5 → ℝ :=
  let vHat := clip01 sProbes.2
  let qvHat := reluMulSpline m q vHat
  ![![1, vHat, q, qvHat, 1], ![1, vHat, q, qvHat, -1]]

abbrev ReLUSplineCircuitAccuracyStmt : Prop :=
  ∀ m : ℕ, 1 ≤ m →
    (∀ s : ℝ, -1 ≤ s → s ≤ 3 →
      0 ≤ reluSquareSpline m s - s ^ 2 ∧
      reluSquareSpline m s - s ^ 2 ≤ 1 / (4 * (m : ℝ) ^ 2)) ∧
    (∀ a : ℝ, 1 ≤ a → a ≤ 2 →
      0 ≤ reluRecipSpline m a - 1 / a ∧
      reluRecipSpline m a - 1 / a ≤ 1 / (4 * (m : ℝ) ^ 2))

abbrev MuatDualWitnessSynthesisStmt : Prop :=
  ∀ (m : ℕ) (η : ℝ), 1 ≤ m → 0 ≤ η →
    (∀ (z s : ℝ × ℝ) (q : ℝ),
      z ∈ UnitSquare → 0 ≤ q → q ≤ 1 →
      |s.1 - z.1| ≤ η → |s.2 - z.2| ≤ η →
      let wHat := twoRayReLUMetaDecoder m s q
      (∀ x ∈ TwoRayD1, twoRayGraph wHat x = twoRaySpec (q, z.2) x) ∧
      (∀ x ∈ TwoRayD2,
        |twoRayGraph wHat x - twoRaySpec z x| ≤ η + 5 / (4 * (m : ℝ) ^ 2)) ∧
      (∀ x ∈ TwoRayDomain,
        |twoRayGraph wHat x - twoRaySpec (q, z.2) x| ≤ η + 5 / (4 * (m : ℝ) ^ 2))) ∧
    (∀ (z s : ℝ × ℝ) (q : ℝ),
      z ∈ UnitSquare → 0 ≤ q → q ≤ 1 →
      |s.1 - z.1| ≤ η → |s.2 - z.2| ≤ η →
      let wHat := bilinearReLUMetaDecoder m s q
      InVoronoiLAPChamber denseB1Anchors 4 wHat ∧
      (∀ p ∈ BilinearDomain,
        |denseB1Eval (wHat 0) (wHat 1) p - bilinearSpec (q, z.2) p| ≤
          4 * η + 1 / (8 * (m : ℝ) ^ 2)) ∧
      (∀ p ∈ BilinearProtectedDomain,
        |denseB1Eval (wHat 0) (wHat 1) p - bilinearSpec z p| ≤ η))

abbrev MuatBoundaryTaxonomyStmt : Prop :=
  FiberRadiusPointwiseLowerBoundStmt ∧
  OneScalarSquareLowerBoundStmt ∧
  AxisOnlyInteractionNonIdentifiabilityStmt ∧
  PairwiseAnchorMarginRefutedD3Stmt ∧
  DualModeAndOrderedHistoryStmt

end Muat.Synthesis
