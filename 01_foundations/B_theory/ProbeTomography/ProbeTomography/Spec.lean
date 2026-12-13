import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Module.LinearMap.Defs
import Mathlib.Algebra.Module.Pi
import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Data.Fin.VecNotation
import Mathlib.Data.Fintype.Perm
import Mathlib.Data.Real.Basic
import Mathlib.Data.Set.Basic
import Mathlib.GroupTheory.GroupAction.Defs
import Mathlib.Topology.MetricSpace.Pseudo.Defs

noncomputable section

namespace Muat.ProbeTomography

open scoped BigOperators

def relu (x : ℝ) : ℝ := max 0 x

def clip01 (x : ℝ) : ℝ := max 0 (min 1 x)

def dotVec {n : ℕ} (u v : Fin n → ℝ) : ℝ :=
  ∑ i : Fin n, u i * v i

def l1NormVec {n : ℕ} (u : Fin n → ℝ) : ℝ :=
  ∑ i : Fin n, |u i|

structure RealizationSys (Θ G Behav : Type*) [Group G] [MulAction G Θ] where
  realize : Θ → Behav
  gauge_invariant : ∀ (g : G) (θ : Θ), realize (g • θ) = realize θ

def probeSignature {X Y : Type*} {M : ℕ} (probes : Fin M → X) (φ : Y → ℝ)
    (f : X → Y) : Fin M → ℝ :=
  fun i => φ (f (probes i))

def ImplFiber {Θ S : Type*} (adm : Set Θ) (obs : Θ → S) (dS : S → S → ℝ)
    (η : ℝ) (s : S) : Set Θ :=
  {θ | θ ∈ adm ∧ dS (obs θ) s ≤ η}

def UnitSquare : Set (ℝ × ℝ) :=
  {z | 0 ≤ z.1 ∧ z.1 ≤ 1 ∧ 0 ≤ z.2 ∧ z.2 ≤ 1}

def TwoRayD1 : Set (ℝ × ℝ) :=
  {x | 0 ≤ x.1 ∧ x.1 ≤ 1 ∧ x.2 = 0}

def TwoRayD2 : Set (ℝ × ℝ) :=
  {x | x.1 = 0 ∧ 0 ≤ x.2 ∧ x.2 ≤ 1}

def TwoRayDomain : Set (ℝ × ℝ) :=
  TwoRayD1 ∪ TwoRayD2

def twoRayGraph (w : ℝ × ℝ) (x : ℝ × ℝ) : ℝ :=
  relu (w.1 * (x.1 + w.2 * x.2) - 1)

def twoRayCompiler (z : ℝ × ℝ) : ℝ × ℝ :=
  (1 + z.1, (1 + z.2) / (1 + z.1))

def twoRaySpec (z : ℝ × ℝ) (x : ℝ × ℝ) : ℝ :=
  relu ((1 + z.1) * x.1 + (1 + z.2) * x.2 - 1)

def twoRayProbes (f : ℝ × ℝ → ℝ) : ℝ × ℝ :=
  (f (1, 0), f (0, 1))

abbrev Mat2 := Fin 2 → Fin 2 → ℝ

def matUnit (i₀ j₀ : Fin 2) : Mat2 :=
  fun i j => if i = i₀ ∧ j = j₀ then 1 else 0

def matZero : Mat2 :=
  fun _ _ => 0

def BilinearDomain : Set (Mat2 × ℝ) :=
  {p | (∀ i j : Fin 2, |p.1 i j| ≤ 1) ∧ |p.2| ≤ 1}

def BilinearProtectedDomain : Set (Mat2 × ℝ) :=
  {p | p ∈ BilinearDomain ∧ p.1 1 0 = 0 ∧ p.1 1 1 = 0}

def bilinearL (z : ℝ × ℝ) (X : Mat2) : ℝ :=
  X 0 0 + z.2 * X 0 1 + z.1 * X 1 0 + z.1 * z.2 * X 1 1

def bilinearSpec (z : ℝ × ℝ) (p : Mat2 × ℝ) : ℝ :=
  (relu (bilinearL z p.1 + p.2) + relu (bilinearL z p.1 - p.2)) / 2

def bilinearProbes (f : Mat2 × ℝ → ℝ) : ℝ × ℝ :=
  (f (matUnit 1 0, 0), f (matUnit 0 1, 0))

def singleUnitKOEffect {d : ℕ} (outW : Fin d → ℝ) (units : Fin d → ℝ → ℝ)
    (i : Fin d) (x : ℝ) : ℝ :=
  (∑ j : Fin d, outW j * units j x) -
    (∑ j : Fin d, (if j = i then 0 else outW j) * units j x)

def singleUnitKOSqSum {d : ℕ} (outW : Fin d → ℝ) (units : Fin d → ℝ → ℝ)
    (x : ℝ) : ℝ :=
  ∑ i : Fin d, (singleUnitKOEffect outW units i x) ^ 2

def evalAttr {d M : ℕ} (contrib : Fin d → Fin M → ℝ)
    (φ : (Fin M → ℝ) → ℝ) : ℝ :=
  ∑ i : Fin d,
    let m := l1NormVec (contrib i)
    if m = 0 then 0 else m * φ (fun j => contrib i j / m)

def max2Agg (h : Fin 3 → ℝ) : ℝ :=
  max (h 0) (h 1)

def max3Agg (h : Fin 3 → ℝ) : ℝ :=
  max (max (h 0) (h 1)) (h 2)

def maskSingle3 (i : Fin 3) (h : Fin 3 → ℝ) : Fin 3 → ℝ :=
  fun k => if k = i then 0 else h k

def maskPair3 (i j : Fin 3) (h : Fin 3 → ℝ) : Fin 3 → ℝ :=
  fun k => if k = i ∨ k = j then 0 else h k

def pairKOSqSum3 (agg : (Fin 3 → ℝ) → ℝ) (h : Fin 3 → ℝ) : ℝ :=
  ((∑ i : Fin 3, ∑ j : Fin 3,
    if i ≠ j then (agg h - agg (maskPair3 i j h)) ^ 2 else 0)) / 2

def fiberWorstErr {ΘA ΘB Behav : Type} [PseudoMetricSpace Behav]
    (H : Set ΘA) (RA : ΘA → Behav) (RB : ΘB → Behav) (Ta : Behav → Behav)
    (w : ΘB) : ℝ :=
  sSup {r : ℝ | ∃ θ ∈ H, r = dist (RB w) (Ta (RA θ))}

def fiberTargetDiam {ΘA Behav : Type} [PseudoMetricSpace Behav]
    (H : Set ΘA) (RA : ΘA → Behav) (Ta : Behav → Behav) : ℝ :=
  sSup {r : ℝ | ∃ θ₁ ∈ H, ∃ θ₂ ∈ H, r = dist (Ta (RA θ₁)) (Ta (RA θ₂))}

abbrev ProbeGaugeAndCrossArchInvariantStmt : Prop :=
  ∀ {X Y G₁ Θ₁ G₂ Θ₂ : Type} [Group G₁] [MulAction G₁ Θ₁] [Group G₂] [MulAction G₂ Θ₂]
    (A₁ : RealizationSys Θ₁ G₁ (X → Y)) (A₂ : RealizationSys Θ₂ G₂ (X → Y))
    {M : ℕ} (probes : Fin M → X) (φ : Y → ℝ)
    (w₁ : Θ₁) (w₂ : Θ₂) (g₁ : G₁),
    A₁.realize w₁ = A₂.realize w₂ →
    probeSignature probes φ (A₁.realize (g₁ • w₁)) =
      probeSignature probes φ (A₂.realize w₂)

abbrev FiberRadiusPointwiseLowerBoundStmt : Prop :=
  ∀ {ΘA ΘB S Behav : Type} [PseudoMetricSpace Behav]
    (adm : Set ΘA) (obs : ΘA → S) (dS : S → S → ℝ) (η : ℝ) (s : S)
    (RA : ΘA → Behav) (RB : ΘB → Behav) (Ta : Behav → Behav)
    (θ₁ θ₂ : ΘA),
    θ₁ ∈ ImplFiber adm obs dS η s →
    θ₂ ∈ ImplFiber adm obs dS η s →
    ∀ w : ΘB,
      dist (Ta (RA θ₁)) (Ta (RA θ₂)) / 2 ≤
        max (dist (RB w) (Ta (RA θ₁))) (dist (RB w) (Ta (RA θ₂)))

abbrev FiberRadiusExtremumStmt : Prop :=
  ∀ {ΘA ΘB S Behav : Type} [PseudoMetricSpace Behav] [Nonempty ΘB]
    (adm : Set ΘA) (obs : ΘA → S) (dS : S → S → ℝ) (η : ℝ) (s : S)
    (RA : ΘA → Behav) (RB : ΘB → Behav) (Ta : Behav → Behav),
    let H := ImplFiber adm obs dS η s
    H.Nonempty →
    (∃ B : ℝ, ∀ θ₁ ∈ H, ∀ θ₂ ∈ H, dist (Ta (RA θ₁)) (Ta (RA θ₂)) ≤ B) →
    fiberTargetDiam H RA Ta / 2 ≤
      sInf {e : ℝ | ∃ w : ΘB, e = fiberWorstErr H RA RB Ta w}

abbrev LipschitzFillDistanceBoundStmt : Prop :=
  ∀ {X : Type} [PseudoMetricSpace X] {M : ℕ}
    (D : Set X) (probes : Fin M → X) (f g : X → ℝ) (L h εSamp : ℝ),
    0 ≤ L → 0 ≤ h → 0 ≤ εSamp →
    (∀ x y : X, |f x - f y| ≤ L * dist x y) →
    (∀ x y : X, |g x - g y| ≤ L * dist x y) →
    (∀ x ∈ D, ∃ i : Fin M, dist x (probes i) ≤ h) →
    (∀ i : Fin M, |f (probes i) - g (probes i)| ≤ εSamp) →
    ∀ x ∈ D, |f x - g x| ≤ εSamp + 2 * L * h

abbrev ProbeLowerBoundCollisionStmt : Prop :=
  ∀ {M k : ℕ}, M < k →
    ∀ E : (Fin k → ℝ) →ₗ[ℝ] (Fin M → ℝ),
      ∃ c₁ c₂ : Fin k → ℝ, c₁ ≠ c₂ ∧ E c₁ = E c₂

abbrev CollinearProbeCollisionStmt : Prop :=
  let probes : Fin 2 → ℝ × ℝ := ![(1, 0), (2, 0)]
  let linModel : ℝ × ℝ → (ℝ × ℝ → ℝ) := fun z x => z.1 * x.1 + z.2 * x.2
  ∃ z₁ z₂ : ℝ × ℝ,
    z₁ ∈ UnitSquare ∧ z₂ ∈ UnitSquare ∧
    max |z₁.1 - z₂.1| |z₁.2 - z₂.2| = 1 ∧
    probeSignature probes id (linModel z₁) = probeSignature probes id (linModel z₂)

abbrev TwoRayExactGeometryStmt : Prop :=
  ∀ z z' : ℝ × ℝ, z ∈ UnitSquare → z' ∈ UnitSquare →
    twoRayProbes (twoRaySpec z) = z ∧
    (∀ x ∈ TwoRayDomain, twoRayGraph (twoRayCompiler z) x = twoRaySpec z x) ∧
    (∀ x ∈ TwoRayDomain, |twoRaySpec z x - twoRaySpec z' x| ≤ max |z.1 - z'.1| |z.2 - z'.2|) ∧
    (∃ x ∈ TwoRayDomain, |twoRaySpec z x - twoRaySpec z' x| = max |z.1 - z'.1| |z.2 - z'.2|)

abbrev BilinearBiLipschitzAndNoiseStmt : Prop :=
  ∀ z z' : ℝ × ℝ, z ∈ UnitSquare → z' ∈ UnitSquare →
    bilinearProbes (bilinearSpec z) = z ∧
    (∃ p ∈ BilinearDomain,
      max |z.1 - z'.1| |z.2 - z'.2| ≤ |bilinearSpec z p - bilinearSpec z' p|) ∧
    (∀ p ∈ BilinearDomain,
      |bilinearSpec z p - bilinearSpec z' p| ≤ 4 * max |z.1 - z'.1| |z.2 - z'.2|) ∧
    (∀ (s : ℝ × ℝ) (η : ℝ), 0 ≤ η → |s.1 - z.1| ≤ η → |s.2 - z.2| ≤ η →
      ∀ p ∈ BilinearDomain,
        |bilinearSpec (clip01 s.1, clip01 s.2) p - bilinearSpec z p| ≤ 4 * η)

abbrev OneScalarSquareLowerBoundStmt : Prop :=
  ∀ obs : ℝ × ℝ → ℝ, Continuous obs →
    ∃ z₁ z₂ : ℝ × ℝ,
      z₁ ∈ UnitSquare ∧ z₂ ∈ UnitSquare ∧
      obs z₁ = obs z₂ ∧
      max |z₁.1 - z₂.1| |z₁.2 - z₂.2| = 1 ∧
      ∀ g : Mat2 × ℝ → ℝ,
        (∃ p ∈ BilinearDomain, (1 : ℝ) / 2 ≤ |g p - bilinearSpec z₁ p|) ∨
        (∃ p ∈ BilinearDomain, (1 : ℝ) / 2 ≤ |g p - bilinearSpec z₂ p|)

abbrev FixedGraphKnockoutLadderStmt : Prop :=
  let wEven : Fin 2 → ℝ := ![(1 : ℝ) / 2, (1 : ℝ) / 2]
  let wSkew : Fin 2 → ℝ := ![(1 : ℝ) / 4, (3 : ℝ) / 4]
  let u2 : Fin 2 → ℝ → ℝ := fun _ x => relu x
  let ioRealize : (Fin 2 → ℝ) → (ℝ → ℝ) := fun w x => ∑ i : Fin 2, w i * u2 i x
  let maxSingleKO1 : (Fin 2 → ℝ) → ℝ :=
    fun w => max |singleUnitKOEffect w u2 0 1| |singleUnitKOEffect w u2 1 1|
  let ch3 : ℝ → Fin 3 → ℝ := fun x _ => relu x
  ioRealize wEven = ioRealize wSkew ∧
  singleUnitKOSqSum wEven u2 1 = (1 : ℝ) / 2 ∧
  singleUnitKOSqSum wSkew u2 1 = (5 : ℝ) / 8 ∧
  maxSingleKO1 wEven = (1 : ℝ) / 2 ∧
  maxSingleKO1 wSkew = (3 : ℝ) / 4 ∧
  (∀ {S : Type} (obsBB : (ℝ → ℝ) → S) (pred : S → ℝ),
    (1 : ℝ) / 8 ≤
      max |pred (obsBB (ioRealize wEven)) - maxSingleKO1 wEven|
          |pred (obsBB (ioRealize wSkew)) - maxSingleKO1 wSkew|) ∧
  (∀ (α : Fin 2 → ℝ), (∀ i, 0 < α i) →
    singleUnitKOSqSum (fun i => wSkew i / α i) (fun i x => α i * u2 i x) 1 = (5 : ℝ) / 8) ∧
  (∀ x : ℝ, max2Agg (ch3 x) = max3Agg (ch3 x)) ∧
  (∀ (i : Fin 3) (x : ℝ),
    max2Agg (ch3 x) - max2Agg (maskSingle3 i (ch3 x)) = 0 ∧
    max3Agg (ch3 x) - max3Agg (maskSingle3 i (ch3 x)) = 0) ∧
  (max2Agg (ch3 1) - max2Agg (maskPair3 0 1 (ch3 1)) = 1 ∧
   max2Agg (ch3 1) - max2Agg (maskPair3 0 2 (ch3 1)) = 0 ∧
   max2Agg (ch3 1) - max2Agg (maskPair3 1 2 (ch3 1)) = 0 ∧
   (∀ i j : Fin 3, i < j → max3Agg (ch3 1) - max3Agg (maskPair3 i j (ch3 1)) = 0) ∧
   pairKOSqSum3 max2Agg (ch3 1) = 1 ∧
   pairKOSqSum3 max3Agg (ch3 1) = 0 ∧
   (∀ (agg : (Fin 3 → ℝ) → ℝ) (h : Fin 3 → ℝ) (π : Equiv.Perm (Fin 3)),
     pairKOSqSum3 (fun y => agg (fun k => y (π k))) (fun k => h (π.symm k)) =
       pairKOSqSum3 agg h))

abbrev CollinearSplitScopeStmt : Prop :=
  let cEven : Fin 2 → Fin 1 → ℝ := fun i _ => (![(1 : ℝ) / 2, (1 : ℝ) / 2] : Fin 2 → ℝ) i
  let cSkew : Fin 2 → Fin 1 → ℝ := fun i _ => (![(1 : ℝ) / 4, (3 : ℝ) / 4] : Fin 2 → ℝ) i
  let cFour : Fin 4 → Fin 1 → ℝ := fun _ _ => (1 : ℝ) / 4
  let probes3 : Fin 3 → ℝ := ![-1, 0, 1]
  let uRamp : Fin 2 → ℝ → ℝ := ![fun x => relu (x + 1), fun x => relu (1 - x)]
  let uConst : Fin 1 → ℝ → ℝ := ![fun _ => 2 * relu 1]
  let cRamp : Fin 2 → Fin 3 → ℝ := fun i j => uRamp i (probes3 j)
  let cConst : Fin 1 → Fin 3 → ℝ := fun i j => uConst i (probes3 j)
  (∀ {M : ℕ} (c : Fin M → ℝ) (α β : ℝ) (φ : (Fin M → ℝ) → ℝ),
    0 ≤ α → 0 ≤ β → α + β = 1 →
    evalAttr (![fun j => α * c j, fun j => β * c j]) φ = evalAttr (![c]) φ) ∧
  (∀ φ : (Fin 1 → ℝ) → ℝ,
    evalAttr cEven φ = evalAttr cFour φ ∧ evalAttr cSkew φ = evalAttr cFour φ) ∧
  (∀ x : ℝ, -1 ≤ x → x ≤ 1 → (∑ i : Fin 2, uRamp i x) = (∑ i : Fin 1, uConst i x)) ∧
  (∃ φ : (Fin 3 → ℝ) → ℝ, evalAttr cRamp φ ≠ evalAttr cConst φ)

abbrev DropSmoothnessSpikeStmt : Prop :=
  ∀ {X : Type} [DecidableEq X] {M : ℕ} (probes : Fin M → X) (x_star : X),
    (∀ i : Fin M, probes i ≠ x_star) →
    ∃ f_clean f_spike : X → ℝ,
      probeSignature probes id f_clean = probeSignature probes id f_spike ∧
      |f_spike x_star - f_clean x_star| = 1

end Muat.ProbeTomography
