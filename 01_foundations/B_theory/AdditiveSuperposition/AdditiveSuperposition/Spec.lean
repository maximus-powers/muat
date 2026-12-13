import Mathlib.Analysis.Calculus.Deriv.Basic
import ProbeTomography.Spec
import SymmetryCollapse.Spec

noncomputable section

namespace Muat.AdditiveSuperposition

open scoped BigOperators
open Muat.ProbeTomography
open Muat.SymmetryCollapse

def twoRayEdit (s_v q : ℝ) : ℝ × ℝ :=
  (1 + q, (1 + clip01 s_v) / (1 + q))

def sepB2Eval (rFilt cFilt : Fin 2 → ℝ) (p : Mat2 × ℝ) : ℝ :=
  let L :=
    rFilt 0 * p.1 0 0 * cFilt 0 + rFilt 0 * p.1 0 1 * cFilt 1 +
    rFilt 1 * p.1 1 0 * cFilt 0 + rFilt 1 * p.1 1 1 * cFilt 1
  (relu (L + p.2) + relu (L - p.2)) / 2

def bilinearSignedSpec (sgn : ℝ) (z : ℝ × ℝ) (p : Mat2 × ℝ) : ℝ :=
  let L := p.1 0 0 + z.2 * p.1 0 1 + z.1 * p.1 1 0 + sgn * z.1 * z.2 * p.1 1 1
  (relu (L + p.2) + relu (L - p.2)) / 2

def editOpAddX (z : ℝ × ℝ) : ℝ × ℝ := (z.1 + 1, z.2)

def editOpAddXToY (z : ℝ × ℝ) : ℝ × ℝ := (z.1, z.2 + z.1)

def editOpScale2 (x : ℝ) : ℝ := 2 * x

def editOpScale3 (x : ℝ) : ℝ := 3 * x

abbrev TwoRaySingleSubjectEditStmt : Prop :=
  (∀ (z : ℝ × ℝ) (q : ℝ), z ∈ UnitSquare → 0 ≤ q → q ≤ 1 →
    let w' := twoRayEdit (twoRayProbes (twoRaySpec z)).2 q
    twoRayGraph w' (1, 0) = q ∧
    (∀ x ∈ TwoRayD1, twoRayGraph w' x = twoRaySpec (q, z.2) x) ∧
    (∀ x ∈ TwoRayD2, twoRayGraph w' x = twoRaySpec z x)) ∧
  (∀ (z : ℝ × ℝ) (q s_v η : ℝ),
    z ∈ UnitSquare → 0 ≤ q → q ≤ 1 → 0 ≤ η → |s_v - z.2| ≤ η →
    let wNoisy := twoRayEdit s_v q
    (∀ x ∈ TwoRayD1, twoRayGraph wNoisy x = twoRaySpec (q, z.2) x) ∧
    (∀ x ∈ TwoRayD2, |twoRayGraph wNoisy x - twoRaySpec z x| ≤ η)) ∧
  (twoRayGraph (1, 2) (0, 1) = 1 ∧
   twoRayGraph (2, 2) (1, 0) = 1 ∧
   twoRayGraph (2, 2) (0, 1) = 3)

abbrev SeparableB2LinearEditPositiveControlStmt : Prop :=
  ∀ (z : ℝ × ℝ) (q : ℝ) (p : Mat2 × ℝ),
    let rOrig : Fin 2 → ℝ := ![1, z.1]
    let deltaR : Fin 2 → ℝ := ![0, q - z.1]
    let cOrig : Fin 2 → ℝ := ![1, z.2]
    sepB2Eval (fun i => rOrig i + deltaR i) cOrig p = bilinearSpec (q, z.2) p

abbrev BilinearDenseSingleSubjectEditStmt : Prop :=
  (∀ (z : ℝ × ℝ) (q : ℝ), z ∈ UnitSquare → 0 ≤ q → q ≤ 1 →
    let w' := denseB1Lift (q, (bilinearProbes (bilinearSpec z)).2)
    (∀ p ∈ BilinearDomain, denseB1Eval (w' 0) (w' 1) p = bilinearSpec (q, z.2) p) ∧
    (∀ p ∈ BilinearProtectedDomain, denseB1Eval (w' 0) (w' 1) p = bilinearSpec z p)) ∧
  (let wRaw : Fin 2 → Fin 5 → ℝ :=
     fun i k => denseB1Lift (0, 1) i k + (denseB1Lift (1, 0) i k - denseB1Lift (0, 0) i k)
   denseB1Eval (wRaw 0) (wRaw 1) (matUnit 1 1, 0) = 0 ∧
   bilinearSpec (1, 1) (matUnit 1 1, 0) = 1) ∧
  (∀ g : Mat2 × ℝ → ℝ,
    (∀ (X Y : Mat2) (t : ℝ),
      (∀ i j : Fin 2, (i, j) ≠ (1, 1) → X i j = Y i j) → g (X, t) = g (Y, t)) →
    ∃ p ∈ BilinearDomain, (1 : ℝ) / 2 ≤ |g p - bilinearSpec (1, 1) p|)

abbrev AxisOnlyInteractionNonIdentifiabilityStmt : Prop :=
  (∀ (z : ℝ × ℝ) (p : Mat2 × ℝ), (z.1 = 0 ∨ z.2 = 0) →
    bilinearSignedSpec 1 z p = bilinearSignedSpec (-1) z p) ∧
  (∀ z : ℝ × ℝ, z ∈ UnitSquare →
    bilinearProbes (bilinearSignedSpec 1 z) = z ∧
    bilinearProbes (bilinearSignedSpec (-1) z) = z) ∧
  (∀ g : Mat2 × ℝ → ℝ,
    (∃ p ∈ BilinearDomain, (1 : ℝ) / 2 ≤ |g p - bilinearSignedSpec 1 (1, 1) p|) ∨
    (∃ p ∈ BilinearDomain, (1 : ℝ) / 2 ≤ |g p - bilinearSignedSpec (-1) (1, 1) p|)) ∧
  (let jointProbe : Mat2 := fun i j => matUnit 0 0 i j + matUnit 1 1 i j
   bilinearSignedSpec 1 (1, 1) (jointProbe, 0) = 2 ∧
   bilinearSignedSpec 0 (1, 1) (jointProbe, 0) = 1 ∧
   bilinearSignedSpec (-1) (1, 1) (jointProbe, 0) = 0)

def coupledTwoRayGraph (a : ℝ) (x : ℝ × ℝ) : ℝ :=
  relu (a * (x.1 + x.2) - 1)

abbrev PreTuningJacobianCertificateStmt : Prop :=
  (∀ {k : ℕ} (Jtarget gProt : (Fin k → ℝ) → ℝ) (z₀ v : Fin k → ℝ)
    (φ' : ℝ → ℝ) (H α : ℝ),
    0 ≤ H → 0 < α →
    Jtarget (fun i => z₀ i + v i) - Jtarget z₀ ≥ α →
    (∀ t ∈ Set.Icc (0 : ℝ) 1,
      HasDerivAt (fun s : ℝ => gProt (fun i => z₀ i + s * v i)) (φ' t) t) →
    φ' 0 = 0 →
    (∀ t ∈ Set.Icc (0 : ℝ) 1, |φ' t - φ' 0| ≤ H * t * (∑ i : Fin k, (v i) ^ 2)) →
    Jtarget (fun i => z₀ i + v i) - Jtarget z₀ ≥ α ∧
    |gProt (fun i => z₀ i + v i) - gProt z₀| ≤ ((1 : ℝ) / 2) * H * (∑ i : Fin k, (v i) ^ 2)) ∧
  (∀ (z₀ : ℝ × ℝ) (α : ℝ),
    z₀ ∈ UnitSquare → 0 < α → z₀.1 + α ≤ 1 →
    (∀ x ∈ TwoRayD2, ∀ t ∈ Set.Icc (0 : ℝ) 1,
      HasDerivAt
        (fun s : ℝ => twoRayGraph (twoRayCompiler (z₀.1 + s * α, z₀.2)) x) 0 t) ∧
    twoRayGraph (twoRayCompiler (z₀.1 + α, z₀.2)) (1, 0) -
      twoRayGraph (twoRayCompiler z₀) (1, 0) = α ∧
    ∀ x ∈ TwoRayD2,
      |twoRayGraph (twoRayCompiler (z₀.1 + α, z₀.2)) x -
        twoRayGraph (twoRayCompiler z₀) x| = 0) ∧
  (∀ (u₀ α : ℝ),
    0 ≤ u₀ → 0 < α →
    coupledTwoRayGraph (1 + u₀ + α) (1, 0) - coupledTwoRayGraph (1 + u₀) (1, 0) = α ∧
    |coupledTwoRayGraph (1 + u₀ + α) (0, 1) - coupledTwoRayGraph (1 + u₀) (0, 1)| = α)

abbrev DualModeAndOrderedHistoryStmt : Prop :=
  (∀ {Θ Sig Behav : Type} (R : Θ → Behav) (S : Θ → Sig) (θ₁ θ₂ : Θ),
    (∀ a b, R a = R b → S a = S b) →
    θ₁ ≠ θ₂ → R θ₁ = R θ₂ →
    ¬ ∃ Dsig : Sig → Θ, Dsig (S θ₁) = θ₁ ∧ Dsig (S θ₂) = θ₂) ∧
  (∀ {n k : ℕ} (delta : (Fin n → ℝ) → (Fin k → ℝ) → (Fin n → ℝ)),
    (∀ θ, delta θ 0 = 0) →
    ∀ θ : Fin n → ℝ, (fun i => θ i + delta θ 0 i) = θ) ∧
  (editOpAddXToY (editOpAddX (0, 0)) = (1, 1) ∧
   editOpAddX (editOpAddXToY (0, 0)) = (1, 0) ∧
   editOpAddXToY (editOpAddX (0, 0)) ≠ editOpAddX (editOpAddXToY (0, 0))) ∧
  ((∀ x : ℝ, editOpScale3 (editOpScale2 x) = editOpScale2 (editOpScale3 x)) ∧
   editOpScale3 (editOpScale2 1) = 6 ∧
   1 + (editOpScale2 1 - 1) + (editOpScale3 1 - 1) = 4 ∧
   editOpScale3 (editOpScale2 1) ≠ 1 + (editOpScale2 1 - 1) + (editOpScale3 1 - 1)) ∧
  (∀ (δ₁ δ₂ z₀ : ℝ),
    let T₁ := fun z => z + δ₁
    let T₂ := fun z => z + δ₂
    T₂ (T₁ z₀) = z₀ + (T₁ z₀ - z₀) + (T₂ z₀ - z₀))

abbrev OptionalTwoSourceTransplantStmt : Prop :=
  ∀ zRec zDon : ℝ × ℝ, zRec ∈ UnitSquare → zDon ∈ UnitSquare →
    let q := (twoRayProbes (twoRaySpec zDon)).1
    let w' := twoRayEdit (twoRayProbes (twoRaySpec zRec)).2 q
    (∀ x ∈ TwoRayD1, twoRayGraph w' x = twoRaySpec (zDon.1, zRec.2) x) ∧
    (∀ x ∈ TwoRayD2, twoRayGraph w' x = twoRaySpec zRec x)

end Muat.AdditiveSuperposition
