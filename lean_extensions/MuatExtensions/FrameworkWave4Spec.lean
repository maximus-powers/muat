import Mathlib.Data.Fin.VecNotation
import Mathlib.Data.Fintype.Prod
import Mathlib.Data.ZMod.Basic
import MuatExtensions.FrameworkWave3Spec

noncomputable section

namespace Muat.Extensions

open scoped BigOperators

def finiteTV {α : Type} [Fintype α] (p q : α → ℝ) : ℝ :=
  (∑ x : α, |p x - q x|) / 2

def twoLevelPolicy {G C : ℕ} (a : Fin G → ℝ) (r : Fin G → Fin C → ℝ)
    (gc : Fin G × Fin C) : ℝ :=
  a gc.1 * r gc.1 gc.2

def siblingPromptScore {K : ℕ} (a b c d : Fin K) : ℝ :=
  ((if c = a then (1 : ℝ) else 0) + (if d = b then (1 : ℝ) else 0) -
    (if c = b then (1 : ℝ) else 0) - (if d = a then (1 : ℝ) else 0)) / 2

def disagreeFinset {N K : ℕ} (u v : Fin N → Fin K) : Finset (Fin N) :=
  Finset.univ.filter (fun i : Fin N => u i ≠ v i)

def weightedMass {N : ℕ} (w : Fin N → ℝ) (S : Finset (Fin N)) : ℝ :=
  ∑ i ∈ S, w i

def weightedSiblingRetention {N K : ℕ} (w : Fin N → ℝ) (S : Finset (Fin N))
    (a b c d : Fin N → Fin K) : ℝ :=
  (∑ i ∈ S, w i * siblingPromptScore (a i) (b i) (c i) (d i)) / weightedMass w S

def l2DiffSq {K : ℕ} (p q : Fin K → ℝ) : ℝ :=
  ∑ k : Fin K, (p k - q k) ^ 2

def jointKeyRespCount {M Nkey K : ℕ} (keys : Fin M → Fin Nkey) (resps : Fin M → Fin K)
    (a : Fin Nkey) (r : Fin K) : ℕ :=
  (Finset.univ.filter (fun t : Fin M => keys t = a ∧ resps t = r)).card

def marginalCount {M L : ℕ} (xs : Fin M → Fin L) (v : Fin L) : ℕ :=
  (Finset.univ.filter (fun t : Fin M => xs t = v)).card

def oneHotBin (b : Bool) : Fin 2 → ℝ :=
  if b then ![0, 1] else ![1, 0]

def f3Dot {d : ℕ} (theta x : Fin d → ZMod 3) : ZMod 3 :=
  ∑ j : Fin d, theta j * x j

def s1AffinePayloadVec (p0 p1 p2 p3 : ZMod 3) : Fin 5 → ZMod 3 :=
  ![1, p0, p1, p2, p3]

def s1FivePayloadQueries : Fin 5 → Fin 5 → ZMod 3 :=
  ![![1, 0, 0, 0, 0],
    ![1, 1, 0, 0, 0],
    ![1, 0, 1, 0, 0],
    ![1, 0, 0, 1, 0],
    ![1, 0, 0, 0, 1]]

def s1FourRestrictedQueries : Fin 4 → Fin 5 → ZMod 3 :=
  ![![1, 0, 0, 0, 0],
    ![1, 1, 0, 0, 0],
    ![1, 0, 1, 0, 0],
    ![1, 0, 0, 1, 0]]

def s1FactCoeffVec : Fin 5 → ZMod 3 :=
  ![0, 1, 2, 0, 1]

abbrev HierarchicalTwoLevelPolicyTotalVariationDecompositionStmt : Prop :=
  (∀ {G C : ℕ} (a b : Fin G → ℝ) (r s : Fin G → Fin C → ℝ),
    (∀ g : Fin G, 0 ≤ a g) →
    (∑ g : Fin G, a g) = 1 →
    (∀ g : Fin G, 0 ≤ b g) →
    (∑ g : Fin G, b g) = 1 →
    (∀ (g : Fin G) (c : Fin C), 0 ≤ r g c) →
    (∀ g : Fin G, (∑ c : Fin C, r g c) = 1) →
    (∀ (g : Fin G) (c : Fin C), 0 ≤ s g c) →
    (∀ g : Fin G, (∑ c : Fin C, s g c) = 1) →
    (∀ gc : Fin G × Fin C, 0 ≤ twoLevelPolicy a r gc) ∧
    (∑ gc : Fin G × Fin C, twoLevelPolicy a r gc) = 1 ∧
    finiteTV a b ≤ finiteTV (twoLevelPolicy a r) (twoLevelPolicy b s) ∧
    finiteTV (twoLevelPolicy a r) (twoLevelPolicy b s) ≤
      finiteTV a b + ∑ g : Fin G, min (a g) (b g) * finiteTV (r g) (s g)) ∧
  (∀ {G C : ℕ} (a : Fin G → ℝ) (r s : Fin G → Fin C → ℝ),
    (∀ g : Fin G, 0 ≤ a g) →
    (∑ g : Fin G, a g) = 1 →
    finiteTV a a = 0 ∧
    finiteTV (twoLevelPolicy a r) (twoLevelPolicy a s) =
      ∑ g : Fin G, a g * finiteTV (r g) (s g)) ∧
  ((0 : ℝ) < (1 : ℝ) / 2 ∧
    ((1 : ℝ) / 2) + ((1 : ℝ) / 2) = 1 ∧
    ∀ (a : Fin 2 → ℝ),
      0 < a 0 →
      0 < a 1 →
      a 0 + a 1 = 1 →
      let rSwap : Fin 2 → Fin 2 → ℝ := fun _ => ![1, 0]
      let sSwap : Fin 2 → Fin 2 → ℝ := fun _ => ![0, 1]
      (∀ (g : Fin 2) (c : Fin 2), 0 ≤ rSwap g c ∧ 0 ≤ sSwap g c) ∧
      (∀ g : Fin 2, (∑ c : Fin 2, rSwap g c) = 1 ∧ (∑ c : Fin 2, sSwap g c) = 1) ∧
      finiteTV a a = 0 ∧
      finiteTV (twoLevelPolicy a rSwap) (twoLevelPolicy a sSwap) = 1)

abbrev SiblingRetentionDenominatorInversionAndCollapseCounterexampleStmt : Prop :=
  (∀ {K : ℕ} (a b c d : Fin K),
    ((a = b ∨ c = d) → siblingPromptScore a b c d = 0) ∧
    |siblingPromptScore a b c d| ≤ 1) ∧
  (∀ {N K : ℕ} (w : Fin N → ℝ) (a b c d : Fin N → Fin K),
    (∀ i : Fin N, 0 ≤ w i) →
    let dSrc := disagreeFinset a b
    let dEdit := disagreeFinset c d
    let aSrc := weightedSiblingRetention w dSrc a b c d
    let aEdit := weightedSiblingRetention w dEdit a b c d
    (∀ i : Fin N, i ∉ dSrc ∩ dEdit → siblingPromptScore (a i) (b i) (c i) (d i) = 0) ∧
    weightedMass w dSrc * aSrc =
      ∑ i : Fin N, w i * siblingPromptScore (a i) (b i) (c i) (d i) ∧
    weightedMass w dEdit * aEdit =
      ∑ i : Fin N, w i * siblingPromptScore (a i) (b i) (c i) (d i) ∧
    (0 < weightedMass w dSrc →
      |aSrc| ≤ weightedMass w (dSrc ∩ dEdit) / weightedMass w dSrc)) ∧
  (let w6 : Fin 6 → ℝ := fun _ => 1
   let a6 : Fin 6 → Fin 2 := fun _ => 0
   let b6 : Fin 6 → Fin 2 := fun _ => 1
   let c6 : Fin 6 → Fin 2 := fun _ => 0
   let d6 : Fin 6 → Fin 2 := fun i => if i = 0 then 1 else 0
   let dSrc6 := disagreeFinset a6 b6
   let dEdit6 := disagreeFinset c6 d6
   weightedMass w6 dSrc6 = 6 ∧
   weightedMass w6 dEdit6 = 1 ∧
   weightedMass w6 (dSrc6 ∩ dEdit6) = 1 ∧
   weightedSiblingRetention w6 dSrc6 a6 b6 c6 d6 = (1 : ℝ) / 6 ∧
   weightedSiblingRetention w6 dEdit6 a6 b6 c6 d6 = 1)

abbrev ArgmaxMarginStabilityAndLowMarginPopulationFlipBoundStmt : Prop :=
  (∀ {K : ℕ} (p q : Fin K → ℝ) (cStar cHat : Fin K) (m : ℝ),
    0 ≤ m →
    cHat ≠ cStar →
    m ≤ p cStar - p cHat →
    q cStar ≤ q cHat →
    m ≤ 2 * finiteTV p q ∧
    m ^ 2 ≤ 2 * l2DiffSq p q) ∧
  ((∀ m : ℝ, 0 ≤ m → m ≤ 1 →
      let pTie : Fin 2 → ℝ := ![(1 + m) / 2, (1 - m) / 2]
      let qTie : Fin 2 → ℝ := ![(1 : ℝ) / 2, (1 : ℝ) / 2]
      (∀ k : Fin 2, 0 ≤ pTie k) ∧
      (∑ k : Fin 2, pTie k) = 1 ∧
      (∑ k : Fin 2, qTie k) = 1 ∧
      pTie 0 - pTie 1 = m ∧
      qTie 0 ≤ qTie 1 ∧
      m = 2 * finiteTV pTie qTie ∧
      m ^ 2 = 2 * l2DiffSq pTie qTie) ∧
    (∀ m eps : ℝ, 0 ≤ m → 0 < eps → m + 2 * eps ≤ 1 →
      let pRev : Fin 2 → ℝ := ![(1 + m) / 2, (1 - m) / 2]
      let qRev : Fin 2 → ℝ := ![(1 - 2 * eps) / 2, (1 + 2 * eps) / 2]
      (∀ k : Fin 2, 0 ≤ pRev k ∧ 0 ≤ qRev k) ∧
      (∑ k : Fin 2, pRev k) = 1 ∧
      (∑ k : Fin 2, qRev k) = 1 ∧
      pRev 0 - pRev 1 = m ∧
      qRev 0 < qRev 1 ∧
      finiteTV pRev qRev = m / 2 + eps ∧
      l2DiffSq pRev qRev = (m + 2 * eps) ^ 2 / 2)) ∧
  (∀ {N K : ℕ} (w : Fin N → ℝ) (p q : Fin N → Fin K → ℝ)
      (cStar cHat : Fin N → Fin K) (m : Fin N → ℝ) (tau : ℝ),
    (∀ i : Fin N, 0 ≤ w i) →
    0 < tau →
    (∀ i : Fin N, 0 ≤ m i) →
    (∀ (i : Fin N) (k : Fin K), k ≠ cStar i → m i ≤ p i (cStar i) - p i k) →
    (∀ i : Fin N, q i (cStar i) ≤ q i (cHat i)) →
    let lowMargin := Finset.univ.filter (fun i : Fin N => m i < tau)
    (∑ i : Fin N, w i * (if cHat i ≠ cStar i then (1 : ℝ) else 0)) ≤
      weightedMass w lowMargin +
        (2 / tau) * (∑ i : Fin N, w i * finiteTV (p i) (q i)) ∧
    (∑ i : Fin N, w i * (if cHat i ≠ cStar i then (1 : ℝ) else 0)) ≤
      weightedMass w lowMargin +
        (2 / (tau ^ 2)) * (∑ i : Fin N, w i * l2DiffSq (p i) (q i)))

abbrev KeyedPanelRecoveryUnkeyedAmbiguityAndUnseenMassMinimaxStmt : Prop :=
  ((∀ {M Nkey K : ℕ} (keys : Fin M → Fin Nkey) (resps : Fin M → Fin K)
      (σ : Equiv.Perm (Fin M)),
      jointKeyRespCount (keys ∘ σ) (resps ∘ σ) = jointKeyRespCount keys resps) ∧
    (∀ {M Nkey K : ℕ} (keys : Fin M → Fin Nkey) (f : Fin Nkey → Fin K),
      (∀ a : Fin Nkey, marginalCount keys a = 1) →
      ∀ (a : Fin Nkey) (r : Fin K),
        jointKeyRespCount keys (f ∘ keys) a r = if r = f a then 1 else 0) ∧
    (∀ {M₁ M₂ Nkey K : ℕ} (k₁ : Fin M₁ → Fin Nkey) (k₂ : Fin M₂ → Fin Nkey)
        (f₁ f₂ : Fin Nkey → Fin K),
      (∀ a : Fin Nkey, marginalCount k₁ a = 1) →
      (∀ a : Fin Nkey, marginalCount k₂ a = 1) →
      jointKeyRespCount k₁ (f₁ ∘ k₁) = jointKeyRespCount k₂ (f₂ ∘ k₂) →
      f₁ = f₂)) ∧
  (let kTwo : Fin 2 → Fin 2 := ![0, 1]
   let fId : Fin 2 → Fin 2 := ![0, 1]
   let fSwap : Fin 2 → Fin 2 := ![1, 0]
   marginalCount kTwo = ![1, 1] ∧
   marginalCount (fId ∘ kTwo) = marginalCount (fSwap ∘ kTwo) ∧
   (∀ yHat : Fin 2 → Fin 2,
     (1 : ℝ) / 2 ≤
       max ((∑ a : Fin 2, if yHat a ≠ fId a then (1 : ℝ) else 0) / 2)
           ((∑ a : Fin 2, if yHat a ≠ fSwap a then (1 : ℝ) else 0) / 2)) ∧
   (∀ qHat : Fin 2 → Fin 2 → ℝ,
     (1 : ℝ) / 2 ≤
       max ((∑ a : Fin 2, finiteTV (qHat a) (oneHotBin (decide (fId a = 1)))) / 2)
           ((∑ a : Fin 2, finiteTV (qHat a) (oneHotBin (decide (fSwap a = 1)))) / 2))) ∧
  (∀ {N : ℕ} (w : Fin N → ℝ) (obs : Fin N → Bool) (fObs : Fin N → Bool),
    (∀ a : Fin N, 0 ≤ w a) →
    let unseen := Finset.univ.filter (fun a : Fin N => obs a = false)
    let u := weightedMass w unseen
    let fZero : Fin N → Bool := fun a => if obs a then fObs a else false
    let fOne : Fin N → Bool := fun a => if obs a then fObs a else true
    let qSoftOpt : Fin N → Fin 2 → ℝ :=
      fun a => if obs a then oneHotBin (fObs a) else ![(1 : ℝ) / 2, (1 : ℝ) / 2]
    (∀ a : Fin N, obs a = true → fZero a = fObs a ∧ fOne a = fObs a) ∧
    (∀ q : Fin N → Fin 2 → ℝ,
      u / 2 ≤
        max (∑ a : Fin N, w a * finiteTV (q a) (oneHotBin (fZero a)))
            (∑ a : Fin N, w a * finiteTV (q a) (oneHotBin (fOne a)))) ∧
    (∀ a : Fin N, (∀ c : Fin 2, 0 ≤ qSoftOpt a c) ∧ (∑ c : Fin 2, qSoftOpt a c) = 1) ∧
    (∀ f : Fin N → Bool,
      (∀ a : Fin N, obs a = true → f a = fObs a) →
      (∑ a : Fin N, w a * finiteTV (qSoftOpt a) (oneHotBin (f a))) = u / 2))

abbrev F3LinearFeatureSpanIdentifiabilityDualityStmt : Prop :=
  (∀ {m d : ℕ} (xObs : Fin m → Fin d → ZMod 3) (xStar : Fin d → ZMod 3),
    (∀ theta1 theta2 : Fin d → ZMod 3,
      (∀ i : Fin m, f3Dot theta1 (xObs i) = f3Dot theta2 (xObs i)) →
      f3Dot theta1 xStar = f3Dot theta2 xStar) ↔
    xStar ∈ Submodule.span (ZMod 3) (Set.range xObs)) ∧
  ((∀ p0 p1 p2 p3 : ZMod 3,
      s1AffinePayloadVec p0 p1 p2 p3 ∈
        Submodule.span (ZMod 3) (Set.range s1FivePayloadQueries) ∧
      f3Dot s1FactCoeffVec (s1AffinePayloadVec p0 p1 p2 p3) = p0 + 2 * p1 + p3) ∧
    (∀ theta : Fin 5 → ZMod 3,
      (∀ i : Fin 5,
        f3Dot theta (s1FivePayloadQueries i) =
          f3Dot s1FactCoeffVec (s1FivePayloadQueries i)) →
      theta = s1FactCoeffVec) ∧
    (s1AffinePayloadVec 0 0 0 1 ∉
        Submodule.span (ZMod 3) (Set.range s1FourRestrictedQueries) ∧
      (∀ i : Fin 4,
        f3Dot s1FactCoeffVec (s1FourRestrictedQueries i) =
          f3Dot (![0, 1, 2, 0, 2] : Fin 5 → ZMod 3) (s1FourRestrictedQueries i)) ∧
      f3Dot s1FactCoeffVec (s1AffinePayloadVec 0 0 0 1) ≠
        f3Dot (![0, 1, 2, 0, 2] : Fin 5 → ZMod 3) (s1AffinePayloadVec 0 0 0 1)))

end Muat.Extensions

end
