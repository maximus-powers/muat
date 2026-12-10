import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Fin.VecNotation
import MuatExtensions.Spec

noncomputable section

namespace Muat.Extensions

open scoped BigOperators

def mixedCubicBase (u v : ℝ) : ℝ :=
  (2 + u - v + u * v) / 4

def mixedCubicBump (u v : ℝ) : ℝ :=
  u * v * (u + v - 1) / 8

def mixedCubicWorld (s : Bool) (u v : ℝ) : ℝ :=
  if s then mixedCubicBase u v + mixedCubicBump u v
  else mixedCubicBase u v - mixedCubicBump u v

def mixedCubicRemainder (a b c u v : ℝ) : ℝ :=
  u * v * (a + b * u + c * v)

def mixedCubicCornerExtrap (r0 r1 r2 : ℝ) : ℝ :=
  -12 * r0 + ((16 : ℝ) / 3) * r1 + ((16 : ℝ) / 3) * r2

def expectedAbstain {n : ℕ} (p a : Fin n → ℝ) : ℝ :=
  ∑ i : Fin n, p i * a i

def totalVariation {n : ℕ} (p q : Fin n → ℝ) : ℝ :=
  (∑ i : Fin n, |p i - q i|) / 2

def ordinalProbe {d : ℕ} (j : Fin d) : ℝ :=
  (j.val : ℝ) + 1

def onesProbe {d : ℕ} (_j : Fin d) : ℝ :=
  1

def softmaxVec {K : ℕ} (logits : Fin (K + 1) → ℝ) (k : Fin (K + 1)) : ℝ :=
  Real.exp (logits k) / ∑ j : Fin (K + 1), Real.exp (logits j)

def centeredVec {K : ℕ} (v : Fin (K + 1) → ℝ) (k : Fin (K + 1)) : ℝ :=
  v k - (∑ j : Fin (K + 1), v j) / ((K : ℝ) + 1)

def reluScalar (x : ℝ) : ℝ :=
  max x 0

def reluLayerForward {H Din Dout : ℕ}
    (wOut : Fin Dout → Fin H → ℝ)
    (wIn : Fin H → Fin Din → ℝ)
    (bIn : Fin H → ℝ)
    (x : Fin Din → ℝ) : Fin Dout → ℝ :=
  fun o => ∑ i : Fin H, wOut o i * reluScalar ((∑ j : Fin Din, wIn i j * x j) + bIn i)

def neuronBalancedEnergySq {H Din Dout : ℕ}
    (wOut : Fin Dout → Fin H → ℝ)
    (wIn : Fin H → Fin Din → ℝ)
    (bIn : Fin H → ℝ)
    (i : Fin H) : ℝ :=
  (∑ o : Fin Dout, (wOut o i) ^ 2) * ((∑ j : Fin Din, (wIn i j) ^ 2) + (bIn i) ^ 2)

def oneHotBrierSq {K : ℕ} (q : Fin K → ℝ) (c : Fin K) : ℝ :=
  ∑ k : Fin K, ((if k = c then (1 : ℝ) else 0) - q k) ^ 2

abbrev MixedCubicAdaptiveStressAndConditioningStmt : Prop :=
  (∀ (s : Bool) (u v : ℝ), 0 ≤ u → u ≤ 1 → 0 ≤ v → v ≤ 1 →
    (1 : ℝ) / 8 ≤ mixedCubicWorld s u v ∧ mixedCubicWorld s u v ≤ (7 : ℝ) / 8) ∧
  ((∀ u v : ℝ, (u = 0 ∨ v = 0) → mixedCubicWorld true u v = mixedCubicWorld false u v) ∧
    mixedCubicWorld true ((1 : ℝ) / 2) ((1 : ℝ) / 2) = (9 : ℝ) / 16 ∧
    mixedCubicWorld false ((1 : ℝ) / 2) ((1 : ℝ) / 2) = (9 : ℝ) / 16) ∧
  (∀ y : ℝ,
    (1 : ℝ) / 8 ≤ max |y - mixedCubicWorld true 1 1| |y - mixedCubicWorld false 1 1|) ∧
  (mixedCubicWorld true ((3 : ℝ) / 4) ((1 : ℝ) / 2) -
      mixedCubicWorld false ((3 : ℝ) / 4) ((1 : ℝ) / 2) = (3 : ℝ) / 128 ∧
    ∀ a b c a' b' c' : ℝ,
      mixedCubicRemainder a b c ((1 : ℝ) / 2) ((1 : ℝ) / 2) =
        mixedCubicRemainder a' b' c' ((1 : ℝ) / 2) ((1 : ℝ) / 2) →
      mixedCubicRemainder a b c ((3 : ℝ) / 4) ((1 : ℝ) / 2) =
        mixedCubicRemainder a' b' c' ((3 : ℝ) / 4) ((1 : ℝ) / 2) →
      mixedCubicRemainder a b c ((1 : ℝ) / 2) ((3 : ℝ) / 4) =
        mixedCubicRemainder a' b' c' ((1 : ℝ) / 2) ((3 : ℝ) / 4) →
      a = a' ∧ b = b' ∧ c = c') ∧
  ((∀ a b c : ℝ,
      mixedCubicCornerExtrap
        (mixedCubicRemainder a b c ((1 : ℝ) / 2) ((1 : ℝ) / 2))
        (mixedCubicRemainder a b c ((3 : ℝ) / 4) ((1 : ℝ) / 2))
        (mixedCubicRemainder a b c ((1 : ℝ) / 2) ((3 : ℝ) / 4)) =
      mixedCubicRemainder a b c 1 1) ∧
    (∀ e0 e1 e2 : ℝ, |e0| ≤ 1 → |e1| ≤ 1 → |e2| ≤ 1 →
      |mixedCubicCornerExtrap e0 e1 e2| ≤ (68 : ℝ) / 3) ∧
    |mixedCubicCornerExtrap (-1) 1 1| = (68 : ℝ) / 3)

abbrev SelectiveAbstentionTotalVariationBoundStmt : Prop :=
  (∀ {n : ℕ} (p q a : Fin n → ℝ),
    (∑ i : Fin n, p i) = 1 →
    (∑ i : Fin n, q i) = 1 →
    (∀ i : Fin n, 0 ≤ a i ∧ a i ≤ 1) →
    |expectedAbstain p a - expectedAbstain q a| ≤ totalVariation p q) ∧
  (∀ {n : ℕ} (p q a : Fin n → ℝ),
    (∑ i : Fin n, p i) = 1 →
    (∑ i : Fin n, q i) = 1 →
    (∀ i : Fin n, 0 ≤ a i ∧ a i ≤ 1) →
    (4 : ℝ) / 5 ≤ expectedAbstain p a →
    ((1 : ℝ) / 4) * expectedAbstain p a + ((3 : ℝ) / 4) * expectedAbstain q a ≤ (3 : ℝ) / 10 →
    expectedAbstain q a ≤ (2 : ℝ) / 15 ∧ (2 : ℝ) / 3 ≤ totalVariation p q) ∧
  (let p : Fin 2 → ℝ := ![(4 : ℝ) / 5, (1 : ℝ) / 5]
   let q : Fin 2 → ℝ := ![(2 : ℝ) / 15, (13 : ℝ) / 15]
   let a : Fin 2 → ℝ := ![1, 0]
   (∑ i : Fin 2, p i) = 1 ∧ (∑ i : Fin 2, q i) = 1 ∧
   expectedAbstain p a = (4 : ℝ) / 5 ∧ expectedAbstain q a = (2 : ℝ) / 15 ∧
   ((1 : ℝ) / 4) * expectedAbstain p a + ((3 : ℝ) / 4) * expectedAbstain q a = (3 : ℝ) / 10 ∧
   totalVariation p q = (2 : ℝ) / 3) ∧
  (∀ {n : ℕ} (p a : Fin n → ℝ),
    (∑ i : Fin n, p i) = 1 →
    (∀ i : Fin n, 0 ≤ a i ∧ a i ≤ 1) →
    ¬ ((4 : ℝ) / 5 ≤ expectedAbstain p a ∧
      ((1 : ℝ) / 4) * expectedAbstain p a + ((3 : ℝ) / 4) * expectedAbstain p a ≤ (3 : ℝ) / 10))

abbrev TwoProbeArbitraryVsOneProbeUnitSingletonInversionStmt : Prop :=
  (∀ {d : ℕ} (i₁ j₁ i₂ j₂ : Fin d) (a₁ a₂ : ℝ),
    |a₁| = 1 → |a₂| = 1 →
    (fun k : Fin d => ∑ t : Fin d, singletonMat i₁ j₁ a₁ k t * ordinalProbe t) =
      (fun k : Fin d => ∑ t : Fin d, singletonMat i₂ j₂ a₂ k t * ordinalProbe t) →
    i₁ = i₂ ∧ j₁ = j₂ ∧ a₁ = a₂) ∧
  (∀ {d : ℕ} (q₁ : Fin d → ℝ),
    Function.Injective q₁ →
    ∀ (i₁ j₁ i₂ j₂ : Fin d) (c₁ c₂ : ℝ),
      c₁ ≠ 0 → c₂ ≠ 0 →
      (fun k : Fin d => ∑ t : Fin d, singletonMat i₁ j₁ c₁ k t * onesProbe t) =
        (fun k : Fin d => ∑ t : Fin d, singletonMat i₂ j₂ c₂ k t * onesProbe t) →
      (fun k : Fin d => ∑ t : Fin d, singletonMat i₁ j₁ c₁ k t * q₁ t) =
        (fun k : Fin d => ∑ t : Fin d, singletonMat i₂ j₂ c₂ k t * q₁ t) →
      i₁ = i₂ ∧ j₁ = j₂ ∧ c₁ = c₂) ∧
  (∀ {d : ℕ}, 2 ≤ d →
    ∀ (i₀ j₀ : Fin d) (c a : ℝ), a ≠ 0 →
      (fun k : Fin d => ∑ t : Fin d, singletonMat i₀ j₀ c k t * onesProbe t) ≠
        (fun k : Fin d => ∑ t : Fin d, scaledIdMat a k t * onesProbe t))

abbrev ShrinkagePoolingAndConditionalSimplexRescalingStmt : Prop :=
  (∀ {Ω : Type} [Fintype Ω] {m : ℕ} (_hm : 0 < m)
    (w : Ω → ℝ) (p : Fin m → ℝ) (Y : Fin m → Ω → ℝ),
    (∑ ω : Ω, w ω) = 1 →
    (∀ i : Fin m, (∑ ω : Ω, w ω * Y i ω) = p i) →
    (∀ i j : Fin m, i ≠ j → (∑ ω : Ω, w ω * ((Y i ω - p i) * (Y j ω - p j))) = 0) →
    let pBar : ℝ := (∑ i : Fin m, p i) / (m : ℝ)
    let yBar : Ω → ℝ := fun ω => (∑ i : Fin m, Y i ω) / (m : ℝ)
    let V : ℝ := (∑ i : Fin m, ∑ ω : Ω, w ω * (Y i ω - p i) ^ 2) / (m : ℝ)
    let D : ℝ := (∑ i : Fin m, (p i - pBar) ^ 2) / (m : ℝ)
    let B : ℝ := (1 - (1 : ℝ) / (m : ℝ)) * V
    ((∑ i : Fin m, ∑ ω : Ω, w ω * (yBar ω - p i) ^ 2) / (m : ℝ) = V / (m : ℝ) + D) ∧
    (((∑ i : Fin m, ∑ ω : Ω, w ω * (yBar ω - p i) ^ 2) / (m : ℝ) < V) ↔
      D < (1 - (1 : ℝ) / (m : ℝ)) * V) ∧
    (∀ lam : ℝ,
      (∑ i : Fin m, ∑ ω : Ω, w ω * (((1 - lam) * Y i ω + lam * yBar ω) - p i) ^ 2) / (m : ℝ) =
        V - 2 * lam * B + lam ^ 2 * (B + D))) ∧
  (∀ {K : ℕ} (p : Fin (K + 1) → ℝ) (a : ℝ),
    (∀ k : Fin (K + 1), 0 ≤ p k) →
    (∑ k : Fin (K + 1), p k) = 1 →
    p 0 < 1 → 0 ≤ a → a < 1 →
    let q : Fin (K + 1) → ℝ :=
      fun k => if k = 0 then a else (1 - a) * p k / (1 - p 0)
    (∀ k : Fin (K + 1), 0 ≤ q k) ∧
    (∑ k : Fin (K + 1), q k) = 1 ∧
    q 0 = a ∧
    (∀ k : Fin (K + 1), k ≠ 0 → q k / (1 - q 0) = p k / (1 - p 0)))

abbrev SourceAnchoredDeltaVsSignatureSynthesisFiberStmt : Prop :=
  ∀ {Z Sig : Type} {K : ℕ}
    (sOf : Z → Sig) (g : Z → Fin K → ℝ)
    (psi : Sig → Z → Fin K → ℝ)
    (zSrc zTgt : Z) (xi₁ xi₂ : Fin K → ℝ),
    let ySrc₁ : Fin K → ℝ := fun k => g zSrc k + xi₁ k
    let ySrc₂ : Fin K → ℝ := fun k => g zSrc k + xi₂ k
    let yTgt₁ : Fin K → ℝ := fun k => g zTgt k + xi₁ k
    let yTgt₂ : Fin K → ℝ := fun k => g zTgt k + xi₂ k
    let edit₁ : Fin K → ℝ := fun k => ySrc₁ k + (g zTgt k - g zSrc k)
    let edit₂ : Fin K → ℝ := fun k => ySrc₂ k + (g zTgt k - g zSrc k)
    (∀ k : Fin K,
      |xi₁ k - xi₂ k| / 2 ≤
        max |psi (sOf zSrc) zTgt k - yTgt₁ k| |psi (sOf zSrc) zTgt k - yTgt₂ k|) ∧
    edit₁ = yTgt₁ ∧
    edit₂ = yTgt₂ ∧
    (∀ k : Fin K, edit₁ k - edit₂ k = xi₁ k - xi₂ k)

abbrev CenteredLogRatioIdentityAndTailAmplificationStmt : Prop :=
  (∀ {K : ℕ} (logits : Fin (K + 1) → ℝ) (c : ℝ) (k : Fin (K + 1)),
    0 < softmaxVec logits k ∧
    softmaxVec (fun j => logits j + c) k = softmaxVec logits k ∧
    centeredVec (fun j => Real.log (softmaxVec logits j)) k = centeredVec logits k) ∧
  (∀ (B M : ℝ), 0 < B → 0 < M →
    let l₁ : Fin 2 → ℝ := ![B, -B]
    let l₂ : Fin 2 → ℝ := ![B + M + 1, -(B + M + 1)]
    |centeredVec (fun j => Real.log (softmaxVec l₂ j)) 0 -
      centeredVec (fun j => Real.log (softmaxVec l₁ j)) 0| = M + 1 ∧
    (∀ k : Fin 2, |softmaxVec l₂ k - softmaxVec l₁ k| ≤ Real.exp (-2 * B)))

abbrev BalancedReLUGaugeInvarianceVsRawWeightFragilityStmt : Prop :=
  (∀ {H Din Dout : ℕ}
    (wOut : Fin Dout → Fin H → ℝ)
    (wIn : Fin H → Fin Din → ℝ)
    (bIn : Fin H → ℝ)
    (σ : Equiv.Perm (Fin H))
    (s : Fin H → ℝ),
    (∀ i : Fin H, 0 < s i) →
    let wIn' : Fin H → Fin Din → ℝ := fun i j => s (σ i) * wIn (σ i) j
    let bIn' : Fin H → ℝ := fun i => s (σ i) * bIn (σ i)
    let wOut' : Fin Dout → Fin H → ℝ := fun o i => wOut o (σ i) / s (σ i)
    (∀ x : Fin Din → ℝ, reluLayerForward wOut' wIn' bIn' x = reluLayerForward wOut wIn bIn x) ∧
    (Finset.univ.val.map (neuronBalancedEnergySq wOut' wIn' bIn')).sort (· ≤ ·) =
      (Finset.univ.val.map (neuronBalancedEnergySq wOut wIn bIn)).sort (· ≤ ·)) ∧
  (∀ M : ℝ, 0 < M →
    ∃ s : ℝ, 0 < s ∧
      let wOut : Fin 1 → Fin 1 → ℝ := fun _ _ => 1
      let wIn : Fin 1 → Fin 1 → ℝ := fun _ _ => 1
      let bIn : Fin 1 → ℝ := fun _ => 0
      let wOut' : Fin 1 → Fin 1 → ℝ := fun _ _ => 1 / s
      let wIn' : Fin 1 → Fin 1 → ℝ := fun _ _ => s
      (∀ x : Fin 1 → ℝ, reluLayerForward wOut' wIn' bIn x = reluLayerForward wOut wIn bIn x) ∧
      neuronBalancedEnergySq wOut' wIn' bIn 0 = 1 ∧
      M < (wIn' 0 0) ^ 2 + (wOut' 0 0) ^ 2)

abbrev PassiveCleanGramIsometricHydraBlindnessStmt : Prop :=
  let invSqrt2 : ℝ := 1 / Real.sqrt 2
  let wInBrittle : Fin 2 → Fin 1 → ℝ := fun i _ => if i = 0 then 1 else 0
  let wOutBrittle : Fin 1 → Fin 2 → ℝ := fun _ i => if i = 0 then 1 else 0
  let wInHydra : Fin 2 → Fin 1 → ℝ := fun _ _ => invSqrt2
  let wOutHydra : Fin 1 → Fin 2 → ℝ := fun _ _ => invSqrt2
  let bZero : Fin 2 → ℝ := fun _ => 0
  let hBrittle : ℝ → Fin 2 → ℝ := fun x i => reluScalar (wInBrittle i 0 * x)
  let hHydra : ℝ → Fin 2 → ℝ := fun x i => reluScalar (wInHydra i 0 * x)
  (∀ x : ℝ, 0 ≤ x →
    reluLayerForward wOutBrittle wInBrittle bZero (fun _ => x) 0 = x ∧
    reluLayerForward wOutHydra wInHydra bZero (fun _ => x) 0 = x) ∧
  (∀ (x y : ℝ), 0 ≤ x → 0 ≤ y →
    (∑ i : Fin 2, hBrittle x i * hBrittle y i) = (∑ i : Fin 2, hHydra x i * hHydra y i)) ∧
  (let koBrittle0 : ℝ := wOutBrittle 0 1 * hBrittle 1 1
   let koHydra0 : ℝ := wOutHydra 0 1 * hHydra 1 1
   let koHydra1 : ℝ := wOutHydra 0 0 * hHydra 1 0
   |1 - koBrittle0| = 1 ∧ |1 - koHydra0| = (1 : ℝ) / 2 ∧ |1 - koHydra1| = (1 : ℝ) / 2 ∧
   neuronBalancedEnergySq wOutBrittle wInBrittle bZero 0 = 1 ∧
   neuronBalancedEnergySq wOutBrittle wInBrittle bZero 1 = 0 ∧
   neuronBalancedEnergySq wOutHydra wInHydra bZero 0 = (1 : ℝ) / 4 ∧
   neuronBalancedEnergySq wOutHydra wInHydra bZero 1 = (1 : ℝ) / 4)

abbrev ExpectedMulticlassBrierDecompositionStmt : Prop :=
  (∀ {K : ℕ} (p q : Fin K → ℝ),
    (∑ k : Fin K, p k) = 1 →
    (∑ c : Fin K, p c * oneHotBrierSq q c) =
      (∑ k : Fin K, (q k - p k) ^ 2) + (1 - ∑ k : Fin K, (p k) ^ 2)) ∧
  (∀ {K : ℕ} (p q : Fin K → ℝ),
    0 ≤ (∑ k : Fin K, (q k - p k) ^ 2) ∧
    (((∑ k : Fin K, (q k - p k) ^ 2) = 0) ↔ q = p)) ∧
  (∀ {K : ℕ} (p : Fin K → ℝ) (c₀ : Fin K),
    (∀ k : Fin K, 0 ≤ p k) →
    (∑ k : Fin K, p k) = 1 →
    0 < p c₀ → p c₀ < 1 →
    0 < 1 - ∑ k : Fin K, (p k) ^ 2)

end Muat.Extensions

end
