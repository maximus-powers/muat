import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Module.LinearMap.Defs
import Mathlib.Data.Finset.Card
import Mathlib.Data.Finset.Powerset
import Mathlib.Data.List.Perm.Basic
import Mathlib.Data.Multiset.Sort
import Mathlib.Data.Nat.Choose.Basic
import Mathlib.Data.Real.Basic
import Mathlib.Data.Real.Sqrt
import Mathlib.LinearAlgebra.Dimension.Finrank
import Mathlib.LinearAlgebra.FiniteDimensional.Defs

noncomputable section

namespace Muat.Extensions

open scoped BigOperators

def matFrobNormSq {d : ℕ} (A : Fin d → Fin d → ℝ) : ℝ :=
  ∑ i : Fin d, ∑ j : Fin d, (A i j) ^ 2

def matFrobInner {d : ℕ} (A B : Fin d → Fin d → ℝ) : ℝ :=
  ∑ i : Fin d, ∑ j : Fin d, A i j * B i j

def singletonMat {d : ℕ} (p q : Fin d) (c : ℝ) : Fin d → Fin d → ℝ :=
  fun i j => if i = p ∧ j = q then c else 0

def scaledIdMat {d : ℕ} (a : ℝ) : Fin d → Fin d → ℝ :=
  fun i j => if i = j then a else 0

def rankRMat {d r : ℕ} (U V : Fin d → Fin r → ℝ) : Fin d → Fin d → ℝ :=
  fun i j => ∑ k : Fin r, U i k * V j k

def diagPlusRankOne {d : ℕ} (α : ℝ) (u v : Fin d → ℝ) : Fin d → Fin d → ℝ :=
  fun i j => (if i = j then α else 0) + u i * v j

def coupledInteractionProb (s u v : ℝ) : ℝ :=
  (1 : ℝ) / 2 + ((1 : ℝ) / 4) * (u - v) + s * ((1 : ℝ) / 4) * u * v

def c1CornerGrid : Fin 4 → ℝ × ℝ :=
  ![((3 : ℝ) / 4, (3 : ℝ) / 4), ((3 : ℝ) / 4, 1), (1, (3 : ℝ) / 4), (1, 1)]

abbrev SingletonEnergyAndDiagSkipRankStmt : Prop :=
  (∀ {d r : ℕ}, 0 < d →
    ∀ B : Fin r → (Fin d → Fin d → ℝ),
    (∀ k l : Fin r, matFrobInner (B k) (B l) = if k = l then 1 else 0) →
    ((1 : ℝ) / (2 * (d : ℝ) ^ 2)) *
      (∑ p : Fin d, ∑ q : Fin d,
        ((∑ k : Fin r, (matFrobInner (B k) (singletonMat p q 1)) ^ 2) +
         (∑ k : Fin r, (matFrobInner (B k) (singletonMat p q (-1))) ^ 2))) =
      (r : ℝ) / ((d : ℝ) ^ 2) ∧
    ∀ coef : Fin d → Fin d → Bool → Fin r → ℝ,
      1 - (r : ℝ) / ((d : ℝ) ^ 2) ≤
        ((1 : ℝ) / (2 * (d : ℝ) ^ 2)) *
          (∑ p : Fin d, ∑ q : Fin d,
            (matFrobNormSq
              (fun i j => singletonMat p q 1 i j - ∑ k : Fin r, coef p q true k * B k i j) +
             matFrobNormSq
              (fun i j => singletonMat p q (-1) i j - ∑ k : Fin r, coef p q false k * B k i j)))) ∧
  (∀ {d r : ℕ}, 0 < d → r ≤ d →
    ∀ (a : ℝ) (U V : Fin d → Fin r → ℝ), a ≠ 0 →
      Real.sqrt (1 - (r : ℝ) / (d : ℝ)) ≤
        Real.sqrt (matFrobNormSq (fun i j => scaledIdMat a i j - rankRMat U V i j) /
          matFrobNormSq (@scaledIdMat d a))) ∧
  (∀ {d : ℕ} (a : ℝ),
    ∃ (α : ℝ) (u v : Fin d → ℝ), diagPlusRankOne α u v = scaledIdMat a) ∧
  (∀ {d : ℕ} (p q : Fin d) (c : ℝ),
    ∃ (α : ℝ) (u v : Fin d → ℝ), diagPlusRankOne α u v = singletonMat p q c) ∧
  (∀ d : ℕ, Fintype.card (Unit ⊕ Fin d ⊕ Fin d) = 2 * d + 1)

abbrev WorldSignIndependentInteractionFloorStmt : Prop :=
  (∀ u v : ℝ, (u = 0 ∨ v = 0) →
    coupledInteractionProb 1 u v = coupledInteractionProb (-1) u v) ∧
  (∀ pred : ℝ × ℝ → ℝ,
    (1 : ℝ) / 4 ≤
      max |pred (1, 1) - coupledInteractionProb 1 1 1|
          |pred (1, 1) - coupledInteractionProb (-1) 1 1|) ∧
  (∀ pred : ℝ × ℝ → ℝ,
    (49 : ℝ) / 256 ≤
      max
        (((1 : ℝ) / 4) * ∑ k : Fin 4,
          |pred (c1CornerGrid k) -
            coupledInteractionProb 1 (c1CornerGrid k).1 (c1CornerGrid k).2|)
        (((1 : ℝ) / 4) * ∑ k : Fin 4,
          |pred (c1CornerGrid k) -
            coupledInteractionProb (-1) (c1CornerGrid k).1 (c1CornerGrid k).2|)) ∧
  (∀ (s₁ s₂ u₀ v₀ : ℝ),
    u₀ ≠ 0 → v₀ ≠ 0 →
    coupledInteractionProb s₁ u₀ v₀ = coupledInteractionProb s₂ u₀ v₀ →
    s₁ = s₂ ∧ ∀ u v : ℝ, coupledInteractionProb s₁ u v = coupledInteractionProb s₂ u v)

abbrev DisjointPromptBlockAffineRankStmt : Prop :=
  ∀ {M F : ℕ} (V : Fin F → ℕ) (blockOf : Fin M → Fin F)
    (baseResp : Fin M → ℝ)
    (activeResp : ∀ m : Fin M, Fin (V (blockOf m)) → ℝ),
    let sig : (∀ f : Fin F, Option (Fin (V f))) → (Fin M → ℝ) :=
      fun r m =>
        match r (blockOf m) with
        | none => baseResp m
        | some v => activeResp m v
    let sigZero : Fin M → ℝ := sig (fun _ => none)
    let contrast : (Σ f : Fin F, Fin (V f)) → (Fin M → ℝ) :=
      fun fv m =>
        if h : blockOf m = fv.1 then
          activeResp m (h ▸ fv.2) - baseResp m
        else 0
    (∀ r : (∀ f : Fin F, Option (Fin (V f))),
      (fun m => sig r m - sigZero m) =
        ∑ fv : (Σ f : Fin F, Fin (V f)),
          (if r fv.1 = some fv.2 then (1 : ℝ) else 0) • contrast fv) ∧
    Module.finrank ℝ
      (Submodule.span ℝ
        (Set.range (fun r : (∀ f : Fin F, Option (Fin (V f))) => sig r - sigZero))) ≤
      ∑ f : Fin F, V f

abbrev RareMotifSamplingAndAbstentionStmt : Prop :=
  (∀ (p : ℝ) (M : ℕ), 0 ≤ p → p ≤ 1 →
    (∏ _m : Fin M, (1 - p)) = (1 - p) ^ M) ∧
  (∀ {U : Type} {M₀ : ℕ} [DecidableEq U] (motif : Finset U) (prompts : Fin M₀ → U) (R : ℕ),
    1 ≤ R →
    ((∀ m : Fin M₀, ∀ _r : Fin R, prompts m ∉ motif) ↔
      (∀ m : Fin M₀, prompts m ∉ motif))) ∧
  (∀ {U : Type} [DecidableEq U] (pool motif : Finset U) (M : ℕ),
    motif ⊆ pool →
    ((pool.powersetCard M).filter (fun s => Disjoint s motif)).card =
      Nat.choose (pool.card - motif.card) M) ∧
  (∀ (q cNon aCtrl cov : ℝ),
    0 ≤ q → q ≤ 1 → 0 ≤ cNon → cNon ≤ 1 → 0 ≤ aCtrl → aCtrl ≤ 1 →
    cov = (1 - q) * cNon + q * (1 - aCtrl) →
    q * aCtrl ≤ 1 - cov ∧ (cNon = 1 → q * aCtrl = 1 - cov)) ∧
  (∀ {Pop Transcript : Type} [DecidableEq Pop]
    (S C : Finset Pop) (obs : Pop → Transcript) (s₀ : Transcript)
    (abstainProb : Transcript → ℝ),
    S.Nonempty → C.Nonempty → C ⊆ S →
    (∀ i ∈ S, obs i = s₀) →
    (∑ i ∈ C, abstainProb (obs i)) / (C.card : ℝ) =
      (∑ i ∈ S, abstainProb (obs i)) / (S.card : ℝ))

abbrev GramRightIsometryAndRescalingScopeStmt : Prop :=
  (∀ {M d₁ d₂ : ℕ} (H : Fin M → Fin d₁ → ℝ) (Q : Fin d₁ → Fin d₂ → ℝ),
    (∀ a b : Fin d₁, ∑ k : Fin d₂, Q a k * Q b k = if a = b then 1 else 0) →
    ∀ m₁ m₂ : Fin M,
      (∑ k : Fin d₂,
        (∑ a : Fin d₁, H m₁ a * Q a k) * (∑ b : Fin d₁, H m₂ b * Q b k)) =
      (∑ a : Fin d₁, H m₁ a * H m₂ a)) ∧
  (let hOrig : ℝ := 1
   let wOrig : ℝ := 1
   let hScaled : ℝ := 2
   let wScaled : ℝ := (1 : ℝ) / 2
   hScaled * wScaled = hOrig * wOrig ∧ hScaled ^ 2 = 4 * hOrig ^ 2 ∧ hScaled ^ 2 ≠ hOrig ^ 2) ∧
  (let hClone : Fin 2 → ℝ := ![1, 1]
   let wClone : Fin 2 → ℝ := ![(1 : ℝ) / 2, (1 : ℝ) / 2]
   (∑ i : Fin 2, hClone i * wClone i) = 1 ∧ (∑ i : Fin 2, (hClone i) ^ 2) = 2) ∧
  (∀ {H : ℕ} (h w s : Fin H → ℝ) (σ : Equiv.Perm (Fin H)) (A : Finset (Fin H)),
    (∀ k : Fin H, s k ≠ 0) →
    let h' : Fin H → ℝ := fun i => s (σ i) * h (σ i)
    let w' : Fin H → ℝ := fun i => w (σ i) / s (σ i)
    (∀ i : Fin H, |h' i| * |w' i| = |h (σ i)| * |w (σ i)|) ∧
    (∑ i ∈ Finset.univ.filter (fun i => σ i ∉ A), h' i * w' i) =
      (∑ k ∈ Finset.univ.filter (fun k => k ∉ A), h k * w k)) ∧
  (∀ {α : Type} [LinearOrder α] (l₁ l₂ : List α),
    l₁.Perm l₂ →
    (Multiset.ofList l₁).sort (· ≤ ·) = (Multiset.ofList l₂).sort (· ≤ ·)) ∧
  (let roundInt : ℝ → ℝ := fun x => (Int.floor x : ℝ)
   let a : ℝ := (1 : ℝ) / 2
   let b : ℝ := (1 : ℝ) / 2
   let c : ℝ := 0
   roundInt (roundInt (a + b) + c) ≠ roundInt (roundInt (a + c) + b))

end Muat.Extensions

end
