import Mathlib.Data.Fin.VecNotation
import Mathlib.Data.Fintype.Pi
import Mathlib.LinearAlgebra.Matrix.Trace
import MuatExtensions.FrameworkWave2Spec

noncomputable section

namespace Muat.Extensions

open scoped BigOperators Matrix

def continuousBilinearProb (lam u v : ℝ) : ℝ :=
  (1 : ℝ) / 2 + ((1 : ℝ) / 4) * (u - v) + (lam / 4) * u * v

def fourCornerMeanErr (f g : ℝ → ℝ → ℝ) : ℝ :=
  (|f ((3 : ℝ) / 4) ((3 : ℝ) / 4) - g ((3 : ℝ) / 4) ((3 : ℝ) / 4)| +
    |f ((3 : ℝ) / 4) 1 - g ((3 : ℝ) / 4) 1| +
    |f 1 ((3 : ℝ) / 4) - g 1 ((3 : ℝ) / 4)| +
    |f 1 1 - g 1 1|) / 4

def recoverBilinearLambda (u0 v0 pObs : ℝ) : ℝ :=
  4 * (pObs - ((1 : ℝ) / 2 + ((1 : ℝ) / 4) * (u0 - v0))) / (u0 * v0)

def illustrativeFourAmps : Fin 4 → ℝ :=
  ![(3 : ℝ) / 10, (3 : ℝ) / 4, (19 : ℝ) / 20, (7 : ℝ) / 5]

def nearestTwoAnchorPos (a : ℝ) : ℝ :=
  if |a - ((1 : ℝ) / 5)| ≤ |a - ((3 : ℝ) / 2)| then (1 : ℝ) / 5 else (3 : ℝ) / 2

def unpooledExtrapPred {M : ℕ} (active : Fin M → Bool) (delta lev : ℝ) (eta : Fin M → ℝ)
    (i : Fin M) : ℝ :=
  lev * ((if active i then delta else 0) + eta i)

def maskedPooledExtrapPred {M : ℕ} (active : Fin M → Bool) (delta lev : ℝ) (eta : Fin M → ℝ)
    (i : Fin M) : ℝ :=
  let actSet := Finset.univ.filter (fun j : Fin M => active j = true)
  if active i then
    lev * ((∑ j ∈ actSet, (delta + eta j)) / (actSet.card : ℝ))
  else
    0

def trueExtrapTarget {M : ℕ} (active : Fin M → Bool) (delta lev : ℝ) (i : Fin M) : ℝ :=
  if active i then lev * delta else 0

def rademacherNoise {M : ℕ} (sigma : ℝ) (s : Fin M → Bool) (i : Fin M) : ℝ :=
  if s i then sigma else -sigma

def localFrameOuterUpdate {m dout din : ℕ}
    (G : Matrix (Fin m) (Fin dout) ℝ)
    (A : Matrix (Fin m) (Fin din) ℝ) : Matrix (Fin dout) (Fin din) ℝ :=
  -(Gᵀ * A)

def frobInner {dout din : ℕ}
    (X Y : Matrix (Fin dout) (Fin din) ℝ) : ℝ :=
  ∑ i : Fin dout, ∑ j : Fin din, X i j * Y i j

abbrev ContinuousSameSignCounterfactualAndMenuFloorStmt : Prop :=
  (∀ lam u v : ℝ, |lam| ≤ (8 : ℝ) / 5 → 0 ≤ u → u ≤ 1 → 0 ≤ v → v ≤ 1 →
    (1 : ℝ) / 10 ≤ continuousBilinearProb lam u v ∧
    continuousBilinearProb lam u v ≤ (9 : ℝ) / 10) ∧
  ((∀ lam1 lam2 u v : ℝ, (u = 0 ∨ v = 0) →
      continuousBilinearProb lam1 u v = continuousBilinearProb lam2 u v) ∧
    (∀ q : ℝ → ℝ → ℝ,
      (833 : ℝ) / 5120 ≤
        ((∑ k : Fin 4,
            (fourCornerMeanErr q (continuousBilinearProb (illustrativeFourAmps k)) +
             fourCornerMeanErr q (continuousBilinearProb (-illustrativeFourAmps k)))) / 8)) ∧
    ((∑ k : Fin 4,
        (fourCornerMeanErr (continuousBilinearProb 0)
            (continuousBilinearProb (illustrativeFourAmps k)) +
         fourCornerMeanErr (continuousBilinearProb 0)
           (continuousBilinearProb (-illustrativeFourAmps k)))) / 8) = (833 : ℝ) / 5120) ∧
  ((∀ c : ℝ,
      (637 : ℝ) / 10240 ≤
        (∑ k : Fin 4,
          fourCornerMeanErr (continuousBilinearProb c)
            (continuousBilinearProb (illustrativeFourAmps k))) / 4) ∧
    (3 : ℝ) / 50 < (637 : ℝ) / 10240 ∧
    ((∑ k : Fin 4,
        fourCornerMeanErr (continuousBilinearProb ((17 : ℝ) / 20))
          (continuousBilinearProb (illustrativeFourAmps k))) / 4) = (637 : ℝ) / 10240 ∧
    (∀ (q : ℝ → ℝ → ℝ) (lamLo lamHi : ℝ),
      fourCornerMeanErr (continuousBilinearProb lamHi) (continuousBilinearProb lamLo) =
        ((49 : ℝ) / 256) * |lamHi - lamLo| ∧
      ((49 : ℝ) / 256) * |lamHi - lamLo| ≤
        fourCornerMeanErr q (continuousBilinearProb lamLo) +
          fourCornerMeanErr q (continuousBilinearProb lamHi)) ∧
    fourCornerMeanErr (continuousBilinearProb ((3 : ℝ) / 4))
      (continuousBilinearProb ((3 : ℝ) / 10)) = (441 : ℝ) / 5120 ∧
    fourCornerMeanErr (continuousBilinearProb ((7 : ℝ) / 5))
      (continuousBilinearProb ((19 : ℝ) / 20)) = (441 : ℝ) / 5120) ∧
  (nearestTwoAnchorPos ((3 : ℝ) / 10) = (1 : ℝ) / 5 ∧
    nearestTwoAnchorPos ((3 : ℝ) / 4) = (1 : ℝ) / 5 ∧
    nearestTwoAnchorPos ((19 : ℝ) / 20) = (3 : ℝ) / 2 ∧
    nearestTwoAnchorPos ((7 : ℝ) / 5) = (3 : ℝ) / 2 ∧
    ((∑ k : Fin 4,
        fourCornerMeanErr
          (continuousBilinearProb (nearestTwoAnchorPos (illustrativeFourAmps k)))
          (continuousBilinearProb (illustrativeFourAmps k))) / 4) = (637 : ℝ) / 10240)

abbrev InteriorQueryLocationBilinearLeverageStmt : Prop :=
  (∀ u0 v0 lam : ℝ, u0 * v0 ≠ 0 →
    recoverBilinearLambda u0 v0 (continuousBilinearProb lam u0 v0) = lam) ∧
  (∀ u0 v0 lam eps : ℝ, u0 * v0 ≠ 0 →
    fourCornerMeanErr
      (continuousBilinearProb
        (recoverBilinearLambda u0 v0 (continuousBilinearProb lam u0 v0 + eps)))
      (continuousBilinearProb lam) =
    ((49 : ℝ) / (64 * |u0 * v0|)) * |eps|) ∧
  ((49 : ℝ) / (64 * |((1 : ℝ) / 2) * ((1 : ℝ) / 2)|) = (49 : ℝ) / 16 ∧
    (0 : ℝ) < (2 : ℝ) / 3 ∧ ((2 : ℝ) / 3) < 1 ∧
    (0 : ℝ) < (3 : ℝ) / 4 ∧ ((3 : ℝ) / 4) < 1 ∧
    (49 : ℝ) / (64 * |((2 : ℝ) / 3) * ((3 : ℝ) / 4)|) = (49 : ℝ) / 32 ∧
    (49 : ℝ) / 32 = ((1 : ℝ) / 2) * ((49 : ℝ) / 16))

abbrev SubdomainMaskingNoiseSuppressionStmt : Prop :=
  ∀ {M : ℕ} (active : Fin M → Bool) (delta lev sigma : ℝ),
    0 < lev →
    0 < sigma →
    1 ≤ (Finset.univ.filter (fun i : Fin M => active i = true)).card →
    (Finset.univ.filter (fun i : Fin M => active i = true)).card < M →
    (∀ (eta : Fin M → ℝ) (i : Fin M), active i = false →
      maskedPooledExtrapPred active delta lev eta i -
        trueExtrapTarget active delta lev i = 0) ∧
    (∀ (eta : Fin M → ℝ),
      (∃ i : Fin M, active i = false ∧ eta i ≠ 0) →
      0 < ∑ i ∈ Finset.univ.filter (fun j : Fin M => active j = false),
        (unpooledExtrapPred active delta lev eta i -
          trueExtrapTarget active delta lev i) ^ 2) ∧
    ((∑ s : Fin M → Bool,
        ∑ i : Fin M,
          (unpooledExtrapPred active delta lev (rademacherNoise sigma s) i -
            trueExtrapTarget active delta lev i) ^ 2) /
      (Fintype.card (Fin M → Bool) : ℝ) =
      (M : ℝ) * lev ^ 2 * sigma ^ 2) ∧
    ((∑ s : Fin M → Bool,
        ∑ i : Fin M,
          (maskedPooledExtrapPred active delta lev (rademacherNoise sigma s) i -
            trueExtrapTarget active delta lev i) ^ 2) /
      (Fintype.card (Fin M → Bool) : ℝ) =
      lev ^ 2 * sigma ^ 2)

abbrev OrthogonalGaugeEquivariantLocalFrameEditStmt : Prop :=
  (∀ {m dout din : ℕ}
      (W : Matrix (Fin dout) (Fin din) ℝ)
      (A : Matrix (Fin m) (Fin din) ℝ)
      (G : Matrix (Fin m) (Fin dout) ℝ)
      (Qout : Matrix (Fin dout) (Fin dout) ℝ)
      (Qin : Matrix (Fin din) (Fin din) ℝ)
      (alpha beta : ℝ),
    Qoutᵀ * Qout = 1 →
    Qout * Qoutᵀ = 1 →
    Qinᵀ * Qin = 1 →
    Qin * Qinᵀ = 1 →
    let A' := A * Qinᵀ
    let G' := G * Qoutᵀ
    let W' := Qout * W * Qinᵀ
    localFrameOuterUpdate G' A' = Qout * localFrameOuterUpdate G A * Qinᵀ ∧
    frobInner (localFrameOuterUpdate G' A') W' =
      frobInner (localFrameOuterUpdate G A) W ∧
    frobInner W' W' = frobInner W W ∧
    (A' * (W' + alpha • W' + beta • localFrameOuterUpdate G' A')ᵀ) * Qout =
      A * (W + alpha • W + beta • localFrameOuterUpdate G A)ᵀ) ∧
  (∀ {d : ℕ}, 2 ≤ d →
    (∀ (alpha : ℝ) (Q : Matrix (Fin d) (Fin d) ℝ),
      Q * Qᵀ = 1 →
      Q * (alpha • (1 : Matrix (Fin d) (Fin d) ℝ)) * Qᵀ =
        alpha • (1 : Matrix (Fin d) (Fin d) ℝ)) ∧
    (∀ u v : Fin d → ℝ,
      (∃ i : Fin d, u i ≠ 0) →
      (∃ j : Fin d, v j ≠ 0) →
      ∃ Q : Matrix (Fin d) (Fin d) ℝ,
        Qᵀ * Q = 1 ∧ Q * Qᵀ = 1 ∧
        Q * Matrix.of (fun i j => u i * v j) * Qᵀ ≠
          Matrix.of (fun i j => u i * v j)))

end Muat.Extensions
