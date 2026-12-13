import Mathlib.LinearAlgebra.Basis.VectorSpace
import MuatExtensions.FrameworkWave4Spec

noncomputable section

namespace Muat.Extensions

open scoped BigOperators Matrix

def chunkLinearOut {N m d : ℕ}
    (W : Matrix (Fin m) (Fin d) ℝ)
    (X : Matrix (Fin N) (Fin d) ℝ) : Matrix (Fin N) (Fin m) ℝ :=
  X * Wᵀ

def fullChunkHNormSq {N m d1 d2 : ℕ}
    (dW1 : Matrix (Fin m) (Fin d1) ℝ)
    (dW2 : Matrix (Fin m) (Fin d2) ℝ)
    (X1 : Matrix (Fin N) (Fin d1) ℝ)
    (X2 : Matrix (Fin N) (Fin d2) ℝ) : ℝ :=
  frobInner (chunkLinearOut dW1 X1 + chunkLinearOut dW2 X2)
    (chunkLinearOut dW1 X1 + chunkLinearOut dW2 X2)

def diagChunkHNormSq {N m d1 d2 : ℕ}
    (dW1 : Matrix (Fin m) (Fin d1) ℝ)
    (dW2 : Matrix (Fin m) (Fin d2) ℝ)
    (X1 : Matrix (Fin N) (Fin d1) ℝ)
    (X2 : Matrix (Fin N) (Fin d2) ℝ) : ℝ :=
  frobInner (chunkLinearOut dW1 X1) (chunkLinearOut dW1 X1) +
    frobInner (chunkLinearOut dW2 X2) (chunkLinearOut dW2 X2)

def crossChunkCovPairing {N m d1 d2 : ℕ}
    (dW1 : Matrix (Fin m) (Fin d1) ℝ)
    (dW2 : Matrix (Fin m) (Fin d2) ℝ)
    (X1 : Matrix (Fin N) (Fin d1) ℝ)
    (X2 : Matrix (Fin N) (Fin d2) ℝ) : ℝ :=
  frobInner (chunkLinearOut dW1 X1) (chunkLinearOut dW2 X2)

def realVecDot {d : ℕ} (u v : Fin d → ℝ) : ℝ :=
  ∑ k : Fin d, u k * v k

def realVecNormSq {d : ℕ} (u : Fin d → ℝ) : ℝ :=
  ∑ k : Fin d, (u k) ^ 2

def cloneFeatureMat {m d : ℕ} (k : ℕ)
    (H : Matrix (Fin m) (Fin d) ℝ) : Matrix (Fin m) (Fin k × Fin d) ℝ :=
  fun t cj => H t cj.2

def scaleClonedWeightVec {d : ℕ} (k : ℕ)
    (w : Fin d → ℝ) : Fin k × Fin d → ℝ :=
  fun cj => w cj.2 / (k : ℝ)

def isoCloneFeatureMat {m d : ℕ} (k : ℕ)
    (H : Matrix (Fin m) (Fin d) ℝ) : Matrix (Fin m) (Fin k × Fin d) ℝ :=
  fun t cj => H t cj.2 / Real.sqrt (k : ℝ)

def dualBiasRidgeKernel {m : ℕ} {idx : Type} [Fintype idx]
    (H : Matrix (Fin m) idx ℝ) (lamF lamB : ℝ) : Matrix (Fin m) (Fin m) ℝ :=
  fun t s => (∑ j : idx, H t j * H s j) / lamF + 1 / lamB

def diagMat {r : ℕ} (s : Fin r → ℝ) : Matrix (Fin r) (Fin r) ℝ :=
  fun i j => if i = j then s i else 0

def matrixRowSpan {m N : ℕ}
    (Y : Matrix (Fin m) (Fin N) ℝ) : Submodule ℝ (Fin N → ℝ) :=
  Submodule.span ℝ (Set.range (fun i : Fin m => fun t : Fin N => Y i t))

abbrev ChunkSplittingCovarianceLossStmt : Prop :=
  (∀ {N m d1 d2 : ℕ}
      (dW1 : Matrix (Fin m) (Fin d1) ℝ)
      (dW2 : Matrix (Fin m) (Fin d2) ℝ)
      (X1 : Matrix (Fin N) (Fin d1) ℝ)
      (X2 : Matrix (Fin N) (Fin d2) ℝ),
    0 ≤ fullChunkHNormSq dW1 dW2 X1 X2 ∧
    0 ≤ diagChunkHNormSq dW1 dW2 X1 X2 ∧
    fullChunkHNormSq dW1 dW2 X1 X2 =
      diagChunkHNormSq dW1 dW2 X1 X2 + 2 * crossChunkCovPairing dW1 dW2 X1 X2 ∧
    (X1ᵀ * X2 = 0 →
      crossChunkCovPairing dW1 dW2 X1 X2 = 0 ∧
      fullChunkHNormSq dW1 dW2 X1 X2 = diagChunkHNormSq dW1 dW2 X1 X2) ∧
    (X1ᵀ * X1 = 1 →
      X2ᵀ * X2 = 1 →
      X1ᵀ * X2 = 0 →
      fullChunkHNormSq dW1 dW2 X1 X2 = frobInner dW1 dW1 + frobInner dW2 dW2)) ∧
  (∀ a : ℝ,
    a ≠ 0 →
    let X1 : Matrix (Fin 1) (Fin 1) ℝ := fun _ _ => 1
    let X2 : Matrix (Fin 1) (Fin 1) ℝ := fun _ _ => 1
    let dWPos : Matrix (Fin 1) (Fin 1) ℝ := fun _ _ => a
    let dWNeg : Matrix (Fin 1) (Fin 1) ℝ := fun _ _ => -a
    frobInner dWPos dWPos + frobInner dWNeg dWNeg = 2 * a ^ 2 ∧
    frobInner dWPos dWPos + frobInner dWPos dWPos = 2 * a ^ 2 ∧
    diagChunkHNormSq dWPos dWNeg X1 X2 = 2 * a ^ 2 ∧
    diagChunkHNormSq dWPos dWPos X1 X2 = 2 * a ^ 2 ∧
    0 < 2 * a ^ 2 ∧
    fullChunkHNormSq dWPos dWNeg X1 X2 = 0 ∧
    fullChunkHNormSq dWPos dWPos X1 X2 = 4 * a ^ 2)

abbrev ProbeRankEckartYoungAndAnchorBridgeStmt : Prop :=
  (∀ {d r : ℕ} (sigma : Fin d → ℝ) (S : Finset (Fin d)),
    r ≤ d →
    S.card = r →
    (∀ i : Fin d, 0 ≤ sigma i) →
    (∀ i j : Fin d, i ≤ j → sigma j ≤ sigma i) →
    let topR : Finset (Fin d) := Finset.univ.filter (fun i : Fin d => i.1 < r)
    topR.card = r ∧
    (∑ i ∈ S, (sigma i) ^ 2 ≤ ∑ i ∈ topR, (sigma i) ^ 2) ∧
    (∑ i ∈ Finset.univ \ topR, (sigma i) ^ 2 ≤
      ∑ i ∈ Finset.univ \ S, (sigma i) ^ 2)) ∧
  (let Qswap : Matrix (Fin 2) (Fin 2) ℝ := ![![0, 1], ![1, 0]]
   let W1 : Matrix (Fin 2) (Fin 2) ℝ := ![![1, 0], ![0, 2]]
   let W2 : Matrix (Fin 1) (Fin 2) ℝ := ![![1, 1]]
   let Uprobe : Matrix (Fin 2) (Fin 1) ℝ := ![![1], ![0]]
   Qswapᵀ * Qswap = 1 ∧
   Qswap * Qswapᵀ = 1 ∧
   (∀ X : Matrix (Fin 2) (Fin 1) ℝ,
     (W2 * Qswapᵀ) * ((Qswap * W1) * X) = W2 * (W1 * X)) ∧
   (Qswap * W1) * Uprobe ≠ W1 * Uprobe) ∧
  (∀ {m d dout : ℕ}
      (W1 : Matrix (Fin d) (Fin m) ℝ)
      (W2 : Matrix (Fin dout) (Fin d) ℝ)
      (Q : Matrix (Fin d) (Fin d) ℝ)
      (Xanc : Matrix (Fin m) (Fin d) ℝ)
      (Ranc : Matrix (Fin d) (Fin d) ℝ),
    Qᵀ * Q = 1 →
    Q * Qᵀ = 1 →
    (W1 * Xanc) * Ranc = 1 →
    let W1TreeB := Q * W1
    let W2TreeB := W2 * Qᵀ
    let HB := W1TreeB * Xanc
    let bridge := HB * Ranc
    (∀ X : Matrix (Fin m) (Fin 1) ℝ,
      W2TreeB * (W1TreeB * X) = W2 * (W1 * X)) ∧
    bridge = Q ∧
    bridgeᵀ * W1TreeB = W1 ∧
    W2TreeB * bridge = W2)

abbrev AlphaEditNullspaceCapacityWallStmt : Prop :=
  ((∀ {m d p : ℕ}
      (M : Matrix (Fin m) (Fin d) ℝ)
      (P : Matrix (Fin d) (Fin d) ℝ)
      (Hprot : Matrix (Fin d) (Fin p) ℝ),
      P * Hprot = 0 →
      (M * P) * Hprot = 0) ∧
    (∀ {d p : ℕ}
        (w : Fin d → ℝ)
        (hProt : Fin p → Fin d → ℝ)
        (c : Fin p → ℝ)
        (hPerp : Fin d → ℝ),
      (∀ j : Fin p, realVecDot w (hProt j) = 0) →
      realVecDot w (fun k => (∑ j : Fin p, c j * hProt j k) + hPerp k) =
        realVecDot w hPerp ∧
      (realVecDot w hPerp) ^ 2 ≤ realVecNormSq w * realVecNormSq hPerp)) ∧
  (∀ {d p B : ℕ}
      (hProt : Fin p → Fin d → ℝ)
      (hTgt : Fin B → Fin d → ℝ),
    LinearIndependent ℝ hProt →
    ((∀ y : Fin B → ℝ,
        ∃ w : Fin d → ℝ,
          (∀ j : Fin p, realVecDot w (hProt j) = 0) ∧
          (∀ b : Fin B, realVecDot w (hTgt b) = y b)) →
      p + B ≤ d) ∧
    (d < p + B →
      ∃ y : Fin B → ℝ,
        ∀ w : Fin d → ℝ,
          (∀ j : Fin p, realVecDot w (hProt j) = 0) →
          ∃ b : Fin B, realVecDot w (hTgt b) ≠ y b)) ∧
  (let hP1 : Fin 1 → Fin 2 → ℝ := ![![1, 0]]
   let hT2 : Fin 2 → Fin 2 → ℝ := ![![0, 1], ![1, 1]]
   LinearIndependent ℝ hP1 ∧
   (∀ w : Fin 2 → ℝ,
     realVecDot w (hP1 0) = 0 →
     realVecDot w (hT2 0) = realVecDot w (hT2 1)) ∧
   (∀ lam : ℝ,
     0 < lam →
     let wRidge : Fin 2 → ℝ := ![1 / (2 + lam), 0]
     realVecDot wRidge (hT2 1) - realVecDot wRidge (hT2 0) = 1 / (2 + lam) ∧
     0 < realVecDot wRidge (hT2 1) - realVecDot wRidge (hT2 0)))

abbrev WidthInvariantSpectralDampingStmt : Prop :=
  (∀ {m d c : ℕ}
      (H : Matrix (Fin m) (Fin d) ℝ)
      (alpha dY : Matrix (Fin m) (Fin c) ℝ)
      (lam : ℝ),
    (Hᵀ * H + lam • (1 : Matrix (Fin d) (Fin d) ℝ)) * Hᵀ =
      Hᵀ * (H * Hᵀ + lam • (1 : Matrix (Fin m) (Fin m) ℝ)) ∧
    ((H * Hᵀ + lam • (1 : Matrix (Fin m) (Fin m) ℝ)) * alpha = dY →
      (Hᵀ * H + lam • (1 : Matrix (Fin d) (Fin d) ℝ)) * (Hᵀ * alpha) = Hᵀ * dY ∧
      H * (Hᵀ * alpha) = dY - lam • alpha)) ∧
  (∀ {m d k : ℕ}
      (H : Matrix (Fin m) (Fin d) ℝ)
      (w : Fin d → ℝ)
      (b lam0 lamB : ℝ),
    1 ≤ k →
    0 < lam0 →
    0 < lamB →
    (∀ t : Fin m,
      (∑ cj : Fin k × Fin d,
        cloneFeatureMat k H t cj * scaleClonedWeightVec k w cj) + b =
      (∑ j : Fin d, H t j * w j) + b) ∧
    dualBiasRidgeKernel (cloneFeatureMat k H) ((k : ℝ) * lam0) lamB =
      dualBiasRidgeKernel H lam0 lamB ∧
    dualBiasRidgeKernel (isoCloneFeatureMat k H) lam0 lamB =
      dualBiasRidgeKernel H lam0 lamB) ∧
  (∀ (k : ℕ) (lam0 lamB delta : ℝ),
    2 ≤ k →
    0 < lam0 →
    0 < lamB →
    delta ≠ 0 →
    let H1 : Matrix (Fin 1) (Fin 1) ℝ := fun _ _ => 1
    let gBase := dualBiasRidgeKernel H1 lam0 lamB 0 0
    let gUnscaled := dualBiasRidgeKernel (cloneFeatureMat k H1) lam0 lamB 0 0
    gBase ≠ gUnscaled ∧
    (gUnscaled / (gUnscaled + 1)) * delta ≠ (gBase / (gBase + 1)) * delta)

abbrev ResidualSpanRankAndBalancedLoRAGaugeStmt : Prop :=
  (∀ {m r d N : ℕ}
      (B : Matrix (Fin m) (Fin r) ℝ)
      (A : Matrix (Fin r) (Fin d) ℝ)
      (H : Matrix (Fin d) (Fin N) ℝ)
      (dYreq : Matrix (Fin m) (Fin N) ℝ),
    Module.finrank ℝ (matrixRowSpan ((B * A) * H)) ≤ r ∧
    (r < Module.finrank ℝ (matrixRowSpan dYreq) →
      (B * A) * H ≠ dYreq)) ∧
  (∀ {m r d : ℕ}
      (B : Matrix (Fin m) (Fin r) ℝ)
      (A : Matrix (Fin r) (Fin d) ℝ)
      (s : Fin r → ℝ),
    (∀ l : Fin r, 0 < s l) →
    let Bs := B * diagMat s
    let As := diagMat (fun l => (s l)⁻¹) * A
    let Bavg := ((1 : ℝ) / 2) • (B + Bs)
    let Aavg := ((1 : ℝ) / 2) • (A + As)
    Bs * As = B * A ∧
    Bavg * Aavg =
      B * diagMat (fun l => 1 + (s l - 1) ^ 2 / (4 * s l)) * A ∧
    (∀ l : Fin r, s l ≠ 1 → 1 < 1 + (s l - 1) ^ 2 / (4 * s l))) ∧
  ((∀ {m r d : ℕ}
        (B : Matrix (Fin m) (Fin r) ℝ)
        (A : Matrix (Fin r) (Fin d) ℝ)
        (sigma s : Fin r → ℝ),
      (∀ l : Fin r, 0 < sigma l) →
      (∀ l : Fin r, 0 < s l) →
      Bᵀ * B = diagMat sigma →
      A * Aᵀ = diagMat sigma →
      let Bs := B * diagMat s
      let As := diagMat (fun l => (s l)⁻¹) * A
      ((Bsᵀ * Bs = As * Asᵀ) ↔ (∀ l : Fin r, s l = 1))) ∧
    (∀ sigma0 : ℝ,
      0 < sigma0 →
      let B1 : Matrix (Fin 1) (Fin 1) ℝ := fun _ _ => Real.sqrt sigma0
      let A1 : Matrix (Fin 1) (Fin 1) ℝ := fun _ _ => Real.sqrt sigma0
      let Bneg : Matrix (Fin 1) (Fin 1) ℝ := -B1
      let Aneg : Matrix (Fin 1) (Fin 1) ℝ := -A1
      B1ᵀ * B1 = diagMat ![sigma0] ∧
      A1 * A1ᵀ = diagMat ![sigma0] ∧
      Bnegᵀ * Bneg = diagMat ![sigma0] ∧
      Aneg * Anegᵀ = diagMat ![sigma0] ∧
      Bneg * Aneg = B1 * A1 ∧
      (((1 : ℝ) / 2) • (B1 + Bneg)) * (((1 : ℝ) / 2) • (A1 + Aneg)) = 0 ∧
      B1 * A1 ≠ 0) ∧
    (∀ {m r d : ℕ}
        (B : Matrix (Fin m) (Fin r) ℝ)
        (A : Matrix (Fin r) (Fin d) ℝ)
        (G Ginv : Matrix (Fin r) (Fin r) ℝ),
      G * Ginv = 1 →
      ((1 : ℝ) / 2) • (B * A + (B * G) * (Ginv * A)) = B * A))

end Muat.Extensions

end
