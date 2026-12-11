import MuatExtensions.FrameworkWave5Spec

noncomputable section

namespace Muat.Extensions

open scoped BigOperators Matrix

def iidDrawWeight {R k : ℕ} (p : Fin k → ℝ) (a : Fin R → Fin k) : ℝ :=
  ∏ t : Fin R, p (a t)

def empHistFreq {R k : ℕ} (a : Fin R → Fin k) (c : Fin k) : ℝ :=
  (∑ t : Fin R, if a t = c then (1 : ℝ) else 0) / (R : ℝ)

def expectedHistBrier (R : ℕ) {k : ℕ} (p q : Fin k → ℝ) : ℝ :=
  ∑ a : Fin R → Fin k, iidDrawWeight p a * l2DiffSq q (empHistFreq a)

def offDiagCollisionEst {R k : ℕ} (a : Fin R → Fin k) : ℝ :=
  (∑ t : Fin R, ∑ s ∈ Finset.univ.erase t, if a t = a s then (1 : ℝ) else 0) /
    ((R : ℝ) * ((R : ℝ) - 1))

def unbiasedExcessBrierEst {R k : ℕ} (q : Fin k → ℝ) (a : Fin R → Fin k) : ℝ :=
  l2DiffSq q (empHistFreq a) - (1 - offDiagCollisionEst a) / (R : ℝ)

def classOneHot {k : ℕ} (c : Fin k) (j : Fin k) : ℝ :=
  if j = c then 1 else 0

def sqrtDiagMat {m : ℕ} (w : Fin m → ℝ) : Matrix (Fin m) (Fin m) ℝ :=
  diagMat (fun i => Real.sqrt (w i))

def replicateRowsMat {n d : ℕ} (k : ℕ)
    (X : Matrix (Fin n) (Fin d) ℝ) : Matrix (Fin k × Fin n) (Fin d) ℝ :=
  fun ri j => X ri.2 j

def balancedTwoSubdomainGram {idxMaj idxRare : Type} [Fintype idxMaj] [Fintype idxRare]
    {d : ℕ}
    (Hmaj : Matrix idxMaj (Fin d) ℝ)
    (Hrare : Matrix idxRare (Fin d) ℝ) : Matrix (Fin d) (Fin d) ℝ :=
  ((1 : ℝ) / (Fintype.card idxMaj : ℝ)) • (Hmajᵀ * Hmaj) +
    ((1 : ℝ) / (Fintype.card idxRare : ℝ)) • (Hrareᵀ * Hrare)

def balancedTwoSubdomainRhs {idxMaj idxRare : Type} [Fintype idxMaj] [Fintype idxRare]
    {d c : ℕ}
    (Hmaj : Matrix idxMaj (Fin d) ℝ) (Ymaj : Matrix idxMaj (Fin c) ℝ)
    (Hrare : Matrix idxRare (Fin d) ℝ) (Yrare : Matrix idxRare (Fin c) ℝ) :
    Matrix (Fin d) (Fin c) ℝ :=
  ((1 : ℝ) / (Fintype.card idxMaj : ℝ)) • (Hmajᵀ * Ymaj) +
    ((1 : ℝ) / (Fintype.card idxRare : ℝ)) • (Hrareᵀ * Yrare)

def twoSubdomain1DObj (wMaj wRare : ℝ) (nMaj nRare : ℕ)
    (yMaj yRare lam theta : ℝ) : ℝ :=
  (nMaj : ℝ) * wMaj * (theta - yMaj) ^ 2 +
    (nRare : ℝ) * wRare * (theta - yRare) ^ 2 +
    lam * theta ^ 2

def unweightedShared1DRidgeSol (nMaj nRare : ℕ) (yMaj yRare lam : ℝ) : ℝ :=
  ((nMaj : ℝ) * yMaj + (nRare : ℝ) * yRare) / ((nMaj : ℝ) + (nRare : ℝ) + lam)

def balancedShared1DRidgeSol (yMaj yRare lam : ℝ) : ℝ :=
  (yMaj + yRare) / (2 + lam)

def subdomainMeanTV {N K : ℕ} (w : Fin N → ℝ) (S : Finset (Fin N))
    (p q : Fin N → Fin K → ℝ) : ℝ :=
  (∑ i ∈ S, w i * finiteTV (p i) (q i)) / weightedMass w S

def domainWeightedTV {N K : ℕ} (w : Fin N → ℝ)
    (p q : Fin N → Fin K → ℝ) : ℝ :=
  ∑ i : Fin N, w i * finiteTV (p i) (q i)

def sourceAnchoredSurface {N K : ℕ} (Dprot : Finset (Fin N))
    (pSrc pTilde : Fin N → Fin K → ℝ) (i : Fin N) : Fin K → ℝ :=
  if i ∈ Dprot then pSrc i else pTilde i

def alphaEditTwoVecMinNorm {d : ℕ} (u v : Fin d → ℝ) (delta : ℝ) : Fin d → ℝ :=
  let c := realVecDot u v
  fun k => (delta / (1 - c ^ 2)) * (u k - c * v k)

def twoLayerBlockOut {m dff d c : ℕ}
    (Y0 : Matrix (Fin m) (Fin c) ℝ)
    (Z : Matrix (Fin m) (Fin dff) ℝ)
    (W1 : Matrix (Fin dff) (Fin d) ℝ)
    (W2 : Matrix (Fin d) (Fin c) ℝ) : Matrix (Fin m) (Fin c) ℝ :=
  Y0 + (Z * W1) * W2

def twoLayerLinearizedShift {m dff d c : ℕ}
    (Z : Matrix (Fin m) (Fin dff) ℝ)
    (W1 dW1 : Matrix (Fin dff) (Fin d) ℝ)
    (W2 dW2 : Matrix (Fin d) (Fin c) ℝ) : Matrix (Fin m) (Fin c) ℝ :=
  (Z * W1) * dW2 + (Z * dW1) * W2

abbrev HistogramSampledExcessBrierAndCollisionUnbiasednessStmt : Prop :=
  (∀ {R k : ℕ} (p q : Fin k → ℝ),
    (∀ c : Fin k, 0 ≤ p c) →
    (∑ c : Fin k, p c) = 1 →
    1 ≤ R →
    (∀ a : Fin R → Fin k, 0 ≤ iidDrawWeight p a) ∧
    (∑ a : Fin R → Fin k, iidDrawWeight p a) = 1 ∧
    expectedHistBrier R p q =
      l2DiffSq q p + (1 - ∑ c : Fin k, (p c) ^ 2) / (R : ℝ)) ∧
  (let fairCoin : Fin 2 → ℝ := ![(1 : ℝ) / 2, (1 : ℝ) / 2]
   (∀ c : Fin 2, 0 ≤ fairCoin c) ∧
   (∑ c : Fin 2, fairCoin c) = 1 ∧
   l2DiffSq fairCoin fairCoin = 0 ∧
   expectedHistBrier 1 fairCoin fairCoin = (1 : ℝ) / 2 ∧
   expectedHistBrier 3 fairCoin fairCoin = (1 : ℝ) / 6 ∧
   expectedHistBrier 8 fairCoin fairCoin = (1 : ℝ) / 16) ∧
  ((∀ {R k : ℕ} (p q : Fin k → ℝ),
      (∀ c : Fin k, 0 ≤ p c) →
      (∑ c : Fin k, p c) = 1 →
      2 ≤ R →
      (∑ a : Fin R → Fin k, iidDrawWeight p a * offDiagCollisionEst a) =
        ∑ c : Fin k, (p c) ^ 2 ∧
      (∑ a : Fin R → Fin k, iidDrawWeight p a * unbiasedExcessBrierEst q a) =
        l2DiffSq q p) ∧
    (∀ {k : ℕ} (p q1 q2 : Fin k → ℝ),
      (∑ c : Fin k, p c) = 1 →
      (∑ c : Fin k, p c * (l2DiffSq q1 (classOneHot c) - l2DiffSq q2 (classOneHot c))) =
        l2DiffSq q1 p - l2DiffSq q2 p ∧
      expectedHistBrier 1 p q1 - expectedHistBrier 1 p q2 =
        l2DiffSq q1 p - l2DiffSq q2 p))

abbrev SubdomainWeightedDualGramWoodburyEquivalenceAndImbalanceCrowdingStmt : Prop :=
  (∀ {m d c : ℕ}
      (H : Matrix (Fin m) (Fin d) ℝ)
      (Y : Matrix (Fin m) (Fin c) ℝ)
      (w : Fin m → ℝ)
      (lam : ℝ),
    (∀ i : Fin m, 0 < w i) →
    0 < lam →
    let W := diagMat w
    let Whalf := sqrtDiagMat w
    let P := Hᵀ * W * H + lam • (1 : Matrix (Fin d) (Fin d) ℝ)
    let D := Whalf * H * Hᵀ * Whalf + lam • (1 : Matrix (Fin m) (Fin m) ℝ)
    Whalf * Whalf = W ∧
    (Hᵀ * Whalf) * D = P * (Hᵀ * Whalf) ∧
    (Hᵀ * W) * (H * Hᵀ * W + lam • (1 : Matrix (Fin m) (Fin m) ℝ)) = P * (Hᵀ * W) ∧
    (∃! dW : Matrix (Fin d) (Fin c) ℝ, P * dW = Hᵀ * W * Y) ∧
    (∃! alpha : Matrix (Fin m) (Fin c) ℝ, D * alpha = Whalf * Y) ∧
    (∀ (dW : Matrix (Fin d) (Fin c) ℝ) (alpha : Matrix (Fin m) (Fin c) ℝ),
      D * alpha = Whalf * Y →
      (P * ((Hᵀ * Whalf) * alpha) = Hᵀ * W * Y ∧
        (P * dW = Hᵀ * W * Y ↔ dW = (Hᵀ * Whalf) * alpha)))) ∧
  ((∀ {nMaj nRare d c k : ℕ}
        (Hmaj : Matrix (Fin nMaj) (Fin d) ℝ)
        (Ymaj : Matrix (Fin nMaj) (Fin c) ℝ)
        (Hrare : Matrix (Fin nRare) (Fin d) ℝ)
        (Yrare : Matrix (Fin nRare) (Fin c) ℝ)
        (dW : Matrix (Fin d) (Fin c) ℝ)
        (lam : ℝ),
      1 ≤ nMaj →
      1 ≤ nRare →
      1 ≤ k →
      balancedTwoSubdomainGram (replicateRowsMat k Hmaj) Hrare =
        balancedTwoSubdomainGram Hmaj Hrare ∧
      balancedTwoSubdomainRhs (replicateRowsMat k Hmaj) (replicateRowsMat k Ymaj)
          Hrare Yrare =
        balancedTwoSubdomainRhs Hmaj Ymaj Hrare Yrare ∧
      (((balancedTwoSubdomainGram (replicateRowsMat k Hmaj) Hrare +
          lam • (1 : Matrix (Fin d) (Fin d) ℝ)) * dW =
        balancedTwoSubdomainRhs (replicateRowsMat k Hmaj) (replicateRowsMat k Ymaj)
          Hrare Yrare) ↔
        ((balancedTwoSubdomainGram Hmaj Hrare +
          lam • (1 : Matrix (Fin d) (Fin d) ℝ)) * dW =
        balancedTwoSubdomainRhs Hmaj Ymaj Hrare Yrare))) ∧
    (∀ (nMaj nRare k : ℕ) (delta lam : ℝ),
      1 ≤ nMaj →
      1 ≤ nRare →
      2 ≤ k →
      delta ≠ 0 →
      0 < lam →
      let thetaUnw := unweightedShared1DRidgeSol nMaj nRare 0 delta lam
      let thetaUnwRep := unweightedShared1DRidgeSol (k * nMaj) nRare 0 delta lam
      let thetaBal := balancedShared1DRidgeSol 0 delta lam
      (∀ theta : ℝ,
        twoSubdomain1DObj 1 1 nMaj nRare 0 delta lam thetaUnw ≤
          twoSubdomain1DObj 1 1 nMaj nRare 0 delta lam theta ∧
        twoSubdomain1DObj (1 / (nMaj : ℝ)) (1 / (nRare : ℝ)) nMaj nRare 0 delta lam
            thetaBal ≤
          twoSubdomain1DObj (1 / (nMaj : ℝ)) (1 / (nRare : ℝ)) nMaj nRare 0 delta lam
            theta) ∧
      (thetaBal - delta) ^ 2 = ((1 + lam) / (2 + lam)) ^ 2 * delta ^ 2 ∧
      (thetaUnw - delta) ^ 2 =
        (((nMaj : ℝ) + lam) / ((nMaj : ℝ) + (nRare : ℝ) + lam)) ^ 2 * delta ^ 2 ∧
      (thetaUnw - delta) ^ 2 < (thetaUnwRep - delta) ^ 2 ∧
      (((thetaBal - delta) ^ 2 < (thetaUnw - delta) ^ 2) ↔
        (1 + lam) * (nRare : ℝ) < (nMaj : ℝ) + lam)) ∧
    ((balancedShared1DRidgeSol 0 1 ((7 : ℝ) / 20) - 1) ^ 2 =
        (27 : ℝ) ^ 2 / (47 : ℝ) ^ 2 ∧
      (unweightedShared1DRidgeSol 84 12 0 1 ((7 : ℝ) / 20) - 1) ^ 2 =
        (1687 : ℝ) ^ 2 / (1927 : ℝ) ^ 2 ∧
      (balancedShared1DRidgeSol 0 1 ((7 : ℝ) / 20) - 1) ^ 2 <
        (unweightedShared1DRidgeSol 84 12 0 1 ((7 : ℝ) / 20) - 1) ^ 2))

abbrev UpstreamSurfaceCorruptionPropagationAndSourceAnchoredMaskingGainStmt : Prop :=
  (∀ {N K : ℕ} (w : Fin N → ℝ) (Dprot : Finset (Fin N))
      (pSrc pTilde q : Fin N → Fin K → ℝ),
    (∀ i : Fin N, 0 ≤ w i) →
    (∑ i : Fin N, w i) = 1 →
    0 < weightedMass w Dprot →
    let alphaProt := weightedMass w Dprot
    let alphaEdit := weightedMass w (Finset.univ \ Dprot)
    0 ≤ alphaEdit ∧
    0 ≤ alphaProt ∧
    alphaEdit + alphaProt = 1 ∧
    (∀ i ∈ Dprot,
      finiteTV (pTilde i) (pSrc i) - finiteTV (q i) (pTilde i) ≤
        finiteTV (q i) (pSrc i)) ∧
    subdomainMeanTV w Dprot pTilde pSrc - subdomainMeanTV w Dprot q pTilde ≤
      subdomainMeanTV w Dprot q pSrc ∧
    (subdomainMeanTV w Dprot q pTilde = 0 →
      subdomainMeanTV w Dprot q pSrc = subdomainMeanTV w Dprot pTilde pSrc)) ∧
  (∀ {N K : ℕ} (w : Fin N → ℝ) (Dprot : Finset (Fin N))
      (pSrc pStar pTilde : Fin N → Fin K → ℝ),
    (∀ i : Fin N, 0 ≤ w i) →
    (∑ i : Fin N, w i) = 1 →
    (∀ i ∈ Dprot, pStar i = pSrc i) →
    0 < weightedMass w Dprot →
    let alphaProt := weightedMass w Dprot
    let pAnc := sourceAnchoredSurface Dprot pSrc pTilde
    subdomainMeanTV w Dprot pAnc pSrc = 0 ∧
    domainWeightedTV w pAnc pStar =
      domainWeightedTV w pTilde pStar -
        alphaProt * subdomainMeanTV w Dprot pTilde pSrc ∧
    domainWeightedTV w pAnc pStar ≤ domainWeightedTV w pTilde pStar ∧
    (0 < subdomainMeanTV w Dprot pTilde pSrc →
      domainWeightedTV w pAnc pStar < domainWeightedTV w pTilde pStar)) ∧
  (let wObs : Fin 2 → ℝ := ![(11 : ℝ) / 12, (1 : ℝ) / 12]
   let DprotObs : Finset (Fin 2) := {1}
   let pSrcObs : Fin 2 → Fin 2 → ℝ := fun _ => ![1, 0]
   let pStarObs : Fin 2 → Fin 2 → ℝ := ![![(1 : ℝ) / 2, (1 : ℝ) / 2], ![1, 0]]
   let pTildeObs : Fin 2 → Fin 2 → ℝ :=
     ![![(268 : ℝ) / 500, (232 : ℝ) / 500], ![(1509 : ℝ) / 2000, (491 : ℝ) / 2000]]
   let pAncObs := sourceAnchoredSurface DprotObs pSrcObs pTildeObs
   (∀ i : Fin 2, 0 ≤ wObs i) ∧
   (∑ i : Fin 2, wObs i) = 1 ∧
   weightedMass wObs DprotObs = (1 : ℝ) / 12 ∧
   (∀ i : Fin 2, (∀ c : Fin 2, 0 ≤ pTildeObs i c) ∧ (∑ c : Fin 2, pTildeObs i c) = 1) ∧
   subdomainMeanTV wObs DprotObs pTildeObs pSrcObs = (491 : ℝ) / 2000 ∧
   subdomainMeanTV wObs DprotObs pAncObs pSrcObs = 0 ∧
   domainWeightedTV wObs pTildeObs pStarObs -
     domainWeightedTV wObs pAncObs pStarObs = (491 : ℝ) / 24000 ∧
   (∀ qObs : Fin 2 → Fin 2 → ℝ,
     subdomainMeanTV wObs DprotObs qObs pTildeObs ≤ (11 : ℝ) / 200 →
     (381 : ℝ) / 2000 ≤ subdomainMeanTV wObs DprotObs qObs pSrcObs))

abbrev PreEditMRISubspaceCosineMinNormBlowupBoundStmt : Prop :=
  (∀ {d : ℕ} (u v w : Fin d → ℝ) (delta : ℝ),
    realVecNormSq u = 1 →
    realVecNormSq v = 1 →
    |realVecDot u v| < 1 →
    realVecDot w v = 0 →
    realVecDot w u = delta →
    delta ^ 2 / (1 - (realVecDot u v) ^ 2) ≤ realVecNormSq w) ∧
  (∀ {d : ℕ} (u v : Fin d → ℝ) (delta : ℝ),
    realVecNormSq u = 1 →
    realVecNormSq v = 1 →
    |realVecDot u v| < 1 →
    let c := realVecDot u v
    let wStar := alphaEditTwoVecMinNorm u v delta
    0 < 1 - c ^ 2 ∧
    realVecDot wStar v = 0 ∧
    realVecDot wStar u = delta ∧
    realVecNormSq wStar = delta ^ 2 / (1 - c ^ 2) ∧
    (∀ w : Fin d → ℝ,
      (realVecDot w v = 0 ∧ realVecDot w u = delta ∧
        realVecNormSq w = delta ^ 2 / (1 - c ^ 2)) ↔
      w = wStar)) ∧
  ((∀ (c delta : ℝ),
      |c| < 1 →
      let u2 : Fin 2 → ℝ := ![1, 0]
      let v2 : Fin 2 → ℝ := ![c, Real.sqrt (1 - c ^ 2)]
      realVecNormSq u2 = 1 ∧
      realVecNormSq v2 = 1 ∧
      realVecDot u2 v2 = c ∧
      realVecNormSq (alphaEditTwoVecMinNorm u2 v2 delta) =
        delta ^ 2 / (1 - c ^ 2)) ∧
    (∀ (M delta : ℝ),
      0 < M →
      delta ≠ 0 →
      ∃ (u v : Fin 2 → ℝ),
        realVecNormSq u = 1 ∧
        realVecNormSq v = 1 ∧
        |realVecDot u v| < 1 ∧
        ∀ w : Fin 2 → ℝ,
          realVecDot w v = 0 →
          realVecDot w u = delta →
          M < realVecNormSq w) ∧
    (∀ {d : ℕ} (u v : Fin d → ℝ) (delta : ℝ),
      realVecNormSq u = 1 →
      realVecNormSq v = 1 →
      |realVecDot u v| = 1 →
      delta ≠ 0 →
      ∀ w : Fin d → ℝ,
        realVecDot w v = 0 →
        realVecDot w u ≠ delta))

abbrev TwoLayerBlockwiseLinearizedFeatureSpanExpansionStmt : Prop :=
  (∀ {m dff d c : ℕ}
      (Y0 : Matrix (Fin m) (Fin c) ℝ)
      (Z : Matrix (Fin m) (Fin dff) ℝ)
      (W1 dW1 : Matrix (Fin dff) (Fin d) ℝ)
      (W2 dW2 : Matrix (Fin d) (Fin c) ℝ),
    let H := Z * W1
    (W1 + dW1) * (W2 + dW2) - W1 * W2 =
      W1 * dW2 + dW1 * W2 + dW1 * dW2 ∧
    twoLayerBlockOut Y0 Z (W1 + dW1) (W2 + dW2) -
        twoLayerBlockOut Y0 Z W1 W2 =
      twoLayerLinearizedShift Z W1 dW1 W2 dW2 + (Z * dW1) * dW2 ∧
    twoLayerLinearizedShift Z W1 dW1 W2 dW2 =
      H * dW2 + (Z * dW1) * W2 ∧
    matrixRowSpan (H * dW2)ᵀ ≤ matrixRowSpan Hᵀ ∧
    Module.finrank ℝ (matrixRowSpan (H * dW2)ᵀ) ≤ d) ∧
  (let Z4 : Matrix (Fin 4) (Fin 4) ℝ := 1
   let W1Base : Matrix (Fin 4) (Fin 2) ℝ :=
     ![![1, 0], ![0, 1], ![0, 0], ![0, 0]]
   let W2Base : Matrix (Fin 2) (Fin 2) ℝ :=
     ![![1, 0], ![0, 0]]
   let H4 := Z4 * W1Base
   let dYStar : Matrix (Fin 4) (Fin 2) ℝ :=
     ![![0, 0], ![0, 1], ![1, 0], ![0, 1]]
   let dW1Joint : Matrix (Fin 4) (Fin 2) ℝ :=
     ![![0, 0], ![0, 0], ![1, 0], ![0, 1]]
   let dW2Joint : Matrix (Fin 2) (Fin 2) ℝ :=
     ![![0, 0], ![0, 1]]
   Module.finrank ℝ (matrixRowSpan H4ᵀ) = 2 ∧
   (∀ dW2 : Matrix (Fin 2) (Fin 2) ℝ,
     2 ≤ frobInner (H4 * dW2 - dYStar) (H4 * dW2 - dYStar)) ∧
   frobInner (H4 * dW2Joint - dYStar) (H4 * dW2Joint - dYStar) = 2 ∧
   (∀ dW1 : Matrix (Fin 4) (Fin 2) ℝ,
     2 ≤ frobInner ((Z4 * dW1) * W2Base - dYStar) ((Z4 * dW1) * W2Base - dYStar)) ∧
   (Z4 * (W1Base + dW1Joint)) * (W2Base + dW2Joint) - (Z4 * W1Base) * W2Base =
     dYStar ∧
   frobInner
     (((Z4 * (W1Base + dW1Joint)) * (W2Base + dW2Joint) - (Z4 * W1Base) * W2Base) -
       dYStar)
     (((Z4 * (W1Base + dW1Joint)) * (W2Base + dW2Joint) - (Z4 * W1Base) * W2Base) -
       dYStar) = 0)

end Muat.Extensions

end
