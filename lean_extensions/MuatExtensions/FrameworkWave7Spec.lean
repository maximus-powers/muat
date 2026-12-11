import MuatExtensions.FrameworkWave6Spec

noncomputable section

namespace Muat.Extensions

open scoped BigOperators Matrix

def uniformQuant (Δ : ℝ) (w : ℝ) : ℝ :=
  Δ * (Int.floor (w / Δ + 1 / 2) : ℝ)

def uniformQuantVec {d : ℕ} (Δ : ℝ) (v : Fin d → ℝ) (j : Fin d) : ℝ :=
  uniformQuant Δ (v j)

def uniformQuantMat {o d : ℕ} (Δ : ℝ)
    (W : Matrix (Fin o) (Fin d) ℝ) : Matrix (Fin o) (Fin d) ℝ :=
  fun i j => uniformQuant Δ (W i j)

def matVecMul {m d : ℕ} (M : Matrix (Fin m) (Fin d) ℝ)
    (v : Fin d → ℝ) (i : Fin m) : ℝ :=
  ∑ j : Fin d, M i j * v j

def realVecNorm {d : ℕ} (u : Fin d → ℝ) : ℝ :=
  Real.sqrt (realVecNormSq u)

def ridgeNormalMat {n d : ℕ} (S : Matrix (Fin n) (Fin d) ℝ)
    (lam : ℝ) : Matrix (Fin d) (Fin d) ℝ :=
  Sᵀ * S + lam • (1 : Matrix (Fin d) (Fin d) ℝ)

def ridgeNormalRhs {n d : ℕ} (S : Matrix (Fin n) (Fin d) ℝ)
    (y : Fin n → ℝ) : Fin d → ℝ :=
  matVecMul Sᵀ y

def coarsePushforward {K G : ℕ} (g : Fin K → Fin G)
    (p : Fin K → ℝ) (c : Fin G) : ℝ :=
  ∑ k ∈ Finset.univ.filter (fun k : Fin K => g k = c), p k

abbrev QuantizationCellMarginWeightCollapseVsHNormStmt : Prop :=
  ((∀ {o d : ℕ} (Δ : ℝ) (K : Matrix (Fin o) (Fin d) ℤ)
        (W₁ W₂ : Matrix (Fin o) (Fin d) ℝ),
      0 < Δ →
      W₁ ≠ W₂ →
      (∀ (i : Fin o) (j : Fin d), |W₁ i j - (K i j : ℝ) * Δ| < Δ / 2) →
      (∀ (i : Fin o) (j : Fin d), |W₂ i j - (K i j : ℝ) * Δ| < Δ / 2) →
      uniformQuantMat Δ W₁ = uniformQuantMat Δ W₂ ∧
      (∀ {p : ℕ} (f : Matrix (Fin o) (Fin d) ℝ → Fin p → ℝ),
        f (uniformQuantMat Δ W₁) = f (uniformQuantMat Δ W₂)) ∧
      (∃ (i₀ : Fin o) (j₀ : Fin d), W₁ i₀ j₀ ≠ W₂ i₀ j₀) ∧
      (∀ (i₀ : Fin o) (j₀ : Fin d) (M : ℝ),
        W₁ i₀ j₀ ≠ W₂ i₀ j₀ →
        0 < M →
        ∃ h : Fin d → ℝ,
          (∀ j : Fin d, j ≠ j₀ → h j = 0) ∧
          M < ∑ i : Fin o,
            ((∑ j : Fin d, W₁ i j * h j) - (∑ j : Fin d, W₂ i j * h j)) ^ 2)) ∧
    (∀ {o d : ℕ} (Δ : ℝ) (K : Matrix (Fin o) (Fin d) ℤ),
      1 ≤ o →
      1 ≤ d →
      0 < Δ →
      ∃ W₁ W₂ : Matrix (Fin o) (Fin d) ℝ,
        W₁ ≠ W₂ ∧
        (∀ (i : Fin o) (j : Fin d), |W₁ i j - (K i j : ℝ) * Δ| < Δ / 2) ∧
        (∀ (i : Fin o) (j : Fin d), |W₂ i j - (K i j : ℝ) * Δ| < Δ / 2))) ∧
  ((∀ {m o d : ℕ} (Δ : ℝ)
        (W : Matrix (Fin o) (Fin d) ℝ)
        (H : Matrix (Fin m) (Fin d) ℝ),
      let ΔWq : Matrix (Fin o) (Fin d) ℝ :=
        fun i j => uniformQuant Δ (W i j) - W i j
      (∑ r : Fin m, ∑ i : Fin o,
        ((∑ j : Fin d, uniformQuant Δ (W i j) * H r j) -
          (∑ j : Fin d, W i j * H r j)) ^ 2) =
        (∑ i : Fin o, ∑ j : Fin d, ∑ k : Fin d,
          ΔWq i j * (∑ r : Fin m, H r j * H r k) * ΔWq i k) ∧
      ((∀ (r : Fin m) (i : Fin o), ∑ j : Fin d, ΔWq i j * H r j = 0) →
        (∑ r : Fin m, ∑ i : Fin o,
          ((∑ j : Fin d, uniformQuant Δ (W i j) * H r j) -
            (∑ j : Fin d, W i j * H r j)) ^ 2) = 0)) ∧
    (let Wker : Matrix (Fin 1) (Fin 2) ℝ := ![![(1 : ℝ) / 4, -((1 : ℝ) / 4)]]
     let Hker : Matrix (Fin 1) (Fin 2) ℝ := ![![1, 1]]
     let ΔWqKer : Matrix (Fin 1) (Fin 2) ℝ :=
       fun i j => uniformQuant 1 (Wker i j) - Wker i j
     ΔWqKer ≠ 0 ∧
     Hker ≠ 0 ∧
     (∀ (r : Fin 1) (i : Fin 1), ∑ j : Fin 2, ΔWqKer i j * Hker r j = 0) ∧
     (∑ r : Fin 1, ∑ i : Fin 1,
       ((∑ j : Fin 2, uniformQuant 1 (Wker i j) * Hker r j) -
         (∑ j : Fin 2, Wker i j * Hker r j)) ^ 2) = 0))

abbrev PostEditRequantizationAnnihilationVsFrozenBaseDeltaStmt : Prop :=
  (∀ {m o d : ℕ} (Δ μ : ℝ)
      (K : Matrix (Fin o) (Fin d) ℤ)
      (W δ : Matrix (Fin o) (Fin d) ℝ)
      (H : Matrix (Fin m) (Fin d) ℝ),
    0 < Δ →
    0 ≤ μ →
    μ < Δ / 2 →
    (∀ (i : Fin o) (j : Fin d), |W i j - (K i j : ℝ) * Δ| ≤ μ) →
    (∀ (i : Fin o) (j : Fin d), |δ i j| < Δ / 2 - μ) →
    uniformQuantMat Δ (W + δ) = uniformQuantMat Δ W ∧
    uniformQuantMat Δ (W + δ) * Hᵀ - uniformQuantMat Δ W * Hᵀ = 0) ∧
  ((∀ {m o d : ℕ} (Δ : ℝ)
        (W δ : Matrix (Fin o) (Fin d) ℝ)
        (Hq H32 : Matrix (Fin m) (Fin d) ℝ),
      (uniformQuantMat Δ W * Hqᵀ + δ * Hqᵀ) - uniformQuantMat Δ W * Hqᵀ = δ * Hqᵀ ∧
      ((W + δ) * H32ᵀ - W * H32ᵀ) = δ * H32ᵀ ∧
      (δ * Hqᵀ - δ * H32ᵀ) = δ * (Hq - H32)ᵀ ∧
      frobInner (δ * (Hq - H32)ᵀ) (δ * (Hq - H32)ᵀ) ≤
        frobInner δ δ * frobInner (Hq - H32) (Hq - H32)) ∧
    (let Wbase : Matrix (Fin 1) (Fin 1) ℝ := ![![(1 : ℝ) / 5]]
     let δedit : Matrix (Fin 1) (Fin 1) ℝ := ![![(1 : ℝ) / 5]]
     let H1 : Matrix (Fin 1) (Fin 1) ℝ := ![![1]]
     δedit ≠ 0 ∧
     uniformQuantMat 1 (Wbase + δedit) = uniformQuantMat 1 Wbase ∧
     uniformQuantMat 1 (Wbase + δedit) * H1ᵀ - uniformQuantMat 1 Wbase * H1ᵀ = 0 ∧
     (Wbase + δedit) * H1ᵀ - Wbase * H1ᵀ ≠ 0 ∧
     (uniformQuantMat 1 Wbase * H1ᵀ + δedit * H1ᵀ) - uniformQuantMat 1 Wbase * H1ᵀ =
       (Wbase + δedit) * H1ᵀ - Wbase * H1ᵀ))

abbrev QuantizedSubjectEncoderTrainingTransferToFp32BoundStmt : Prop :=
  ((∀ {d : ℕ}
        (A ΔA : Matrix (Fin d) (Fin d) ℝ)
        (w32 wq b b' δ_meta s_test : Fin d → ℝ)
        (lam : ℝ),
      matVecMul A w32 = b →
      matVecMul (A + ΔA) wq = b' →
      matVecMul (A + ΔA) (wq - w32) = (b' - b) - matVecMul ΔA w32 ∧
      |realVecDot (wq + δ_meta) s_test - realVecDot w32 s_test| ≤
        (realVecNorm (wq - w32) + realVecNorm δ_meta) * realVecNorm s_test ∧
      (0 < lam →
        (∀ v : Fin d → ℝ, lam * realVecNormSq v ≤ realVecDot v (matVecMul (A + ΔA) v)) →
        realVecNorm (wq - w32) ≤
          (1 / lam) * realVecNorm ((b' - b) - matVecMul ΔA w32) ∧
        |realVecDot (wq + δ_meta) s_test - realVecDot w32 s_test| ≤
          ((1 / lam) * realVecNorm ((b' - b) - matVecMul ΔA w32) +
            realVecNorm δ_meta) * realVecNorm s_test)) ∧
    (∀ {n d : ℕ}
        (S E_S : Matrix (Fin n) (Fin d) ℝ)
        (lam : ℝ)
        (v : Fin d → ℝ),
      let S_tilde := S + E_S
      lam * realVecNormSq v ≤
        realVecDot v (matVecMul (ridgeNormalMat S_tilde lam) v))) ∧
  (let Wtrain : Matrix (Fin 2) (Fin 2) ℝ :=
     ![![2, (1 : ℝ) / 3], ![-1, (2 : ℝ) / 3]]
   let hProbe : Fin 2 → ℝ := ![1, 0]
   let WtrainQ : Matrix (Fin 2) (Fin 2) ℝ := uniformQuantMat 1 Wtrain
   let yTrain : Fin 2 → ℝ := fun r => realVecDot (Wtrain r) hProbe
   let Strain32 : Matrix (Fin 2) (Fin 1) ℝ :=
     fun r _ => realVecDot (Wtrain r) hProbe
   let StrainQ : Matrix (Fin 2) (Fin 1) ℝ :=
     fun r _ => realVecDot (WtrainQ r) hProbe
   let wTestSilent : Fin 2 → ℝ := ![0, 1]
   WtrainQ ≠ Wtrain ∧
   StrainQ = Strain32 ∧
   (∀ lam : ℝ,
     0 < lam →
     (∃! w32 : Fin 2 → ℝ,
       matVecMul (ridgeNormalMat Wtrain lam) w32 = ridgeNormalRhs Wtrain yTrain) ∧
     (∃! wq : Fin 2 → ℝ,
       matVecMul (ridgeNormalMat WtrainQ lam) wq = ridgeNormalRhs WtrainQ yTrain) ∧
     (∀ w32 wq : Fin 2 → ℝ,
       matVecMul (ridgeNormalMat Wtrain lam) w32 = ridgeNormalRhs Wtrain yTrain →
       matVecMul (ridgeNormalMat WtrainQ lam) wq = ridgeNormalRhs WtrainQ yTrain →
       (realVecDot w32 wTestSilent - realVecDot wTestSilent hProbe) ^ 2 = 0 ∧
       0 < (realVecDot wq wTestSilent - realVecDot wTestSilent hProbe) ^ 2 ∧
       0 < (realVecDot wq wTestSilent - realVecDot w32 wTestSilent) ^ 2) ∧
     (∃! θBehQ : Fin 1 → ℝ,
       matVecMul (ridgeNormalMat StrainQ lam) θBehQ =
         ridgeNormalRhs StrainQ yTrain) ∧
     (∀ θBeh32 θBehQ : Fin 1 → ℝ,
       matVecMul (ridgeNormalMat Strain32 lam) θBeh32 =
         ridgeNormalRhs Strain32 yTrain →
       matVecMul (ridgeNormalMat StrainQ lam) θBehQ =
         ridgeNormalRhs StrainQ yTrain →
       θBehQ = θBeh32 ∧
       (∀ wTest : Fin 2 → ℝ,
         (realVecDot θBehQ ![realVecDot wTest hProbe] -
           realVecDot θBeh32 ![realVecDot wTest hProbe]) ^ 2 = 0) ∧
       (realVecDot θBehQ ![realVecDot wTestSilent hProbe] -
         realVecDot wTestSilent hProbe) ^ 2 = 0)) ∧
   (∃! θBehOls : Fin 1 → ℝ,
     matVecMul (StrainQᵀ * StrainQ) θBehOls = ridgeNormalRhs StrainQ yTrain) ∧
   (∀ θBehOls : Fin 1 → ℝ,
     matVecMul (StrainQᵀ * StrainQ) θBehOls = ridgeNormalRhs StrainQ yTrain →
     ∀ wTest : Fin 2 → ℝ,
       (realVecDot θBehOls ![realVecDot wTest hProbe] -
         realVecDot wTest hProbe) ^ 2 = 0))

abbrev SparseToDenseMultiBehaviorSuperpositionAndRankKneeStmt : Prop :=
  (∀ {m K o d : ℕ}
      (E : (Fin m → ℝ) →ₗ[ℝ] (Fin K → ℝ))
      (D : (Fin K → ℝ) →ₗ[ℝ] Matrix (Fin o) (Fin d) ℝ)
      (Δs : Fin K → (Fin m → ℝ))
      (ΔW : Fin K → Matrix (Fin o) (Fin d) ℝ)
      (α : Fin K → ℝ)
      (η : Fin m → ℝ),
    (∀ k : Fin K, E (Δs k) = Pi.single k (1 : ℝ)) →
    (∀ k : Fin K, D (Pi.single k (1 : ℝ)) = ΔW k) →
    let Δs_dense : Fin m → ℝ := (∑ k : Fin K, α k • Δs k) + η
    E Δs_dense - α = E η ∧
    D (E Δs_dense) - (∑ k : Fin K, α k • ΔW k) = D (E η) ∧
    (η = 0 →
      E Δs_dense = α ∧
      D (E Δs_dense) = ∑ k : Fin K, α k • ΔW k)) ∧
  ((∀ {m B r : ℕ}
        (U : Matrix (Fin m) (Fin B) ℝ)
        (A : Matrix (Fin m) (Fin r) ℝ)
        (C : Matrix (Fin r) (Fin B) ℝ),
      r ≤ B →
      Uᵀ * U = 1 →
      Aᵀ * A = 1 →
      (B : ℝ) - (r : ℝ) ≤ ∑ i : Fin m, ∑ b : Fin B, (U i b - (A * C) i b) ^ 2) ∧
    (∀ {m B r : ℕ}
        (U : Matrix (Fin m) (Fin B) ℝ),
      r ≤ B →
      Uᵀ * U = 1 →
      ∃ (A : Matrix (Fin m) (Fin r) ℝ) (C : Matrix (Fin r) (Fin B) ℝ),
        Aᵀ * A = 1 ∧
        (∑ i : Fin m, ∑ b : Fin B, (U i b - (A * C) i b) ^ 2) = (B : ℝ) - (r : ℝ)) ∧
    (∀ {m B : ℕ},
      B ≤ m →
      ∃ U : Matrix (Fin m) (Fin B) ℝ, Uᵀ * U = 1))

abbrev CoarseRelabelingCollapseAndKnownQuantizerGallerySeparationStmt : Prop :=
  (∀ {K G : ℕ} (g : Fin K → Fin G) (i j : Fin K) (τ : ℝ),
    i ≠ j →
    g i = g j →
    0 ≤ τ →
    τ ≤ 1 →
    ∃ p q : Fin K → ℝ,
      (∀ k : Fin K, 0 ≤ p k) ∧
      (∑ k : Fin K, p k) = 1 ∧
      (∀ k : Fin K, 0 ≤ q k) ∧
      (∑ k : Fin K, q k) = 1 ∧
      ((1 : ℝ) / 2) * (∑ k : Fin K, |p k - q k|) = τ ∧
      finiteTV p q = τ ∧
      (∀ c : Fin G,
        (∑ k ∈ Finset.univ.filter (fun k : Fin K => g k = c), p k) =
          (∑ k ∈ Finset.univ.filter (fun k : Fin K => g k = c), q k)) ∧
      finiteTV (coarsePushforward g p) (coarsePushforward g q) = 0) ∧
  ((∀ {d : ℕ} (Δ : ℝ) (wStar wOther : Fin d → ℝ),
      realVecNormSq (uniformQuantVec Δ wStar - uniformQuantVec Δ wStar) = 0 ∧
      (uniformQuantVec Δ wStar ≠ uniformQuantVec Δ wOther →
        0 < realVecNormSq (uniformQuantVec Δ wStar - uniformQuantVec Δ wOther))) ∧
    (∃ (Δ : ℝ) (w₁ w₂ x : Fin 2 → ℝ),
      0 < Δ ∧
      0 < realVecDot w₁ x ∧
      realVecDot w₂ x < 0 ∧
      realVecDot (uniformQuantVec Δ w₁) x < 0 ∧
      realVecDot (uniformQuantVec Δ w₁) x = realVecDot w₂ x ∧
      realVecNormSq (uniformQuantVec Δ w₁ - uniformQuantVec Δ w₁) = 0 ∧
      0 < realVecNormSq (uniformQuantVec Δ w₁ - uniformQuantVec Δ w₂)))

end Muat.Extensions

end
