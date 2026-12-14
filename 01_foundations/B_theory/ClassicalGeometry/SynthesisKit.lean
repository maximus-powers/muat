import ClassicalGeometry.CompactFamily

namespace Muat.ClassicalGeometry

universe uJ uZ uW uX

/-- A subject-request index determines both an observation and a target.
The decoder sees only the observation. -/
structure SynthesisProblem (J : Type uJ) (Z : Type uZ) (W : Type uW) (X : Type uX) where
  observe : J → Z
  target : J → X → ℝ
  realize : W → X → ℝ

variable {J : Type uJ} {Z : Type uZ} {W : Type uW} {X : Type uX}

/-- A continuous choice of weights with uniform residual and receiver stability. -/
structure WeightCertificate [TopologicalSpace Z] [PseudoMetricSpace W]
    (p : SynthesisProblem J Z W X) (a : ℝ) where
  nonneg : 0 ≤ a
  weights : Z → W
  continuous : Continuous weights
  fit : ∀ j x, |p.realize (weights (p.observe j)) x - p.target j x| ≤ a
  stable : ∀ e : ℝ, 0 < e → ∃ δ : ℝ, 0 < δ ∧ ∀ z v, dist v (weights z) < δ →
    ∀ x, |p.realize v x - p.realize (weights z) x| ≤ e

namespace WeightCertificate

variable [TopologicalSpace Z] [PseudoMetricSpace W] {p : SynthesisProblem J Z W X} {a : ℝ}

/-- One observation-only decoder approximates the entire family up to any slack. -/
theorem synthesize (c : WeightCertificate p a) {D : Set (Z → W)}
    (dense : UniformDecoderDense D) {t : ℝ} (ht : 0 < t) :
    ∃ H ∈ D, (∀ j x, |p.realize (H (p.observe j)) x - p.target j x| ≤ a + t/2) ∧
      (⨆ jx : J × X, |p.realize (H (p.observe jx.1)) jx.2 - p.target jx.1 jx.2|) < a + t := by
  obtain ⟨H, hH, approx, _⟩ := decoder_pullback_synthesis dense p.observe c.weights c.continuous
    p.realize (fun j x => p.realize (c.weights (p.observe j)) x) (fun _ _ => rfl) c.stable ht
  have bound (j : J) (x : X) : |p.realize (H (p.observe j)) x - p.target j x| ≤ a + t/2 := by
    apply (abs_sub_le _ (p.realize (c.weights (p.observe j)) x) _).trans
    linarith only [approx j x, c.fit j x]
  exact ⟨H, hH, bound, (Real.iSup_le (fun jx : J × X => bound jx.1 jx.2)
    (add_nonneg c.nonneg (half_pos ht).le)).trans_lt (by linarith)⟩

/-- An exact selection has residual zero. -/
def ofExact (p : SynthesisProblem J Z W X) (w : Z → W) (hw : Continuous w)
    (exactFit : ∀ j x, p.realize (w (p.observe j)) x = p.target j x)
    (stable : ∀ e : ℝ, 0 < e → ∃ δ : ℝ, 0 < δ ∧ ∀ z v, dist v (w z) < δ →
      ∀ x, |p.realize v x - p.realize (w z) x| ≤ e) : WeightCertificate p 0 :=
  ⟨le_rfl, w, hw, fun j x => by simp [exactFit j x], stable⟩

/-- On a positive tube the Lipschitz estimate holds also at perturbed weights. -/
def ofLipschitzTube (p : SynthesisProblem J Z W X) (ha : 0 ≤ a)
    (w : Z → W) (hw : Continuous w) (fit : ∀ j x, |p.realize (w (p.observe j)) x - p.target j x| ≤ a)
    (B : Set W) {ρ L : ℝ} (hρ : 0 < ρ) (hL : 0 ≤ L)
    (tube : ∀ z v, dist v (w z) < ρ → v ∈ B)
    (lip : ∀ u ∈ B, ∀ v ∈ B, ∀ x, |p.realize u x - p.realize v x| ≤ L * dist u v) :
    WeightCertificate p a := by
  refine ⟨ha, w, hw, fit, ?_⟩
  intro e he
  have hpos : 0 < L + 1 := by linarith
  refine ⟨min ρ (e/(L+1)), lt_min hρ (div_pos he hpos), ?_⟩
  intro z v hv x
  have h := lip v (tube z v (hv.trans_le (min_le_left ..))) (w z) (tube z _ (by simpa using hρ)) x
  have h' := (lt_div_iff₀ hpos).mp (hv.trans_le (min_le_right ..))
  linarith only [h, h', dist_nonneg (x := v) (y := w z), mul_comm L (dist v (w z))]

/-- A continuous coefficient map with known residual certifies a finite dictionary head. -/
noncomputable def ofBasisHead {ι : Type*} [Fintype ι] [TopologicalSpace X] [CompactSpace X]
    (observe : J → Z) (target : J → X → ℝ) (basis : ι → C(X, ℝ))
    (ha : 0 ≤ a) (w : Z → ι → ℝ) (hw : Continuous w)
    (fit : ∀ j x, |basisHead basis (w (observe j)) x - target j x| ≤ a) :
    WeightCertificate (⟨observe, target, fun v x => basisHead basis v x⟩ :
      SynthesisProblem J Z (ι → ℝ) X) a := by
  apply ofLipschitzTube _ ha w hw fit Set.univ (ρ := 1) (L := ∑ i, ‖basis i‖)
    zero_lt_one (Finset.sum_nonneg (fun _ _ => norm_nonneg _)) (fun _ _ _ => Set.mem_univ _)
  intro u _ v _ x
  change |basisHead basis u x - basisHead basis v x| ≤ _
  rw [← Real.dist_eq, mul_comm]
  exact (ContinuousMap.dist_apply_le_dist x).trans (basisHead_stable basis u v)

end WeightCertificate
end Muat.ClassicalGeometry
