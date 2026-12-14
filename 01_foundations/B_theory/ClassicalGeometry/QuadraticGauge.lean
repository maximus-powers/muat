import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Tactic

namespace Muat.ClassicalGeometry

abbrev QuadraticWeights := ℝ × ℝ
abbrev QuadraticReadout := ℝ × ℝ × ℝ

/-- A minimal quadratic receiver with one adjustable direction. -/
def rankOneQuadratic (w x : QuadraticWeights) : ℝ := (w.1*x.1 + w.2*x.2)^2

def quadraticPanel (w : QuadraticWeights) : QuadraticReadout :=
  (rankOneQuadratic w (1,0), rankOneQuadratic w (0,1), rankOneQuadratic w (1,1))

/-- Three readings determine every entry of the symmetric rank-one matrix and the
realized quadratic form, even at a zero coordinate. -/
theorem quadratic_three_probe_identifiability {w v : QuadraticWeights}
    (h : quadraticPanel w = quadraticPanel v) :
    (w.1^2 = v.1^2 ∧ w.1*w.2 = v.1*v.2 ∧ w.2^2 = v.2^2) ∧
      ∀ x, rankOneQuadratic w x = rankOneQuadratic v x := by
  have h₁ := congrArg Prod.fst h
  have h₂ := congrArg (fun y : QuadraticReadout => y.2.1) h
  have h₃ := congrArg (fun y : QuadraticReadout => y.2.2) h
  simp [quadraticPanel, rankOneQuadratic] at h₁ h₂ h₃
  have h₁₂ : w.1*w.2 = v.1*v.2 := by nlinarith only [h₁, h₂, h₃]
  refine ⟨⟨h₁,h₁₂,h₂⟩,fun x => ?_⟩
  unfold rankOneQuadratic
  linear_combination x.1^2 * h₁ + (2*x.1*x.2)*h₁₂ + x.2^2*h₂

/-- A half-turn of the direction closes a full loop of quadratic functions. -/
noncomputable def quadraticDirection (θ : ℝ) : QuadraticWeights :=
  (Real.cos (θ/2), Real.sin (θ/2))

theorem quadratic_circle_monodromy_obstruction (H : QuadraticReadout → QuadraticWeights)
    (hH : Continuous H) :
    ∃ θ ∈ Set.Icc 0 (2 * Real.pi), ∃ x : QuadraticWeights,
      x.1^2 + x.2^2 = 1 ∧
      1 ≤ |rankOneQuadratic (H (quadraticPanel (quadraticDirection θ))) x -
        rankOneQuadratic (quadraticDirection θ) x| := by
  let u := quadraticDirection
  let d (θ : ℝ) := H (quadraticPanel (u θ))
  let φ (θ : ℝ) := (d θ).1 * (u θ).1 + (d θ).2 * (u θ).2
  have hu : Continuous u := by change Continuous (fun θ : ℝ => (Real.cos (θ/2), Real.sin (θ/2))); fun_prop
  have hp : Continuous quadraticPanel := by unfold quadraticPanel rankOneQuadratic; fun_prop
  have hd : Continuous d := hH.comp (hp.comp hu)
  have hc : Continuous φ := (hd.fst.mul hu.fst).add (hd.snd.mul hu.snd)
  have hind : φ (2*Real.pi) = -φ 0 := by
    simp [φ,d,u,quadraticDirection,quadraticPanel,rankOneQuadratic]
  have h0 : (0:ℝ) ≤ 2*Real.pi := by positivity
  have hz : ∃ t ∈ Set.Icc 0 (2*Real.pi), φ t = 0 := by
    rcases le_total (φ 0) 0 with h | h
    · exact intermediate_value_Icc h0 hc.continuousOn ⟨h, by rw [hind]; linarith⟩
    · exact intermediate_value_Icc' h0 hc.continuousOn ⟨by rw [hind]; linarith, h⟩
  obtain ⟨t, ht, hφ⟩ := hz
  have hn : (u t).1^2 + (u t).2^2 = 1 := Real.cos_sq_add_sin_sq _
  refine ⟨t, ht, u t, hn, ?_⟩
  change 1 ≤ |(φ t)^2 - ((u t).1*(u t).1 + (u t).2*(u t).2)^2|
  rw [hφ, ← sq, ← sq, hn]
  norm_num

/-- The coefficient of the third direction is half the polarization difference. -/
noncomputable def quadraticLinearDecoder : QuadraticReadout →ₗ[ℝ] QuadraticReadout where
  toFun y := let c := (y.2.2-y.1-y.2.1)/2; (y.1-c, y.2.1-c, c)
  map_add' u v := by ext <;> dsimp <;> ring
  map_smul' c u := by ext <;> dsimp <;> ring

def quadraticBasisReceiver (c : QuadraticReadout) (x : QuadraticWeights) : ℝ :=
  c.1*x.1^2 + c.2.1*x.2^2 + c.2.2*(x.1+x.2)^2

/-- The linear decoder of the same three readings is continuous and exact. -/
theorem quadratic_three_unit_exact_bypass :
    Continuous quadraticLinearDecoder ∧
    ∀ w x, quadraticBasisReceiver (quadraticLinearDecoder (quadraticPanel w)) x =
      rankOneQuadratic w x := by
  constructor
  · exact quadraticLinearDecoder.continuous_of_finiteDimensional
  · intro w x
    dsimp [quadraticBasisReceiver,quadraticLinearDecoder,quadraticPanel,rankOneQuadratic]
    ring

end Muat.ClassicalGeometry
