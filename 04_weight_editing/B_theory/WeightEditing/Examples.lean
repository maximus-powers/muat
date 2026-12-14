import ClassicalGeometry.SynthesisKit
import ClassicalGeometry.SynthesisLaws

namespace Muat.WeightEditing

open ClassicalGeometry

/-- A certified decoder preserves the original within tolerance on protected inputs.
The same decoder can feed a second approximate map with a certified target slope. -/
theorem protected_cascade_synthesis {J Z W X Y : Type*} [TopologicalSpace Z] [PseudoMetricSpace W]
    [PseudoMetricSpace Y] {p : SynthesisProblem J Z W X} {a t e L : ℝ} (c : WeightCertificate p a)
    {D : Set (Z → W)} (dense : UniformDecoderDense D) (ht : 0 < t)
    (protectedSet : Set X) (original : J → X → ℝ)
    (retain : ∀ j x, x ∈ protectedSet → p.target j x = original j x)
    (g g' : ℝ → Y) (hL : 0 ≤ L) (approx : ∀ y, dist (g' y) (g y) ≤ e)
    (lip : ∀ y z, dist (g y) (g z) ≤ L * dist y z) :
    ∃ H ∈ D, (∀ j x, x ∈ protectedSet →
      |p.realize (H (p.observe j)) x - original j x| ≤ a+t/2) ∧
      ∀ j x, dist (g' (p.realize (H (p.observe j)) x)) (g (p.target j x)) ≤ e+L*(a+t/2) := by
  obtain ⟨H, hH, bound, _⟩ := c.synthesize dense ht
  refine ⟨H, hH, fun j x hx => retain j x hx ▸ bound j x, ?_⟩
  intro j x
  exact cascade_composition_error_bound (Set.univ : Set X) Set.univ (p.target j)
    (p.realize (H (p.observe j))) g g' hL (fun _ _ => trivial) (fun _ _ => trivial)
    (fun x _ => by simpa [Real.dist_eq] using bound j x) (fun y _ => approx y)
    (fun y _ z _ => lip y z) x (Set.mem_univ x)

end Muat.WeightEditing
