# Continuous factors for quadratic receivers

For a unit vector `u`, a panel contains the orthogonal projector `P = uuᵀ` and a reading `t` within `η` of an unknown gain `a`. Both gains lie in [0, 1]. The desired output on a unit input is `a ‖Px‖²`. The decoder returns a linear map `H(P,t)` with `r` output coordinates and squared operator norm at most `b`. The receiver returns `‖H(P,t)x‖²`.

| Non-strict feasibility result | Least uniform error |
| --- | --- |
| [`observation_radius`](QuadraticWidth/Bounds.lean) for arbitrary predictions | `d = min(η, 1/2)` |
| [`representation_radius`](QuadraticWidth/Bounds.lean) for arbitrary weight choices, `r ≥ 1` | `c = max(d, 1−b)` |
| [`selection_radius`](QuadraticWidth.lean) for continuous weight choices | `1` if `r < n`, otherwise `c` |

The last theorem writes the input dimension as `n + 2` to cover every dimension at least two. Continuity and the cap apply on attainable panels. The first theorem allows even predictions discontinuous in the test input. Its witness is continuous there. The zero, clipped and padded constructions attain the endpoints. The lemma `killed_on_slice` applies to every great sphere of dimension at least the row count and at least one. Under a generator Lipschitz bound L, `small_output_near_zero` bounds the response by 1/4 within chordal radius 1/(4L+2) of such a zero. The [Lean supplements](../../../05_papers/behavioral-fingerprint-v2/proofs/README.md) cover substitution in Section 4.1, extra and noisy readings in Section 8.2, and ReLU, GELU, and Transformer FFN width bounds in Section 8.3 of [The Behavioral Fingerprint](../../../05_papers/behavioral-fingerprint-v2/main.pdf) (this package proves Theorem 5 in Section 8.1 and the spherical-slice estimates used in Section 9.1). The low-rank adapter corollary in Section 8.1 and the integration over random tasks in Section 9.1 are separate analytic arguments.

## Reproduce

Run here with elan. The first build needs network access and a mathlib cache for Lean 4.28.0.

```sh
lake exe cache get
lake build QuadraticWidth
lake env lean Audit.lean
```

The [manifest](lake-manifest.json) pins [HamSandwich](https://github.com/akopjan/math/tree/6c5739ee1dabf38d7e78e65fd31a6dc8c636856e/HamSandwich) (Apache-2.0) and its mathlib dependencies. A separate Lake package lets the shared foundations keep Lean 4.16. The proof applies `SphereOddDegree.borsuk_ulam` to the odd map `u ↦ H(uuᵀ,1)u`. The audit checks the imported theorem, the three feasibility statements and the two local estimates. Each depends only on `propext`, `Classical.choice` and `Quot.sound`.

For the closely related contextual projection theorem see [Jenkinson Alvarez, Proposition 27](https://arxiv.org/pdf/2610.13881#page=32). Paper 1 explains the reduction to that result and the additional measurement and output constraints.
