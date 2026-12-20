# The Behavioral Fingerprint: A Meta Universal Approximation Theorem

One row records a model's responses to a specified probe panel. The paper ([`main.pdf`](main.pdf)) asks when that row can replace the model for a given use.

- **Paper PDF:** [`main.pdf`](main.pdf)
- **Lean proof hub & automated verifier:** [`proofs/README.md`](proofs/README.md) · [`proofs/verify.sh`](proofs/verify.sh)
- **Canonical framework proofs (`01_foundations/B_theory/`):** [`ClassicalGeometry`](../../01_foundations/B_theory/ClassicalGeometry/README.md) ([`ProbeNerve.lean`](../../01_foundations/B_theory/ClassicalGeometry/ProbeNerve.lean), [`OptimalRecovery.lean`](../../01_foundations/B_theory/ClassicalGeometry/OptimalRecovery.lean), [`MetricEnvelopes.lean`](../../01_foundations/B_theory/ClassicalGeometry/MetricEnvelopes.lean), [`FinitePanel.lean`](../../01_foundations/B_theory/ClassicalGeometry/FinitePanel.lean), [`Probes.lean`](../../01_foundations/B_theory/ClassicalGeometry/Probes.lean), [`Mixture.lean`](../../01_foundations/B_theory/ClassicalGeometry/Mixture.lean), [`QuadraticGauge.lean`](../../01_foundations/B_theory/ClassicalGeometry/QuadraticGauge.lean), [`SmoothSynthesis.lean`](../../01_foundations/B_theory/ClassicalGeometry/SmoothSynthesis.lean), [`AttentionSynthesis.lean`](../../01_foundations/B_theory/ClassicalGeometry/AttentionSynthesis.lean), [`ContinuousSelection.lean`](../../01_foundations/B_theory/ClassicalGeometry/ContinuousSelection.lean)) and [`QuadraticWidth`](../../01_foundations/B_theory/QuadraticWidth/README.md) ([`QuadraticWidth/Bounds.lean`](../../01_foundations/B_theory/QuadraticWidth/QuadraticWidth/Bounds.lean), [`QuadraticWidth.lean`](../../01_foundations/B_theory/QuadraticWidth/QuadraticWidth.lean), [`Audit.lean`](../../01_foundations/B_theory/QuadraticWidth/Audit.lean))

1. **When the models become the data (`main.tex`, Section 1):** Reversing representation learning from data to models via shared probe panels across architectures and matched modalities.
2. **Three errors for one task (`main.tex`, Section 2):** Behavioral weight space $S_P(\Theta)$, the finite-panel Yoneda restriction, the decomposition $E_{\mathrm{obs}} \le E_{\mathrm{rep}} \le E_{\mathrm{sel}}$, the four planar cases for one or two probes and one or two squares, and the substitution bound.
3. **Effective probing under noise (`probing.tex`, Section 3):** Pairwise recovery and noisy probe set-cover (Proposition 1), single-task excess (Lemma 1), noisy probe boxes, and finite-panel sufficiency (Corollary 1).
4. **Storing and indexing weight space by behavior (`storage_indexing.tex`, Section 4):** Fingerprint substitution (Proposition 2), exact spectral ball sizing (Theorem 1), disjoint mixtures (Proposition 3), noisy storage length on convex hulls (Theorem 2), deferred linear queries (Proposition 4), $2(\delta+\rho)$ landmark indexing, the maximum loss on scalar scores from changing panels, and cross-modal calibration.
5. **Converging behaviors and representational geometry (`geometry.tex`, Section 5):** The observable conditions for shared geometry in the Platonic Representation Hypothesis include profile equivalence (Lemma 2), Hausdorff transfer of bounded linear readouts (Lemma 3), single-example ridge equivalence (Lemma 4), and internal distinctions hidden by ordinary outputs.
6. **Approximating the functions behind the behaviors (`mixtures.tex`, Section 6):** MUAT (Theorem 3), neural hypernetwork realization, exact square-mixing orientation via signed spanning trees (Theorem 4, $\cos^2(\frac{\pi}{2m})$), and why pairwise checks fail on the three-line separation $(0, \tfrac12, \tfrac34)$.
7. **Reconstruction, editing and retained models (`editing.tex`, Section 7, and `weights.tex`, Appendix A):** Convex error sets (Proposition 5), standalone versus retained-base editing and $Mt^2/2$ update continuity bounds (Lemma 5), and two-probe reconstruction versus edit tradeoffs with explicit $O(m^{-2})$ ReLU spline hypernetworks (Proposition 6).
8. **Exchange laws between information and architecture (`exchange.tex`, Section 8):** Factor and LoRA errors (Theorem 5, Corollary 5), Schwarz double-cover genus and when extra probes replace neurons (Theorem 6), $1 + \dim Y$ parallel branches (Proposition 7), $Nr + (m-1)_+ \ge k$ chart switching (Lemma 6), sharp ReLU width $k+1$ (Corollary 6), cyclic neuron-order spare units (Lemma 7), and bounds for a GELU feed-forward block.
9. **Testing and pre-training design (`testing_design.tex`, Sections 9 to 11):** Mean error $L^{-r}$ and the chance of missing worst-case errors on independent tests (Theorem 7), quantifier order in finite testing (Theorem 8), the cost of blending weights across neighboring fingerprints (Claim 10.1), Lean verification scope (`proofs/`), and pre-training design diagnostics.

## Build and check

```sh
bash build.sh
python3 examples.py
bash proofs/verify.sh
```
