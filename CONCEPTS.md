# Tree of Concepts

Can you tell two models apart by asking them questions? If you can, can you write a third model that gives the answers you want? These are separate problems in **Meta Universal Approximation Theory**, the MUAT research program.

## How to read this tree

Start with a question you can test. Follow the arrows from Order 1 to Order 4, or trace a technical claim back through its parents. Some ideas need more than one parent.

| Where you are writing | Orders | What the reader needs |
| --- | --- | --- |
| [Root readme](readme.md) and [human-media openings](05_behavioral_refinement/human-media/README.md) | 1 and 2 | A familiar example and the measurement it motivates |
| Domain overviews and experiment hypotheses | 2 and 3 | The proposed mechanism, a control and an outcome that could refute it |
| Proofs, package invariant tests, manuscript methods and appendices | 4 | Exact hypotheses, failure cases, data splits and numerical conventions |

[Foundations](01_foundations/B_theory/) asks what can be recovered in principle. [Behavioral Fingerprinting](02_behavioral_fingerprinting/human-media/README.md) measures `Theta -> Y`. [Behavioral Algebra](05_behavioral_refinement/behavioral-refinement/src/behavioral_refinement/targets.py) combines aligned readings by `Y^N -> Y*`. [Weight decoding](03_weight_decoding/human-media/README.md) and [surgical editing](04_weight_editing/human-media/README.md) share the interface `(Y*, W_0) -> W`. [Refinement](05_behavioral_refinement/README.md) asks what another block buys. [Manuscripts](05_papers/) draw on these results selectively.

## Dependencies

```mermaid
flowchart TD
    O1A["Functions and elementary curves"]
    O1B["Neural weights versus input-output behavior"]
    O1C["Probes and test inputs"]
    O1D["Encoders and decoders"]
    O1E["Hypernetworks and weight-space learning"]
    O1F["Fine-tuning, LoRA adapters and model ensembles"]
    O2A["Behavioral Fingerprint (y = S_P(theta))"]
    O2B["Functional quotient (Theta / ~)"]
    O2C["Classical UAT to a conditional meta theorem"]
    O2D["Yoneda perspective"]
    O2E["Behavioral algebra (Y^N to Y*)"]
    O2F["Decoding and editing ((Y*, W_0) to W)"]
    O3A["Four error terms"]
    O3B["Selection and dual state"]
    O3C["Schedule by chunking geometry"]
    O3D["Variable projection and ridge-SVD"]
    O3E["Disagreement and spectrum"]
    O3F["Specialists and secants"]
    O3G["Soft Tikhonov projection"]
    O4A["Compact fibers and gauges"]
    O4B["Odd tanh and CanonicalRoot"]
    O4C["Probe step gate (alpha_k*)"]
    O4D["Three-tensor checkpoint state"]
    O4E["Target versus realization"]
    O4F["Strict full-replay LOEO"]

    O1B --> O2A
    O1C --> O2A
    O1A --> O2B
    O1B --> O2B
    O1A --> O2C
    O1D --> O2C
    O1E --> O2C
    O1A --> O2D
    O1C --> O2D
    O1D --> O2E
    O1F --> O2E
    O1E --> O2F
    O1F --> O2F
    O2A --> O3A
    O2C --> O3A
    O2B --> O3B
    O2F --> O3B
    O2B --> O3C
    O2F --> O3C
    O2C --> O3D
    O2F --> O3D
    O2A --> O3E
    O2D --> O3E
    O2A --> O3F
    O2E --> O3F
    O2E --> O3G
    O2F --> O3G
    O3A --> O4A
    O3B --> O4A
    O3B --> O4B
    O3C --> O4B
    O3C --> O4C
    O3D --> O4C
    O3B --> O4D
    O3C --> O4D
    O3A --> O4E
    O3E --> O4E
    O3F --> O4E
    O3A --> O4F
    O3G --> O4F
```

## Order 1. Entry anchors

### O1A. Functions and elementary curves

The sine wave `sin(x)` and the zero polynomial agree at every integer multiple of pi. Try sampling halfway between those points. Polynomial coefficients and Fourier transforms offer different ways to describe a curve.

### O1B. Neural weights versus input-output behavior

Weights specify a computation. Swap two hidden units with the same activation and swap their outgoing connections too and the same network answers every input as before.

### O1C. Probes and test inputs

Ask both models the same questions to describe them. Reserve fresh questions to check whether that description predicts anything else.

### O1D. Encoders and decoders

An encoder summarizes examples in a code. A decoder uses the code to produce a requested output. Decide what information must survive the round trip.

### O1E. Hypernetworks and weight-space learning

A hypernetwork produces another network's parameters. A weight-space learner may also read parameters to predict something about their owner.

### O1F. Fine-tuning, LoRA adapters and model ensembles

Fine-tuning changes a model. A LoRA adapter represents a change with low-rank factors. An ensemble combines answers from several models at inference.

## Order 2. Core bridge concepts

### O2A. Behavioral Fingerprint (y = S_P(theta))

**Parents** O1B, O1C

**Canonical name** Behavioral Fingerprint

**Avoid** model ID, unique signature

**Bridge** Collecting the same ordered probe answers from each model lets us compare behavior across different weight layouts.

Fix the panel `P`, output coordinates and preprocessing. The reading `y = S_P(theta)` determines only the responses measured by that protocol. Two functions can agree on the entire panel and diverge elsewhere.

**Links** [Finite panels](01_foundations/B_theory/ClassicalGeometry/FinitePanel.lean), [probe strategies](02_behavioral_fingerprinting/behavioral-fingerprinting/src/behavioral_fingerprinting/probing_strategies.py)

### O2B. Functional quotient (Theta / ~)

**Parents** O1A, O1B

**Canonical name** Weight-Space Symmetry and Functional Quotient

**Avoid** unique true weights, identical weights for equivalent models

**Bridge** Just as several formulas can describe one curve, several arrays of weights can compute one function.

Define `theta ~ phi` by equal outputs on the specified input domain. Each point of `Theta / ~` is a class of implementations. Equality on a finite panel can group several such classes together.

**Links** [Symmetry proofs](01_foundations/B_theory/SymmetryCollapse/SymmetryCollapse/Proofs.lean), [symmetry manuscript](05_papers/02_symmetry_collapse/main.tex)

### O2C. Classical UAT to a conditional meta theorem

**Parents** O1A, O1D, O1E

**Canonical name** Classical UAT to Meta Universal Approximation Theorem

**Avoid** unconditional MUAT, universal inversion

**Bridge** A network that approximates a curve suggests asking when a decoder can approximate a rule that writes a whole family of curves.

In a classical universal approximation theorem, networks with one hidden layer, biases, a continuous nonpolynomial activation and unrestricted width can uniformly approximate continuous real functions on a compact subset of finite-dimensional Euclidean space.

Reserve **Meta Universal Approximation Theorem** for a formal statement with hypotheses. For example, assume a continuous weight choice realizes each target exactly from its reading, the receiver is uniformly stable near those weights over all inputs, and the decoder class is uniformly dense in continuous weight maps. Then for every positive tolerance a decoder attains smaller uniform output error. The density assumption alone cannot supply the choice.

**Links** [Lean transfer theorem](01_foundations/B_theory/ClassicalGeometry/DecoderTransfer.lean), [receiver certificate](05_papers/paper1_muat/03_certificate.tex)

### O2D. Yoneda perspective

**Parents** O1A, O1C

**Canonical name** Yoneda Perspective

**Avoid** finite probe completeness, Yoneda guarantee

**Bridge** When two curves agree at every sampled point, the next useful question is which further test could separate them.

The categorical analogy concerns determination up to isomorphism by a full family of compatible interactions. A finite panel samples a restricted family. Test a proposed encoding on an unseen family of models and compare it with simple predictors such as model size.

**Links** [Encoder](02_behavioral_fingerprinting/behavioral-fingerprinting/src/behavioral_fingerprinting/yoneda_encoder.py), [held-out atlas](02_behavioral_fingerprinting/E_empirical_large_experiments/yoneda_atlas/README.md)

### O2E. Behavioral algebra (Y^N to Y*)

**Parents** O1D, O1F

**Canonical name** Behavioral Latent Space and Behavioral Algebra

**Avoid** weight arithmetic, guaranteed skill transfer

**Bridge** Placing several models' answers in a common coordinate system lets us specify the behavior we want before training a model to produce it.

For `Y^N -> Y*`, align inputs and output labels first. An analogy moves C by the change from A to B, giving `C + (B - A)`. A mixture averages aligned probabilities. A directional flow takes successive steps in a chosen chart. Specify whether that chart uses probabilities or centered log probabilities.

**Links** [Target operators](05_behavioral_refinement/behavioral-refinement/src/behavioral_refinement/targets.py), [mixtures](05_papers/paper1_muat/mixtures.tex)

### O2F. Decoding and editing ((Y*, W_0) to W)

**Parents** O1E, O1F

**Canonical name** Unified Weight Decoding and Surgical Editing

**Avoid** exact inversion, lossless edit

**Bridge** A weight generator can start with an empty model or change an existing one to meet the same behavioral request.

In `(Y*, W_0) -> W`, use `W_0 = 0` for from-scratch synthesis and `W_0 = theta_base` for a base-anchored update. For an edit, also specify the behaviors to preserve and measure their drift separately.

**Links** [From-scratch heads](03_weight_decoding/weight-decoding/src/weight_decoding/from_scratch_heads.py), [editing solver](04_weight_editing/weight-editing/src/weight_editing/context_damped_multiblock.py)

## Order 3. Project mechanisms, error laws and algorithms

### O3A. Four error terms

**Parents** O2A, O2C

**Canonical name** Four-Term Error Decomposition

**Avoid** single decoder error, exact loss identity

**Bridge** A poor reconstruction can start with an ambiguous reading or arise later as the decoder tries to turn that reading into a model.

Use `E_obs + E_rep + E_sel + E_eval` as an error budget. Track ambiguity after observation, limits of the receiver family, the cost of choosing weights and the discrepancy introduced by evaluation. A summed bound needs intermediate comparisons in a common metric and a triangle inequality. Report estimation uncertainty separately when using a sampled score.

**Links** [Observation limits](05_papers/paper1_muat/02_observation.tex), [continuous selection](05_papers/paper1_muat/04_selection.tex), [evaluation metrics](tooling/prescale_readiness/profile_metrics.py)

### O3B. Selection and dual state

**Parents** O2B, O2F

**Canonical name** Continuous-Selection Symmetry Obstruction and Dual-State Conditioning

**Avoid** residual sufficiency, universal symmetry breaking

**Bridge** Equivalent first answers can hide which weights a decoder must write next.

In the sign example, both `w = 1` and `w = -1` give the same first reading, yet the next contribution is `v w`. Seeing the written sign permits `v = w Delta y`. In `W_{1:k} + Delta y^(k)` the plus denotes two inputs. This example establishes a residual-only obstruction. Existence of a continuous selector over an entire family is a further question.

**Links** [Sign witness](05_behavioral_refinement/B_theory/BehavioralRefinement/WeightConditioning.lean), [selection conditions](01_foundations/B_theory/ClassicalGeometry/ContinuousSelection.lean), [conditioning study](05_behavioral_refinement/C_controlled_small_experiments/planted_resolution_tree/README.md)

### O3C. Schedule by chunking geometry

**Parents** O2B, O2F

**Canonical name** Generation Schedule by Chunking Geometry Matrix

**Avoid** autoregression as a layout, universal best order

**Bridge** Once a decoder can write a model in pieces, we can vary both what each piece represents and when it is updated.

The study crosses seven schedules with five layouts. The layouts use flat parameter slices, sequential residual blocks, parallel `tanh` units, linear outer-product blocks and anchor-gated experts. Each linear block sums three rank-one terms fitted directly. Check which cells are defined. For fixed reads in Regime A, three cyclic sweeps reduced target MSE by 0.0200320 relative to one greedy pass on average. Joint ridge had still lower mean MSE. Compare solve counts and cost before attributing a gain to order.

**Links** [Compatibility matrix](05_behavioral_refinement/C_controlled_small_experiments/schedule_and_chunking_matrix/results/compatibility_matrix.json), [scored comparison](05_behavioral_refinement/C_controlled_small_experiments/schedule_and_chunking_matrix/stage2_scorer/results/heldout.md)

### O3D. Variable projection and ridge-SVD

**Parents** O2C, O2F

**Canonical name** Golub-Pereyra Variable Projection (VarPro) and Closed-Form Ridge-SVD Refiners

**Avoid** exact nonlinear solve, optimal truncated predictor

**Bridge** When a receiver is linear in some weights, solving for those weights first leaves a smaller problem for the decoder.

VarPro eliminates a linear subproblem conditional on nonlinear parameters. The ridge refiner fits a regularized operator to the current residual, factors it by truncated SVD and tests the nonlinear step. Truncation controls operator error. Uneven probe covariance can change which rank-limited predictor minimizes prediction error. In the recurrent study, both depth-two ridge variants beat 128-step AdamW on mean forward KL in all three regimes. One-step ridge scored best in each.

**Links** [Ridge implementation](05_behavioral_refinement/behavioral-refinement/src/behavioral_refinement/ridge_refiner.py), [recurrent study](05_behavioral_refinement/D_reproduced_medium_experiments/recurrent_parameter_generation/results/heldout.md)

### O3E. Disagreement and spectrum

**Parents** O2A, O2D

**Canonical name** Active Disagreement Trees and Spectral Concentration versus Numerical Rank

**Avoid** rank equals information, disagreement certificate

**Bridge** When several candidate models fit the same readings, ask a question on which their predictions differ.

Branch on the answer and repeat with the remaining candidates. A committee can share a blind spot. Compare the tree against random queries at the same budget. Numerical rank counts singular values above a stated threshold, while concentration measures how much squared magnitude lies in the leading directions. A high-rank panel can still spend nearly all its energy on one direction.

**Links** [Disagreement selection](05_behavioral_refinement/behavioral-refinement/src/behavioral_refinement/targets.py), [probe saturation](02_behavioral_fingerprinting/E_empirical_large_experiments/probe_saturation/README.md)

### O3F. Specialists and secants

**Parents** O2A, O2E

**Canonical name** Subspace Pareto Super-Subjects and Curvature-Clamped Secant Extrapolation

**Avoid** guaranteed Pareto gain, automatic scaling law

**Bridge** Aligned fingerprints let us copy a specialist's strongest answers or continue a trend observed across several models.

For each domain choose a competent specialist on validation data, then measure regret against that specialist as well as aggregate loss. A lower sum can hide regressions. For a secant `B + (gamma - 1)(B - A)`, use a third validation snapshot to limit extrapolation when the path bends. Compare against temperature scaling to isolate confidence changes.

**Links** [Conditional bounds](05_behavioral_refinement/B_theory/BehavioralRefinement/SuperSubjectAndSecant.lean), [specialist results](05_behavioral_refinement/C_controlled_small_experiments/specialist_pareto_and_secant/results/heldout.md)

### O3G. Soft Tikhonov projection

**Parents** O2E, O2F

**Canonical name** Soft-Tikhonov Covariance-Valley Projection

**Avoid** hard nulling, guaranteed preservation

**Bridge** A base model's answers tell an editor what should survive while it moves toward a new target.

For anchor states `H`, set `C = H^T H / n` and right-multiply a read matrix by `(I + lambda C)^(-1)`. Positive damping shrinks directions with large anchor energy most and leaves null directions unchanged. Check actual collateral drift on separate inputs.

**Links** [Projection](05_behavioral_refinement/behavioral-refinement/src/behavioral_refinement/stability.py), [damped edits](04_weight_editing/weight-editing/src/weight_editing/context_damped_multiblock.py)

## Order 4. Formal hypotheses, gauge edge cases and implementation mechanics

### O4A. Compact fibers and gauges

**Parents** O3A, O3B

**Canonical name** Compact Quotient Fibers versus Non-Compact Gauge Orbits

**Avoid** all symmetries are compact, arbitrary head swaps

**Bridge** Before choosing weights continuously, check whether equivalent implementations can run off to infinity.

A continuous observation on a compact task quotient into a metric space has compact fibers. In raw LoRA coordinates `BA = (BG)(G^(-1)A)` for invertible `G` in `GL_r`, so even scalar rescaling can give unbounded factors. Check normalization scale-shift claims against epsilon and affine compensation. Grouped-query key-value permutations require matching query groups and output wiring. Those permutations form a finite symmetry.

**Links** [Compact families](01_foundations/B_theory/ClassicalGeometry/CompactFamily.lean), [LoRA coordinates](03_weight_decoding/weight-decoding/src/weight_decoding/lora_shared_chart.py), [attention construction](01_foundations/B_theory/ClassicalGeometry/AttentionSynthesis.lean)

### O4B. Odd tanh and CanonicalRoot

**Parents** O3B, O3C

**Canonical name** Odd-tanh Sign-Canonicalized Weight-Atom Encodings and CanonicalRoot

**Avoid** unique gauge, arbitrary sign invariance

**Bridge** A history encoder should give the same summary when a change of coordinates leaves a block's computation unchanged.

Because `tanh(-x) = -tanh(x)`, flipping both read and write signs preserves the atom. Use the largest absolute coordinate to fix their joint sign before pooling and test paired flips and rank permutations. The separate `CanonicalRoot` decoder shares nested filters and combines rank-one operators. Shared coordinates alone do not establish uniqueness.

**Links** [Atom encoder](05_behavioral_refinement/behavioral-refinement/src/behavioral_refinement/atoms.py), [paired sign test](05_behavioral_refinement/behavioral-refinement/tests/test_stream.py), [decoder modules](03_weight_decoding/weight-decoding/src/weight_decoding/)

### O4C. Probe step gate (alpha_k*)

**Parents** O3C, O3D

**Canonical name** Probe-Monotone 1D Line-Search Step Gate

**Avoid** global line minimum, guaranteed test improvement

**Bridge** After proposing a block, compare several step sizes with leaving the current model alone.

Choose `alpha_k*` by approximate search over nonnegative scales, including zero. Require a strict improvement in the deterministic fixed-panel loss plus a nonnegative quadratic step penalty. A tie keeps zero. For `k > K_train` the gate can still protect that probe loss, while error on unseen inputs can grow. Report both curves.

**Links** [Step gate](05_behavioral_refinement/behavioral-refinement/src/behavioral_refinement/ridge_refiner.py), [gate tests](05_behavioral_refinement/behavioral-refinement/tests/test_ridge_refiner.py), [exact scalar lemma](05_behavioral_refinement/B_theory/BehavioralRefinement/GreedyResolution.lean)

### O4D. Three-tensor checkpoint state

**Parents** O3B, O3C

**Canonical name** Pure 3-Tensor Markov Checkpoint State

**Avoid** constant total training memory, hidden mutable history

**Bridge** A decoder can replay a block if it saved the fit states, probe states and weight summary that the step used.

With fixed parameters, inputs and step index, advance `(h_fit, h_probe, w_state)` without mutating history. Recompute one block during backpropagation and compare losses and gradients with an uncheckpointed run. The `O(1)`-block claim covers temporary replay work. Saved boundary tensors still accumulate with depth.

**Links** [Checkpoint step](05_behavioral_refinement/behavioral-refinement/src/behavioral_refinement/stream.py), [gradient parity tests](05_behavioral_refinement/behavioral-refinement/tests/test_recurrent.py)

### O4E. Target versus realization

**Parents** O3A, O3E, O3F

**Canonical name** Compiled Target Quality versus Realized Weight Quality and Competence Gating

**Avoid** target gain equals model gain, full-vocabulary chance

**Bridge** Check whether the specialists give useful answers before asking how closely a standalone model can copy them.

Screen each home specialist on independent data against Base and, where applicable, uniform chance over its valid alphabet of size `m` with loss `log(m)`. Apply the prespecified margins. Compare compiled `y*` with the reference to diagnose target quality and observation limits (`E_obs`). Compare the final `f^(K)` with that target on the same evaluation rows to diagnose realization losses including `E_sel`. These gaps need not isolate a single theoretical term.

**Links** [Competence gates](05_behavioral_refinement/behavioral-refinement/src/behavioral_refinement/targets.py), [realization metrics](05_behavioral_refinement/behavioral-refinement/src/behavioral_refinement/diagnostics.py), [query study](05_behavioral_refinement/C_controlled_small_experiments/query_pool_decoupling/README.md)

### O4F. Strict full-replay LOEO

**Parents** O3A, O3G

**Canonical name** Strict Full-Replay Leave-One-Edit-Out (LOEO) and Subject-Prefix Token Averaging

**Avoid** subtract-one attribution, batch flip as causal credit

**Bridge** When edits share a fitted update, removing one request can change what the others do.

For each retained edit, average its subject-token keys across the chosen prefixes. To omit an edit, remove all its contexts before fitting, rebuild the update from the same base and score every original row. Count a necessary flip only when the full batch flips that row and the omission loses it. Report interference on the other rows separately.

**Links** [Context averaging](04_weight_editing/weight-editing/src/weight_editing/context_damped_multiblock.py), [omission evaluator](04_weight_editing/weight-editing/src/weight_editing/loeo_attribution.py), [routing study](04_weight_editing/C_controlled_small_experiments/causal_subject_routing_v3/README.md)
