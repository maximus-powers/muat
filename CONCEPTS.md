# Tree of Concepts

Can you tell two models apart by asking them questions? If you can, can you write a third model that gives the answers you want? These are separate problems in **Meta Universal Approximation Theory**, the MUAT research program.

## Does a closer match make a better model?

The [51-study catalog](tooling/prescale_readiness/EXPERIMENTS.md) follows a match from retrieval to a standalone model. The held-out results separate three questions.

1. **Can we find a match?** The [10,000-entry atlas](02_behavioral_fingerprinting/E_empirical_large_experiments/wild_hub_10k_atlas_and_isotropic_rosetta/heldout/heldout_summary.json) yielded 559 fingerprint-bearing donors on its reserved half. Active Rosetta retrieved 42.36% of directed matches. On [a separate panel](02_behavioral_fingerprinting/D_reproduced_medium_experiments/tikhonov_shrinkage_rosetta_and_per_benchmark_harvester/heldout/heldout_summary.json), Tikhonov shrinkage reached 213/576 (36.98%), above isotropic whitening at 174/576 (30.21%) and below active probes at 257/576 (44.62%).
2. **Does the receiver still generate usable text?** In the [3B and 7B comparison](04_weight_decoding/E_empirical_large_experiments/pareto_pilot_track_a_frozen_vocab_3b_8b_unmodified_harness/results/stage2/measurements.json), all 10 MUAT edits stopped naturally on 64/64 prompts and reduced prose perplexity relative to stock. Only three 7B variants passed both retention checks. On the [2.013B blueprint](04_weight_decoding/E_empirical_large_experiments/pareto_pilot_track_b_superposition_custom_blueprint_unmodified_harness/results/stage2/measurements.json), Compiled and Global convex also passed both. None of the 14 or seven respective upstream mergekit-yaml baselines passed held-out retention.
3. **Does the edit help on new questions?** The [fused compiler](04_weight_decoding/E_empirical_large_experiments/fused_gauss_seidel_obs_compiler_ablation_1b_3b/results/heldout.json) passed retention at 1.5B and 3B across a 36-arm experiment. None of 170 paired 99% lower bounds exceeded zero. The frozen-vocabulary study likewise had 0/214 positive bounds on 293 items across ten suites. The compiled blueprint showed no benchmark gain either (exact sign p = 1.0 on every paired suite).

The [six-chart atlas](#o4o-cross-modal-prediction-and-retrieval) adds a
fourth question. Does a match still help when the receiver must use the same
donors across ten suites? [Only two checkpoints](#o4p-clean-donor-intersection-and-retention)
qualified. They came from one lineage. All five routed edits met the
retention limits, but none of the eight primary tests established a gain.

What happens if the decoder must supply **every** weight? A good
[within-chart prediction](#o4r-within-chart-response-and-open-loop-transfer)
can coexist with a poor prediction across charts. A [projected teacher](#o4s-teacher-fluency-before-mixing)
can retain most of its measured activation energy and lose fluency before
the first edit. [Closed-form nonlinear depth seams, cross-species trajectory compilation](#o3r-nonlinear-depth-seams-and-cross-species-trajectory-compilation),
[packed discrete circuit codebooks and factorized hypernetworks](#o4t-rectangular-stiefel-anti-cloning-packed-vq-round-trip-and-twin-swapped-exchangeable-induction)
lower unseen `60`-document byte perplexity across all `10` strict-primary and `2` amended superiority baselines and solve twin-swapped exchangeable
2-gram induction (`223/256`, `<= 50%` `B`-only ceiling) without restoring downstream multiple-choice reasoning. A [faster router](#o4q-routing-parity-and-decode-cost)
addresses a separate question about the cost of running those weights.

## How to read this tree

Start with a question you can test. Follow the arrows from Order 1 to Order 4, or trace a technical claim back through its parents. Some ideas need more than one parent.

| Where you are writing | Orders | What the reader needs |
| --- | --- | --- |
| [Root readme](readme.md) and [human-media openings](04_weight_decoding/human-media/README.md) | 1 and 2 | A familiar example and the measurement it motivates |
| Domain overviews and experiment hypotheses | 2 and 3 | The proposed mechanism, a control and an outcome that could refute it |
| Proofs, package invariant tests, manuscript methods and appendices | 4 | Exact hypotheses, failure cases, data splits and numerical conventions |

[Foundations](01_foundations/B_theory/) asks what can be recovered in principle. [Behavioral Fingerprinting](02_behavioral_fingerprinting/human-media/README.md) measures `Theta -> Y`. [Behavioral Algebra](03_behavioral_algebra/behavioral-algebra/src/behavioral_algebra/targets.py) combines aligned readings by `Y^N -> Y*`. [Weight decoding](04_weight_decoding/human-media/README.md) and [surgical editing](04_weight_decoding/human-media/README.md#when-should-an-editor-refresh-its-preservation-statistics) share the interface `(Y*, W_0) -> W`. [Refinement](04_weight_decoding/README.md) asks what another block buys. [Manuscripts](05_papers/) draw on these results selectively.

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
    O3H["Probe-rank co-scaling"]
    O3I["Shared UTF-8 lexical CLR"]
    O3J["Prompt-cluster LCB routing"]
    O3K["Observable load"]
    O3L["Trajectory transfer"]
    O3M["Conditional generation and readout polish"]
    O3N["Receiver headroom and sparse edits"]
    O3O["Overlapping behavioral charts"]
    O3P["Product-key routing and null-sink compaction"]
    O3Q["Whole-model synthesis without target training"]
    O3R["Nonlinear depth seams and cross-species trajectory compilation"]
    O4A["Compact fibers and gauges"]
    O4B["Odd tanh and CanonicalRoot"]
    O4C["Probe step gate (alpha_k*)"]
    O4D["Three-tensor checkpoint state"]
    O4E["Target versus realization"]
    O4F["Strict full-replay LOEO"]
    O4G["Streaming inducing-point compilation"]
    O4H["Content-normalized continuation readouts"]
    O4I["Conditional appended circuit growth"]

    O4J["Assignment and polish controls"]
    O4K["Matched families and two-hop scoring"]
    O4L["Probe-observability gauge section"]

    O4M["Placement and router controls"]
    O4N["Paired architecture comparisons"]
    O4O["Cross-modal prediction and retrieval"]
    O4P["Clean donor intersection and retention"]

    O4Q["Routing parity and decode cost"]
    O4R["Within-chart response and open-loop transfer"]
    O4S["Teacher fluency before mixing"]
    O4T["Rectangular Stiefel anti-cloning, packed VQ round-trip and twin-swapped exchangeable induction"]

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
    O2A --> O3H
    O2F --> O3H
    O2A --> O3I
    O2E --> O3I
    O2A --> O3J
    O2E --> O3J
    O2A --> O3K
    O2B --> O3K
    O2A --> O3L
    O2E --> O3L
    O2A --> O3M
    O2F --> O3M
    O2E --> O3N
    O2F --> O3N
    O2A --> O3O
    O2B --> O3O
    O2E --> O3O
    O2E --> O3P
    O2F --> O3P
    O2A --> O3Q
    O2F --> O3Q
    O2B --> O3R
    O2F --> O3R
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
    O3D --> O4G
    O3H --> O4G
    O3E --> O4H
    O3I --> O4H
    O3C --> O4I
    O3J --> O4I
    O3D --> O4J
    O3M --> O4J
    O3J --> O4K
    O3L --> O4K
    O3M --> O4L
    O3I --> O4L
    O3K --> O4M
    O3N --> O4M
    O3B --> O4N
    O3N --> O4N
    O3O --> O4O
    O3K --> O4O
    O3N --> O4P
    O3O --> O4P
    O3N --> O4Q
    O3P --> O4Q
    O3D --> O4R
    O3O --> O4R
    O3M --> O4S
    O3Q --> O4S
    O3Q --> O4T
    O3R --> O4T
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

A hypernetwork produces another network's parameters. Can the resulting model finish a sentence on its own? A weight-space learner may also read parameters to predict something about their owner.

### O1F. Fine-tuning, LoRA adapters and model ensembles

Fine-tuning changes a model. A LoRA adapter represents a change with low-rank factors. An ensemble combines answers from several models at inference.

## Order 2. Core bridge concepts

### O2A. Behavioral Fingerprint (y = S_P(theta))

**Parents** [O1B](#o1b-neural-weights-versus-input-output-behavior), [O1C](#o1c-probes-and-test-inputs)

**Canonical name** Behavioral Fingerprint

**Avoid** model ID, unique signature

**Bridge** Collecting the same ordered probe answers from each model lets us compare behavior across different weight layouts.

Fix the panel `P`, output coordinates and preprocessing. The reading `y = S_P(theta)` determines only the responses measured by that protocol. Two functions can agree on the entire panel and diverge elsewhere.

**Links** [Finite panels](01_foundations/B_theory/ClassicalGeometry/FinitePanel.lean), [probe strategies](02_behavioral_fingerprinting/behavioral-fingerprinting/src/behavioral_fingerprinting/probing_strategies.py)

A question can keep the same completed text while moving a shared prefix across the answer boundary. Compare that measurement change separately from replacing the checkpoint with a rounded twin.

### O2B. Functional quotient (Theta / ~)

**Parents** [O1A](#o1a-functions-and-elementary-curves), [O1B](#o1b-neural-weights-versus-input-output-behavior)

**Canonical name** Weight-Space Symmetry and Functional Quotient

**Avoid** unique true weights, identical weights for equivalent models

**Bridge** Just as several formulas can describe one curve, several arrays of weights can compute one function.

Define `theta ~ phi` by equal outputs on the specified input domain. Each point of `Theta / ~` is a class of implementations. Equality on a finite panel can group several such classes together.

**Links** [Symmetry proofs](01_foundations/B_theory/SymmetryCollapse/SymmetryCollapse/Proofs.lean), [symmetry manuscript](05_papers/02_symmetry_collapse/main.tex)

### O2C. Classical UAT to a conditional meta theorem

**Parents** [O1A](#o1a-functions-and-elementary-curves), [O1D](#o1d-encoders-and-decoders), [O1E](#o1e-hypernetworks-and-weight-space-learning)

**Canonical name** Classical UAT to Meta Universal Approximation Theorem

**Avoid** unconditional MUAT, universal inversion

**Bridge** A network that approximates a curve suggests asking when a decoder can approximate a rule that writes a whole family of curves.

In a classical universal approximation theorem, networks with one hidden layer, biases, a continuous nonpolynomial activation and unrestricted width can uniformly approximate continuous real functions on a compact subset of finite-dimensional Euclidean space.

Reserve **Meta Universal Approximation Theorem** for a formal statement with hypotheses. For example, assume a continuous weight choice realizes each target exactly from its reading, the receiver is uniformly stable near those weights over all inputs, and the decoder class is uniformly dense in continuous weight maps. Then for every positive tolerance a decoder attains smaller uniform output error. The density assumption alone cannot supply the choice.

**Links** [Lean transfer theorem](01_foundations/B_theory/ClassicalGeometry/DecoderTransfer.lean), [receiver certificate](05_papers/paper1_muat/03_certificate.tex)

### O2D. Yoneda perspective

**Parents** [O1A](#o1a-functions-and-elementary-curves), [O1C](#o1c-probes-and-test-inputs)

**Canonical name** Yoneda Perspective

**Avoid** finite probe completeness, Yoneda guarantee

**Bridge** When two curves agree at every sampled point, the next useful question is which further test could separate them.

The categorical analogy concerns determination up to isomorphism by a full family of compatible interactions. A finite panel samples a restricted family. Test a proposed encoding on an unseen family of models and compare it with simple predictors such as model size.

**Links** [Encoder](02_behavioral_fingerprinting/behavioral-fingerprinting/src/behavioral_fingerprinting/yoneda_encoder.py), [held-out atlas](02_behavioral_fingerprinting/E_empirical_large_experiments/yoneda_atlas/README.md)

### O2E. Behavioral algebra (Y^N to Y*)

**Parents** [O1D](#o1d-encoders-and-decoders), [O1F](#o1f-fine-tuning-lora-adapters-and-model-ensembles)

**Canonical name** Behavioral Latent Space and Behavioral Algebra

**Avoid** weight arithmetic, guaranteed skill transfer

**Bridge** Placing several models' answers in a common coordinate system lets us specify the behavior we want before training a model to produce it.

For `Y^N -> Y*`, align inputs and output labels first. An analogy moves C by the change from A to B, giving `C + (B - A)`. A mixture averages aligned probabilities. A directional flow takes successive steps in a chosen chart. Specify whether that chart uses probabilities or centered log probabilities.

**Links** [Target operators](03_behavioral_algebra/behavioral-algebra/src/behavioral_algebra/targets.py), [mixtures](05_papers/paper1_muat/mixtures.tex)

A safe routing rule can return the strongest individual donor. Test whether any apparent gain survives removal of interior mixtures and whether the route depends on labels at inference.

### O2F. Decoding and editing ((Y*, W_0) to W)

**Parents** [O1E](#o1e-hypernetworks-and-weight-space-learning), [O1F](#o1f-fine-tuning-lora-adapters-and-model-ensembles)

**Canonical name** Unified Weight Decoding and Surgical Editing

**Avoid** exact inversion, lossless edit

**Bridge** A weight generator can start with an empty model or change an existing one to meet the same behavioral request.

In `(Y*, W_0) -> W`, use `W_0 = 0` for from-scratch synthesis and `W_0 = theta_base` for a base-anchored update. For an edit, also specify the behaviors to preserve and measure their drift separately.

**Links** [From-scratch heads](04_weight_decoding/weight-decoding/src/weight_decoding/from_scratch_heads.py), [editing solver](04_weight_decoding/weight-decoding/src/weight_editing/context_damped_multiblock.py)

## Order 3. Project mechanisms, error laws and algorithms

A coordinate change can preserve a readout exactly. Generating a new model and preserving a nonzero edit through a second readout fit are separate tests.

### O3A. Four error terms

**Parents** [O2A](#o2a-behavioral-fingerprint-y--s_ptheta), [O2C](#o2c-classical-uat-to-a-conditional-meta-theorem)

**Canonical name** Four-Term Error Decomposition

**Avoid** single decoder error, exact loss identity

**Bridge** A poor reconstruction can start with an ambiguous reading or arise later as the decoder tries to turn that reading into a model.

Use `E_obs + E_rep + E_sel + E_eval` as an error budget. Track ambiguity after observation, limits of the receiver family, the cost of choosing weights and the discrepancy introduced by evaluation. A summed bound needs intermediate comparisons in a common metric and a triangle inequality. Report estimation uncertainty separately when using a sampled score.

**Links** [Observation limits](05_papers/paper1_muat/02_observation.tex), [continuous selection](05_papers/paper1_muat/04_selection.tex), [evaluation metrics](tooling/prescale_readiness/profile_metrics.py)

### O3B. Selection and dual state

**Parents** [O2B](#o2b-functional-quotient-theta--), [O2F](#o2f-decoding-and-editing-y-w_0-to-w)

**Canonical name** Continuous-Selection Symmetry Obstruction and Dual-State Conditioning

**Avoid** residual sufficiency, universal symmetry breaking

**Bridge** Equivalent first answers can hide which weights a decoder must write next.

In the sign example, both `w = 1` and `w = -1` give the same first reading, yet the next contribution is `v w`. Seeing the written sign permits `v = w Delta y`. In `W_{1:k} + Delta y^(k)` the plus denotes two inputs. This example establishes a residual-only obstruction. Existence of a continuous selector over an entire family is a further question.

**Links** [Sign witness](04_weight_decoding/B_theory/BehavioralRefinement/WeightConditioning.lean), [selection conditions](01_foundations/B_theory/ClassicalGeometry/ContinuousSelection.lean), [conditioning study](04_weight_decoding/C_controlled_small_experiments/planted_resolution_tree/README.md)

### O3C. Schedule by chunking geometry

**Parents** [O2B](#o2b-functional-quotient-theta--), [O2F](#o2f-decoding-and-editing-y-w_0-to-w)

**Canonical name** Generation Schedule by Chunking Geometry Matrix

**Avoid** autoregression as a layout, universal best order

**Bridge** Once a decoder can write a model in pieces, we can vary both what each piece represents and when it is updated.

The study crosses seven schedules with five layouts. The layouts use flat parameter slices, sequential residual blocks, parallel `tanh` units, linear outer-product blocks and anchor-gated experts. Each linear block sums three rank-one terms fitted directly. Check which cells are defined. For fixed reads in Regime A, three cyclic sweeps reduced target MSE by 0.0200320 relative to one greedy pass on average. Joint ridge had still lower mean MSE. Compare solve counts and cost before attributing a gain to order.

The [recurrent-to-Transformer edit](04_weight_decoding/E_empirical_large_experiments/cross_paradigm_ssm_transformer_and_recursion/results/heldout.json) and stock each answered 36/128 ARC-Challenge questions correctly. Matching the total can conceal changed predictions. The paired 95% interval for the difference was [-4.6875, +4.6875] percentage points.

**Links** [Compatibility matrix](04_weight_decoding/C_controlled_small_experiments/schedule_and_chunking_matrix/results/compatibility_matrix.json), [scored comparison](04_weight_decoding/C_controlled_small_experiments/schedule_and_chunking_matrix/stage2_scorer/results/heldout.md)

### O3D. Variable projection and ridge-SVD

**Parents** [O2C](#o2c-classical-uat-to-a-conditional-meta-theorem), [O2F](#o2f-decoding-and-editing-y-w_0-to-w)

**Canonical name** Golub-Pereyra Variable Projection (VarPro) and Closed-Form Ridge-SVD Refiners

**Avoid** exact nonlinear solve, optimal truncated predictor

**Bridge** When a receiver is linear in some weights, solving for those weights first leaves a smaller problem for the decoder.

VarPro eliminates a linear subproblem conditional on nonlinear parameters. The ridge refiner fits a regularized operator to the current residual, factors it by truncated SVD and tests the nonlinear step. Truncation controls operator error. Uneven probe covariance can change which rank-limited predictor minimizes prediction error. In the recurrent study, both depth-two ridge variants beat 128-step AdamW on mean forward KL in all three regimes. One-step ridge scored best in each.

**Links** [Ridge implementation](04_weight_decoding/weight-decoding/src/weight_decoding/ridge_refiner.py), [recurrent study](04_weight_decoding/D_reproduced_medium_experiments/recurrent_parameter_generation/results/heldout.md)

### O3E. Disagreement and spectrum

**Parents** [O2A](#o2a-behavioral-fingerprint-y--s_ptheta), [O2D](#o2d-yoneda-perspective)

**Canonical name** Active Disagreement Trees and Spectral Concentration versus Numerical Rank

**Avoid** rank equals information, disagreement certificate

**Bridge** When several candidate models fit the same readings, ask a question on which their predictions differ.

Branch on the answer and repeat with the remaining candidates. A committee can share a blind spot. Compare the tree against random queries at the same budget. Numerical rank counts singular values above a stated threshold, while concentration measures how much squared magnitude lies in the leading directions. A high-rank panel can still spend nearly all its energy on one direction.

**Links** [Disagreement selection](03_behavioral_algebra/behavioral-algebra/src/behavioral_algebra/targets.py), [probe saturation](02_behavioral_fingerprinting/E_empirical_large_experiments/probe_saturation/README.md)

### O3F. Specialists and secants

**Parents** [O2A](#o2a-behavioral-fingerprint-y--s_ptheta), [O2E](#o2e-behavioral-algebra-yn-to-y)

**Canonical name** Subspace Pareto Super-Subjects and Curvature-Clamped Secant Extrapolation

**Avoid** guaranteed Pareto gain, automatic scaling law

**Bridge** Aligned fingerprints let us copy a specialist's strongest answers or continue a trend observed across several models.

For each domain choose a competent specialist on validation data, then measure regret against that specialist as well as aggregate loss. A lower sum can hide regressions. For a secant `B + (gamma - 1)(B - A)`, use a third validation snapshot to limit extrapolation when the path bends. Compare against temperature scaling to isolate confidence changes.

A positive target gain still leaves a separate transfer test. In [cross-family synthesis](03_behavioral_algebra/E_empirical_large_experiments/cross_family_llm_synthesis/results/heldout.json), the edited receiver scored 38/128 on ARC-Challenge against 36/128 for stock. The paired interval included zero (p = 0.625).

A [trajectory cone](03_behavioral_algebra/E_empirical_large_experiments/frontier_scale_deltas_and_cot_trajectory_cones/results/heldout.json) gained one GSM8K-CoT answer at each size, from 24 to 25 of 32 at 1.5B and from 25 to 26 at 3B (+3.125 percentage points each). Min-K% quarantined both MATH-500 cone evaluations. Neither result establishes a scaling law.

**Links** [Conditional bounds](03_behavioral_algebra/B_theory/BehavioralAlgebra/SuperSubjectAndSecant.lean), [specialist results](03_behavioral_algebra/C_controlled_small_experiments/specialist_pareto_and_secant/results/heldout.md)

### O3G. Soft Tikhonov projection

**Parents** [O2E](#o2e-behavioral-algebra-yn-to-y), [O2F](#o2f-decoding-and-editing-y-w_0-to-w)

**Canonical name** Soft-Tikhonov Covariance-Valley Projection

**Avoid** hard nulling, guaranteed preservation

**Bridge** A base model's answers tell an editor what should survive while it moves toward a new target.

For anchor states `H`, set `C = H^T H / n` and right-multiply a read matrix by `(I + lambda C)^(-1)`. Positive damping shrinks directions with large anchor energy most and leaves null directions unchanged. Check actual collateral drift on separate inputs.

**Links** [Projection](04_weight_decoding/weight-decoding/src/weight_decoding/stability.py), [damped edits](04_weight_decoding/weight-decoding/src/weight_editing/context_damped_multiblock.py)

### O3H. Probe-Rank Co-Scaling

**Parents** [O2A](#o2a-behavioral-fingerprint-y--s_ptheta), [O2F](#o2f-decoding-and-editing-y-w_0-to-w)

**Canonical name** Probe-Rank Co-Scaling

**Avoid** universal allocation law, rank equals probe count

**Bridge** With a fixed budget, a decoder can spend more on questions or on directions in which its answer can change.

At fixed width and channel, compare feasible pairs at cost `|P| x R` by setting the panel size to the integer part of budget divided by rank. This proxy differs from the teacher study's measured design in modeled FLOPs. There, (77, 64) beat the mean of (53, 110) and (101, 18) by 0.015514 MSE. In the separate 72M forecast, pooled R² was 0.707342 while all three within-channel R² values were negative. The evidence supports a local tradeoff only.

**Links** [Cost and allocation](04_weight_decoding/C_controlled_small_experiments/coscaling_and_symmetry_stress_matrix/analysis.py), [teacher contrasts](04_weight_decoding/C_controlled_small_experiments/coscaling_and_symmetry_stress_matrix/results/heldout.md), [forecast law](04_weight_decoding/E_empirical_large_experiments/zero_base_probe_scaling_law/law.py), [72M results](04_weight_decoding/E_empirical_large_experiments/zero_base_probe_scaling_law/results/heldout.md)

### O3I. Shared UTF-8 Lexical CLR

**Parents** [O2A](#o2a-behavioral-fingerprint-y--s_ptheta), [O2E](#o2e-behavioral-algebra-yn-to-y)

**Canonical name** Shared UTF-8 Lexical Centered Log-Ratio (CLR)

**Avoid** shared token IDs, tokenizer-independent probabilities

**Bridge** Two models may assign different numbers to the same word, so compare the strings they actually emit.

At a fixed boundary, intersect exact decoded UTF-8 strings. Subtract the mean logit over the intersection from each selected logit. This removes a common offset and discards total probability outside that set. At rank 8 the receiver gained 12/256 answers over the four-choice edit, with a paired 95% interval of [-0.0078125, 0.09765625]. On validation, both the lexical and shuffled edits preserved every base choice. This fixed subspace gave no clear evidence of new skills.

**Links** [Lexical comparison and implementation](02_behavioral_fingerprinting/E_empirical_large_experiments/cross_tokenizer_dense_observables/), [rank-eight comparison](02_behavioral_fingerprinting/E_empirical_large_experiments/cross_tokenizer_dense_observables/results/heldout.md)

The [fixed-string comparison](02_behavioral_fingerprinting/C_controlled_small_experiments/tokenizer_quantization_invariance_and_scale_meter/results/heldout_report.md) reached zero split discrepancy because centering removes the common denominator. FP16 and int8 retrieved every parent but exceeded the 5% distance threshold on Pythia-410M. See [precision](02_behavioral_fingerprinting/behavioral-fingerprinting/src/behavioral_fingerprinting/precision.py) and [precision ablations](02_behavioral_fingerprinting/behavioral-fingerprinting/configs/precision.json).

### O3J. Inference-Time Prompt-Cluster LCB Routing

**Parents** [O2A](#o2a-behavioral-fingerprint-y--s_ptheta), [O2E](#o2e-behavioral-algebra-yn-to-y)

**Canonical name** Inference-Time Prompt-Cluster Lower Confidence Bound (LCB) Routing

**Avoid** label-free training, oracle task routing

**Bridge** A new prompt can resemble questions on which a specialist reliably beat the usual choice.

Fit clusters and estimate paired gains on labeled development examples. Let a challenger replace the fallback only when its lower bound clears zero. At inference the prompt supplies the cluster without a domain label.

The [routing edit](03_behavioral_algebra/E_empirical_large_experiments/label_free_lcb_and_post_emergence_flow/results/heldout.json) tied stock at 36/128 on ARC-Challenge. The [compact bridge](04_weight_decoding/E_empirical_large_experiments/orthogonal_1b_8b_bridge_gate/results/heldout.json) scored 35/128 against the same 36/128. Both paired intervals included zero.

**Links** [Router](03_behavioral_algebra/behavioral-algebra/src/behavioral_algebra/lcb_routing.py), [paired scoring](03_behavioral_algebra/E_empirical_large_experiments/label_free_lcb_and_post_emergence_flow/score_frozen.py)

In the [pollution experiment](03_behavioral_algebra/D_reproduced_medium_experiments/non_diluting_pareto_consensus_under_wild_pollution/results/heldout_report.md), label-free quarantine and clone grouping preceded a labeled five-fold fit. Every prompt-only route fell back to a vertex. Specialist selection gained 35.972 pp without an interior mixture. See [pareto](03_behavioral_algebra/behavioral-algebra/src/behavioral_algebra/pareto.py), [atlas](03_behavioral_algebra/behavioral-algebra/src/behavioral_algebra/atlas.py) and [consensus ablations](03_behavioral_algebra/behavioral-algebra/configs/consensus.json).

### O3K. Observable load

**Parents** [O2A](#o2a-behavioral-fingerprint-y--s_ptheta), [O2B](#o2b-functional-quotient-theta--)

**Bridge** If two networks answer identically, which kinds of crowding can their answers reveal?

Estimate log2(M/d) for M planted features in width d. Pair each teacher with an output-preserving twin and measure prediction drift separately from error. The [combined estimate](02_behavioral_fingerprinting/C_controlled_small_experiments/behavioral_superposition_load_meter/results/heldout_summary.json) won 30/40 error comparisons, yet the Jacobian alone had lower mean error at every load. An output-only meter cannot detect redundant units that leave every answer unchanged.

Normalize the effective rank of the probe Jacobian by min(|P|, |C|). A width-256 planted fit reached R^2 = 0.9962 with zero twin drift. Real load remains unobserved.

### O3L. Trajectory transfer

**Parents** [O2A](#o2a-behavioral-fingerprint-y--s_ptheta), [O2E](#o2e-behavioral-algebra-yn-to-y)

**Bridge** A model can learn how a familiar training run changes and still miss the next checkpoint of another family.

Forecast late answers from early and middle answers. Compare against leaving the midpoint unchanged. Separately estimate a seed mean and compare with one raw seed. The Transformer-trained predictor failed to improve on unchanged midpoints or raw single seeds on these 36 Mamba trajectories. The [family bootstrap](03_behavioral_algebra/E_empirical_large_experiments/cross_architecture_manifold_transfer/inference.py) conditions on the donor bank. Architecture alone cannot explain the result from this design. In the [GSM8K fusion study](03_behavioral_algebra/E_empirical_large_experiments/generalist_manifold_denoising_and_fusion/results/heldout_receipt.json), both linear and spherical merges scored 1/256, below the Python specialist at 2/256 and stock at 6/256.

### O3M. Conditional generation and readout polish

**Parents** [O2A](#o2a-behavioral-fingerprint-y--s_ptheta), [O2F](#o2f-decoding-and-editing-y-w_0-to-w)

**Bridge** Does a decoder know whose answers to imitate before its final readout sees the target?

A shared prior supplies common weights. A fingerprint modulates the trunk and disjoint fit probes adjust the readout. [Polish](04_weight_decoding/C_controlled_small_experiments/hypernet_prior_plus_analytic_readout_polish/results/heldout_report.md) improved all 32 controlled teachers. To measure the trunk's contribution, keep the polish target fixed while removing or shuffling modulation.

### O3N. Receiver headroom and sparse edits

**Parents** [O2E](#o2e-behavioral-algebra-yn-to-y), [O2F](#o2f-decoding-and-editing-y-w_0-to-w)

**Bridge** If an edit works at one layer, should we repeat it everywhere?

Start with an ensemble (O1F). Use behavioral algebra (O2E) to specify the
desired change and decoding (O2F) to write it into one receiver. Ask two
questions separately. Which receiver accepts the change while preserving
other behavior? Which layers should retain their original dense computation?

[Headroom](03_behavioral_algebra/behavioral-algebra/src/behavioral_algebra/base_family_headroom.py)
counts free directions and estimates activation concentration. In
[Study 45](04_weight_decoding/E_empirical_large_experiments/flagship_architecture_shootout_dense_nonuniform_circuit_moe/RESULTS.md),
only Qwen2 passed the exploratory 512-token retention checks. That leaves
no clean pair for testing whether headroom predicts gain. Within a receiver,
compare the proposed mask to its inverse and random masks before crediting
the ordering (O4M). Compare the complete edited checkpoint to stock (O4N).

### O3O. Overlapping behavioral charts

**Parents** [O2A](#o2a-behavioral-fingerprint-y--s_ptheta), [O2B](#o2b-functional-quotient-theta--), [O2E](#o2e-behavioral-algebra-yn-to-y)

**Canonical name** OmniModalBridgePanel and UniversalOmniLatentAtlas

**Bridge** Can a spoken number and the same number in a chart identify the same behavioral change?

A [four-view probe](02_behavioral_fingerprinting/behavioral-fingerprinting/src/behavioral_fingerprinting/omnimodal_bridge_panel.py)
changes one fact across a chart, a transcript, a recording and a deduction.
Shared checkpoints tie the resulting charts to a common text reference.
[Planted tests](03_behavioral_algebra/behavioral-algebra/tests/test_universal_omni_latent_atlas.py)
recover a vision chart through an intermediate chart. Shuffling the partners
breaks recovery. A missing direction stays unidentified even with regularization.
The [donor tests](04_weight_decoding/weight-decoding/tests/test_omnimodal_donor_bridge.py)
check the resulting edits on synthetic responses. On real checkpoints,
test [prediction and retrieval](#o4o-cross-modal-prediction-and-retrieval)
before testing [the resulting model](#o4p-clean-donor-intersection-and-retention).

### O3P. Product-key routing and null-sink compaction

**Parents** [O2E](#o2e-behavioral-algebra-yn-to-y), [O2F](#o2f-decoding-and-editing-y-w_0-to-w)

**Canonical name** Product-key routing and null-sink compaction

**Bridge** When the target combines a few experts, the decoder can search two short lists for their addresses and skip empty assignments.

The [router](04_weight_decoding/weight-decoding/src/weight_decoding/ultra_circuit_kernels.py)
scores pairs by adding two subkey scores. With fixed selection count and
a square array of E experts, each subkey projection has width sqrt(E).
Compaction removes null slots before the expert computation. Sorting
and building E + 1 offsets still cost work across the layer.

**Avoid** sublinear forward pass, free sparsity

### O3Q. Whole-model synthesis without target training

**Parents** [O2A](#o2a-behavioral-fingerprint-y--s_ptheta), [O2F](#o2f-decoding-and-editing-y-w_0-to-w)

**Canonical name** Zero-SGD whole-model synthesis

**Bridge** If a fingerprint specifies an entire model, its decoder must supply every layer needed to generate text.

The [printer](04_weight_decoding/weight-decoding/src/weight_decoding/from_scratch_model_printer.py)
can learn from other models while taking zero gradient steps on the
target. Compare the output with a blank of the same width and depth.
A neural bottleneck can lose information during generation. Projecting
a teacher into a new geometry can already lose it before generation.

**Avoid** training-free learning, guaranteed reconstruction

### O3R. Nonlinear depth seams and cross-species trajectory compilation

**Parents** [O2B](#o2b-functional-quotient-theta--), [O2F](#o2f-decoding-and-editing-y-w_0-to-w)

**Canonical name** Closed-Form Nonlinear SiLU Depth Seams and Rotary Fourier SSM-to-Transformer Trajectory Compilation

**Avoid** linear orthogonal stitching across lineages, loss-free cross-species equivalence

**Bridge** When donor layers come from incompatible residual coordinate frames or from a recurrent state-space scan without attention heads, linear orthogonal rotations leave inter-stage mismatches that require nonlinear SwiGLU seam fitting or rotary Fourier kernel synthesis.

Across six depth stages assembled from three `O(576)`-scrambled `SmolLM` lineages (`rope_theta` in `{10000, 100000}`), consecutive linear orthogonal Procrustes seams collapsed final Layer-30 consensus cosine to `0.0365` (`6,238.87` diagnostic perplexity even after unrolled Wiener-shrunk gauge alignment), whereas closed-form `Cholesky + 3-Step ALS` `SiLU` micro-expert seams restored `0.9420` mean post-seam cosine (`3,280.61` diagnostic perplexity) at zero gradient steps. Coordinate-wise Adam preconditioning on `so(576)` (`331,776` skew-symmetric entries) and forced `32 -> 32` bijective `100k -> 10k` rotary assignments both degraded multi-donor alignment; scalar Frobenius-norm RMS momentum on `O(576)` and collision-free `26`-pair orthogonal rotary projection resolved those failures. Across species (`MambaForCausalLM -> LlamaForCausalLM`, zero pretrained Transformer weights), exploiting `(R_t b_Q)^T (R_s b_K) = b_Q^T R_{s-t} b_K` over `1024` lags synthesizes discrete `conv1d` and exponential state-space decay kernels on fast rotary planes while placing selective `C_t^T B_s` SVD factors on disjoint slow rotary planes.

**Links** [Spectral bridge identities](01_foundations/B_theory/ClassicalGeometry/Bridge.lean), [observation fibers](02_behavioral_fingerprinting/B_theory/README.md), [nonlinear SiLU seams](04_weight_decoding/weight-decoding/src/weight_decoding/nonlinear_silu_seams.py), [SSM-to-Transformer compiler](04_weight_decoding/weight-decoding/src/weight_decoding/ssm_to_transformer_compiler.py)

### What does a successful match establish?

[Seven held-out comparisons](tooling/prescale_readiness/EXPERIMENTS.md#comparisons-and-open-validation)
separate four questions that can give different answers on the same panel.

- **Is the correspondence unique?** A zero assignment gap leaves equally good permutations. Multimodal recall reached 41.04% despite ties. A positive gap certifies a unique optimum, yet only 1/6 teachers per Meta-KL target strictly preferred their own match.
- **Does another pass help?** The wire decoder identified 16/16 donors per panel. Four sequential sweeps minimized KL, while paired superiority and tree search each passed 0/4. The [streaming edit](04_weight_decoding/D_reproduced_medium_experiments/second_order_obs_streaming_tree_compiler/results/heldout_receipt.json) gained 1.316 percentage points in mean ARC accuracy but failed retention.
- **What remains invariant?** For an edit of norm at most `eps_zero`, return the original parameters before fitting. Otherwise polish inside the QR frame before inverse transport. Small drift on orthogonal twins leaves general basis changes untested. Chart calibration fits whitening and quantiles separately on calibration rows. It cannot certify a quantized parent or break a genuine tie.
- **Which outcome changed?** In the [1,000-entry donor screen](03_behavioral_algebra/E_empirical_large_experiments/wild_hub_1k_stratified_ingestion_and_decontamination/results/heldout.json), Min-K% caught 172/172 planted exposures with no clean false alarms. The larger atlas caught 559/559 and passed 89.67% of donor-benchmark pairs. Planted controls cannot establish membership in a real training corpus.

The [flow study](04_weight_decoding/D_reproduced_medium_experiments/behavioral_flow_matching_and_tree_transport/results/heldout_audit_supplement.md) shows why agreement alone can mislead. On attention compilation the closed tree matched 242/256 choices, ahead of four S1 sweeps (229) and best of four (230), but behind the open tree (245). The paired lower bound was -12. Across all five settings the closed tree failed retention and exact assignment recovery, so 0/5 joint gates passed. Returning the original weights at `Delta_z == 0` is a separate property, checked directly in FP32 and FP64.

## Order 4. Formal hypotheses, gauge edge cases and implementation mechanics

In the [anchor comparison](04_weight_decoding/D_reproduced_medium_experiments/procrustes_gauge_pinning_and_teacher_scaling_law/results/heldout_report.md), Mode A and polished teacher 0 both matched 64/64 globally despite 21 versus 2 strict row wins. At 512 teachers [procrustes](04_weight_decoding/weight-decoding/src/weight_decoding/procrustes.py) weight regression missed Unpinned KL.

### O4A. Compact fibers and gauges

**Parents** [O3A](#o3a-four-error-terms), [O3B](#o3b-selection-and-dual-state)

**Canonical name** Compact Quotient Fibers versus Non-Compact Gauge Orbits

**Avoid** all symmetries are compact, arbitrary head swaps

**Bridge** Before choosing weights continuously, check whether equivalent implementations can run off to infinity.

A continuous observation on a compact task quotient into a metric space has compact fibers. In raw LoRA coordinates `BA = (BG)(G^(-1)A)` for invertible `G` in `GL_r`, so even scalar rescaling can give unbounded factors. Check normalization scale-shift claims against epsilon and affine compensation. Grouped-query key-value permutations require matching query groups and output wiring. Those permutations form a finite symmetry.

**Links** [Compact families](01_foundations/B_theory/ClassicalGeometry/CompactFamily.lean), [LoRA coordinates](04_weight_decoding/weight-decoding/src/weight_decoding/lora_shared_chart.py), [attention construction](01_foundations/B_theory/ClassicalGeometry/AttentionSynthesis.lean)

### O4B. Odd tanh and CanonicalRoot

**Parents** [O3B](#o3b-selection-and-dual-state), [O3C](#o3c-schedule-by-chunking-geometry)

**Canonical name** Odd-tanh Sign-Canonicalized Weight-Atom Encodings and CanonicalRoot

**Avoid** unique gauge, arbitrary sign invariance

**Bridge** A history encoder should give the same summary when a change of coordinates leaves a block's computation unchanged.

Because `tanh(-x) = -tanh(x)`, flipping both read and write signs preserves the atom. Use the largest absolute coordinate to fix their joint sign before pooling and test paired flips and rank permutations. The separate `CanonicalRoot` decoder shares nested filters and combines rank-one operators. Shared coordinates alone do not establish uniqueness.

**Links** [Atom encoder](04_weight_decoding/weight-decoding/src/weight_decoding/atoms.py), [paired sign test](04_weight_decoding/weight-decoding/tests/test_stream.py), [decoder modules](04_weight_decoding/weight-decoding/src/weight_decoding/)

### O4C. Probe step gate (alpha_k*)

**Parents** [O3C](#o3c-schedule-by-chunking-geometry), [O3D](#o3d-variable-projection-and-ridge-svd)

**Canonical name** Probe-Monotone 1D Line-Search Step Gate

**Avoid** global line minimum, guaranteed test improvement

**Bridge** After proposing a block, compare several step sizes with leaving the current model alone.

Choose `alpha_k*` by approximate search over nonnegative scales, including zero. Require a strict improvement in the deterministic fixed-panel loss plus a nonnegative quadratic step penalty. A tie keeps zero. For `k > K_train` the gate can still protect that probe loss, while error on unseen inputs can grow. Report both curves.

**Links** [Step gate](04_weight_decoding/weight-decoding/src/weight_decoding/ridge_refiner.py), [gate tests](04_weight_decoding/weight-decoding/tests/test_ridge_refiner.py), [exact scalar lemma](04_weight_decoding/B_theory/BehavioralRefinement/GreedyResolution.lean)

### O4D. Three-tensor checkpoint state

**Parents** [O3B](#o3b-selection-and-dual-state), [O3C](#o3c-schedule-by-chunking-geometry)

**Canonical name** Pure 3-Tensor Markov Checkpoint State

**Avoid** constant total training memory, hidden mutable history

**Bridge** A decoder can replay a block if it saved the fit states, probe states and weight summary that the step used.

With fixed parameters, inputs and step index, advance `(h_fit, h_probe, w_state)` without mutating history. Recompute one block during backpropagation and compare losses and gradients with an uncheckpointed run. The `O(1)`-block claim covers temporary replay work. Saved boundary tensors still accumulate with depth.

**Links** [Checkpoint step](04_weight_decoding/weight-decoding/src/weight_decoding/stream.py), [gradient parity tests](04_weight_decoding/weight-decoding/tests/test_recurrent.py)

### O4E. Target versus realization

**Parents** [O3A](#o3a-four-error-terms), [O3E](#o3e-disagreement-and-spectrum), [O3F](#o3f-specialists-and-secants)

**Canonical name** Compiled Target Quality versus Realized Weight Quality and Competence Gating

**Avoid** target gain equals model gain, full-vocabulary chance

**Bridge** Check whether the specialists give useful answers before asking how closely a standalone model can copy them.

Screen each home specialist on independent data against Base and, where applicable, uniform chance over its valid alphabet of size `m` with loss `log(m)`. Apply the prespecified margins. Compare compiled `y*` with the reference to diagnose target quality and observation limits (`E_obs`). Compare the final `f^(K)` with that target on the same evaluation rows to diagnose realization losses including `E_sel`. These gaps need not isolate a single theoretical term.

The [compact anchor edit](03_behavioral_algebra/E_empirical_large_experiments/compact_anchor_and_verifier_purification/results/heldout.json) tied stock at 36/128 on ARC-Challenge. A useful change in the target must survive decoding and affect the endpoint the study measures.

In [dense synthesis](04_weight_decoding/E_empirical_large_experiments/clean_slate_dense_transformer_synthesis/results/heldout_receipt.json), conditioning and the learned prior both produced 0/256 strict GSM8K matches. Stock reached 4/256. This panel gives no evidence that the conditioning transferred a usable advantage.

**Links** [Competence gates](03_behavioral_algebra/behavioral-algebra/src/behavioral_algebra/targets.py), [realization metrics](03_behavioral_algebra/behavioral-algebra/src/behavioral_algebra/diagnostics.py), [query study](04_weight_decoding/C_controlled_small_experiments/query_pool_decoupling/README.md)

### O4F. Strict full-replay LOEO

**Parents** [O3A](#o3a-four-error-terms), [O3G](#o3g-soft-tikhonov-projection)

**Canonical name** Strict Full-Replay Leave-One-Edit-Out (LOEO) and Subject-Prefix Token Averaging

**Avoid** subtract-one attribution, batch flip as causal credit

**Bridge** When edits share a fitted update, removing one request can change what the others do.

For each retained edit, average its subject-token keys across the chosen prefixes. To omit an edit, remove all its contexts before fitting, rebuild the update from the same base and score every original row. Count a necessary flip only when the full batch flips that row and the omission loses it. Report interference on the other rows separately.

**Links** [Context averaging](04_weight_decoding/weight-decoding/src/weight_editing/context_damped_multiblock.py), [omission evaluator](04_weight_decoding/weight-decoding/src/weight_editing/loeo_attribution.py), [routing study](04_weight_decoding/C_controlled_small_experiments/causal_subject_routing_v3/README.md)

### O4G. Streaming inducing-point compilation

**Parents** [O3D](#o3d-variable-projection-and-ridge-svd), [O3H](#o3h-probe-rank-co-scaling)

**Canonical name** Streaming Inducing-Point Compilation

**Avoid** constant total memory, free probes

**Bridge** Keep the running sums needed for a fit and discard each batch of probe activations after it contributes.

For fixed inducing queries, update a running maximum, softmax denominator and weighted numerator per query. Rescale earlier sums whenever the maximum increases. With fixed width, rank, batch and inducing count, working memory is O(1) in the number of branches. Backward replay still reads batches again. A separate normal-equation stream measured the same peak allocation for 256 and 65,536 branches. The two algorithms retain different statistics.

**Links** [Inducing attention](04_weight_decoding/weight-decoding/src/weight_decoding/inducing_attention.py), [normal equations](02_behavioral_fingerprinting/behavioral-fingerprinting/src/behavioral_fingerprinting/streaming_accumulator.py), [allocation measurements](02_behavioral_fingerprinting/E_empirical_large_experiments/cross_tokenizer_dense_observables/stream.json)

### O4H. Content-Normalized Continuation Readouts

**Parents** [O3E](#o3e-disagreement-and-spectrum), [O3I](#o3i-shared-utf-8-lexical-clr)

**Canonical name** Content-Normalized Continuation Readouts

**Avoid** option letter as content, prior-free competence

**Bridge** A model that always favors the letter B can still assign different probabilities to the full answers.

Score each complete continuation by log probability per UTF-8 byte. Subtract a development-selected multiple of the same score after the null prefix `Answer:`, then center over options. Removing letter-only labels eliminates that source of option-prior collapse. Native token paths, content priors and task difficulty remain. Check option counts and accuracy separately on fresh families.

For the [compact bridge](04_weight_decoding/E_empirical_large_experiments/orthogonal_1b_8b_bridge_gate/results/heldout.json), upstream ARC-Challenge accuracy fell by one answer in 128. Its paired 95% interval ran from -3.125 to +1.5625 percentage points. That test concerns the exported checkpoint and the upstream scoring rule. It cannot isolate how much a particular continuation normalization contributes.

**Links** [edit construction](04_weight_decoding/E_empirical_large_experiments/orthogonal_1b_8b_bridge_gate/intervention.py), [scoring rule](04_weight_decoding/E_empirical_large_experiments/orthogonal_1b_8b_bridge_gate/score_frozen.py)

### O4I. Conditional Appended Circuit Growth

**Parents** [O3C](#o3c-schedule-by-chunking-geometry), [O3J](#o3j-inference-time-prompt-cluster-lcb-routing)

**Canonical name** Conditional Appended Circuit Growth

**Avoid** guaranteed isolation, equal rank means equal storage

**Bridge** A receiver can activate an extra block only on inputs that resemble its training cases.

Compare a routed update with a fixed update at equal nominal rank and again at equal stored size. In the upstream tests, [routed growth](04_weight_decoding/E_empirical_large_experiments/routed_block_growth_and_subspace_beam/results/heldout.json) reached 37/128 on ARC-Challenge and [coupled GSVD](04_weight_decoding/E_empirical_large_experiments/coupled_multilayer_gsvd_decoding/results/heldout.json) reached 38/128, each against stock at 36/128. Neither paired interval excluded zero.

The [widened receiver](04_weight_decoding/E_empirical_large_experiments/trust_region_repacking_and_superposition_net2wider_1b_3b/results/heldout_receipt.json) gained 2.09 and 4.17 percentage points on ARC-Challenge and ARC-Easy using displayed rates. The reported ARC-Easy p = 0.0042 does not override the retention veto. The export preserves scores and artifact hashes, so the paired p-value cannot be recomputed from it alone.

**Links** [circuit implementation](04_weight_decoding/E_empirical_large_experiments/routed_block_growth_and_subspace_beam/circuits.py), [retention checks](04_weight_decoding/E_empirical_large_experiments/trust_region_repacking_and_superposition_net2wider_1b_3b/score_frozen.py)

### O4J. Assignment and polish controls

**Parents** [O3D](#o3d-variable-projection-and-ridge-svd), [O3M](#o3m-conditional-generation-and-readout-polish)

**Bridge** A lower average loss can hide a generator that gives several teachers the same favorite student.

Form a teacher-by-student KL matrix on held-out inputs. Compare each row's minimum with the minimum-cost one-to-one assignment. The [chunked comparison](04_weight_decoding/D_reproduced_medium_experiments/unstarved_chunked_hypernetwork_bakeoff/results/heldout_report.md) matched 16/16 under a familiar-base design. The [GSM8K comparison](04_weight_decoding/E_empirical_large_experiments/clean_slate_dense_transformer_synthesis/results/heldout_receipt.json) instead asks whether the generated model solves new problems. Neither generated trunk solved a held-out item.

### O4K. Matched families and two-hop scoring

**Parents** [O3J](#o3j-inference-time-prompt-cluster-lcb-routing), [O3L](#o3l-trajectory-transfer)

**Bridge** The last answer can be right even when the first prediction was wrong.

For a composite, use the predicted branch to select the next question and the template to select the donor. Count final hits and joint hits separately. Resample families sharing first-hop primitives together and reselect the strongest comparator per draw. A separate [repacking comparison](04_weight_decoding/E_empirical_large_experiments/elastic_dense_expansion_and_repacking_1b_8b/results/heldout_receipt.json) used single-question accuracy. Repacking passed retention and moved ARC-Challenge from 62/144 to 66/144 (+2.77 percentage points using displayed rates). ARC-Easy fell by one answer, from 171/288 to 170/288.

### O4L. Probe-observability gauge section

**Parents** [O3I](#o3i-shared-utf-8-lexical-clr), [O3M](#o3m-conditional-generation-and-readout-polish)

**Canonical name** Probe-observability gauge section

**Avoid** universal architecture identification

**Bridge** Fix the same probe bank and express the whole residual stream in one frame before comparing two sets of weights.

The [35 public Lean theorems on gauge and block geometry](04_weight_decoding/B_theory) use exact arithmetic. For the [probe section](04_weight_decoding/B_theory/WeightDecoding/ProbeSection.lean), supply a positive-diagonal QR of the **square**, covariant probe cross-matrix. A one-dimensional identity embedding, unit probe and unit observation give cross-matrix 1 at depth zero, so the hypotheses have an instance. This establishes neither rank for a particular panel nor numerical stability. The global orthogonal frame leaves the readout unchanged. Rounding and tying the readout to the embedding require separate checks.

The [observability](04_weight_decoding/weight-decoding/src/weight_decoding/observability.py) module computes the positive-diagonal Iwasawa-QR section `pi_P(w)`. Its witness `U(w)` transports a differential back to the native frame. The [shape decoder](04_weight_decoding/weight-decoding/src/weight_decoding/shape_decoder.py) conditions on shape and byte responses. See the [gauge transport ablations](04_weight_decoding/weight-decoding/configs/gauge_transport.json).

**0/4 frozen gates passed** in the [probe observability test](04_weight_decoding/D_reproduced_medium_experiments/any_architecture_probe_observability_decoder/results/heldout_report.md). The 32 users and 32 foreign donors faced shared prompts with recurring rules. Transfer covered one unseen synthetic Transformer structure (7 layers, width 144, feed-forward width 400, 6 query heads, 3 KV heads, vocabulary 576). This gives no universal architecture guarantee.

1. **Precision.** FP32 execution met the broader 1e-6 goal in 0/64 models, the original 1e-5 limit in 45/64 and the revised 5e-5 limit in 64/64 (maximum 4.196e-5). All 64 models met both frozen FP64 thresholds for execution (`< 1e-12`, maximum 1.279e-13) and round-trip inverse error (`< 1e-12`, maximum 1.117e-13). Gate 1 failed because only 61/64 met the separate 2e-6 storage limit for FP32-rounded weights executed in FP64 (maximum 3.860604e-6).
2. **Scarce output.** Pooled KL was 1.004892 versus 0.723357 native. None of four paired upper bounds cleared zero. The raw control also changes the matching loss.
3. **Unseen output.** Pooled and the Mean shape prior produced the same complete permutation, including every error (20/32 each, paired p = 1.0). Strict row wins were 4 versus 3. Unique assignment gaps were 0.002092 versus 0.001255 total KL. Every transfer arm used true-target readout polish, so the matches cannot be attributed to fingerprint conditioning. The frozen fixed-point null permutes across rules. The descriptive within-rule tail was 18,048/110,075,314,176 (p = 1.640e-7). Paired correctness tests assume exchangeability despite one-to-one coupling. Pooled rollouts passed 0/32 times. Fifteen distinct sequences from one prefix and a printability/diversity screen establish no fluency.
4. **Editing.** Alignment improved donor KL from 1.873678 to 1.838370 and accuracy from 32.62% to 33.89% against the unedited user. Upper bounds failed for donor KL versus raw editing (+0.007006), original-rule NLL retention (+8.268% against 2%) and prose versus replacement (+0.560275). Zero edits bypass computation. For nonzero edits, damped ridge polish after restoring native coordinates admits 0.0464 gauge drift. The package applies optional polish in canonical coordinates before undoing the frame.

**Exploratory evidence.** Matched versus shuffled conditioning improved scarce KL before polish (upper bound -0.040101), but the advantage disappeared after polish (+0.003651). Neither unseen intervention cleared zero (+0.125237 before and +0.031003 after). Refinement changes compute, capacity and objectives together. The frozen bounds use 10,000 paired draws at one-sided alpha 0.0025.

### O4M. Placement and router controls

**Parents** [O3K](#o3k-observable-load), [O3N](#o3n-receiver-headroom-and-sparse-edits)

**Bridge** A mask can work because of how many dense layers it leaves alone.

In [Study 43](tooling/prescale_readiness/EXPERIMENTS.md#study-43-can-routing-preserve-a-dense-receiver),
PEER routed aligned SwiGLU atoms independently at every layer. It beat the
static sum by 41.64 points yet lost 3.39 points to 1.5B stock. That comparison
leaves placement and routing entangled.

[Study 44](tooling/prescale_readiness/EXPERIMENTS.md#study-44-which-layers-need-experts)
varied them separately. At 3B, preserving half the dense layers and spending
the same storage on more experts per routed layer lifted High from the
all-layer baseline of 60.16% to 65.15%. Inverse scored 65.12% and random
masks scored 64.81% to 65.15%. These comparisons support sparse placement
but leave the superposition ordering unresolved. The 1.5B development
IFEval miss and held-out item 368 sensitivity warrant exploratory language.

Smoothing logits reduced selection churn from 11.57% to 10.75% at 3B.
Momentum gained 4.644 points over Live under uniform placement and only
0.069 points under sparse placement. Myopic led in aggregate. A zero expert
can still occupy a kernel slot, so skipping real experts gives no timing bound.

### O4N. Paired architecture comparisons

**Parents** [O3B](#o3b-selection-and-dual-state), [O3N](#o3n-receiver-headroom-and-sparse-edits)

**Bridge** What would the unedited model have answered on the same items?

[Study 45](tooling/prescale_readiness/EXPERIMENTS.md#study-45-do-the-best-edits-beat-stock)
paired each checkpoint with same-size stock. Seven merge controls collapsed.
B1 at 3B and C+ at 7B gained 0.825 and 1.053 points on the equal-suite mean.
The item-level McNemar tests gave p = 0.245 and 0.451. Neither establishes
superiority after selection. C+ also used 74.7% more parameter storage and a
different LightEval backend. Retention hashes bind the summaries without
supplying raw sequences. The recovery tests expect a sealed fixture, while
the [scored replay](tooling/prescale_readiness/EXPERIMENTS.md#replaying-the-circuit-studies)
requires the complete held-out export.

### O4O. Cross-modal prediction and retrieval

**Parents** [O3K](#o3k-observable-load), [O3O](#o3o-overlapping-behavioral-charts)

**Canonical name** Rank-2 cross-modal stitching

**Bridge** A map can bring a point back to its starting place after sending it to the wrong destination.

The [indistinguishable pair bound](02_behavioral_fingerprinting/B_theory/BehavioralFingerprinting/Examples.lean#L8)
says that if two observations coincide, a predictor of a scalar target
must miss at least one value by half the gap or more. It does not imply
that two coordinates suffice. The [chart maps](03_behavioral_algebra/behavioral-algebra/src/behavioral_algebra/universal_omni_latent_atlas.py)
can be tested directly by predicting a second view of the same checkpoint.

In [Study 46](tooling/prescale_readiness/EXPERIMENTS.md#study-46-do-paired-views-predict-another-chart),
28 directed pairs came from just ten held-out checkpoints. Pairing reduced
MSE to 601.25 from 1,111.83 with shuffling and 4,718.15 with truncation.
Independent charts scored 24.52. Stitched R² was -44.66 and mean donor
utility fell from -0.73990 with shuffling to -0.76279. The tested linear
bridge failed to predict across charts despite beating both named controls.

### O4P. Clean donor intersection and retention

**Parents** [O3N](#o3n-receiver-headroom-and-sparse-edits), [O3O](#o3o-overlapping-behavioral-charts)

**Canonical name** OmniModalAtlasDonorHarvester

**Bridge** A donor that qualifies for one exam may drop out when the same model must sit all ten.

The [specialist bound](03_behavioral_algebra/B_theory/BehavioralAlgebra/SuperSubjectAndSecant.lean#L9)
assumes a best specialist on each domain and a gap against every single
donor on some domain that exceeds the summed compilation error budget.
The [harvester](04_weight_decoding/weight-decoding/src/weight_decoding/omnimodal_donor_bridge.py)
fits responses inside the receiver. Its eligibility rules guarantee
neither that gap nor that error budget.

[Study 47](tooling/prescale_readiness/EXPERIMENTS.md#study-47-do-eligible-donors-improve-the-receiver)
used 256 probes and two eligible checkpoints from one lineage out of
48 fit donors. The 32B PEER edit gained one clean answer and passed
retention. The 3B widened model gained twelve but exceeded the perplexity
limit. All eight Holm-adjusted p-values were 1.000. The experiment leaves
the effect of broader donor diversity unresolved.

### O4Q. Routing parity and decode cost

**Parents** [O3N](#o3n-receiver-headroom-and-sparse-edits), [O3P](#o3p-product-key-routing-and-null-sink-compaction)

**Canonical name** Paired decode cost

**Bridge** Once a sparse layer selects the right experts, time the whole decoder on the same hardware to see what the selection saves.

[Study 48](tooling/prescale_readiness/EXPERIMENTS.md#study-48-does-faster-routing-lower-decode-cost)
matched every product-key slot and all 24 greedy plugin tokens.
At 65,536 experts the router was 2.222 to 2.774 times faster. The full
stack still exceeded 1.25 times dense 14B cost and saved less than
a factor of four against dense 70B on each device class.

**Avoid** active parameter count as latency, token parity as a quality test

### O4R. Within-chart response and open-loop transfer

**Parents** [O3D](#o3d-variable-projection-and-ridge-svd), [O3O](#o3o-overlapping-behavioral-charts)

**Canonical name** Open-loop cross-modal prediction

**Bridge** A receiver can reveal half its probe answers within one chart, while a bridge must predict another chart from the source alone.

[Study 49](tooling/prescale_readiness/EXPERIMENTS.md#study-49-does-response-prediction-cross-modalities)
separated atlas coordinates, measured responses and directed bridges.
The 10,000-repository fit led on atlas coordinates. Analytical OBS-SVD
retrieval led within charts (R² = 0.9584). Every bridge R² was negative,
including that of the full nonlinear predictor. Repeated directions
on one lineage share evidence.

**Avoid** universal representation, independent bridge directions

### O4S. Teacher fluency before mixing

**Parents** [O3M](#o3m-conditional-generation-and-readout-polish), [O3Q](#o3q-whole-model-synthesis-without-target-training)

**Canonical name** Projected teacher fluency

**Bridge** Before combining teachers, check whether each can still generate prose in the proposed target geometry.

In [Study 50](tooling/prescale_readiness/EXPERIMENTS.md#study-50-can-a-fingerprint-produce-a-fluent-model),
the width-64 circuit and its matched blank both exceeded 150,000
perplexity. At width 1,536, four cross-family activation-subspace
projections preserved over 97% of calibration energy. All four missed
the perplexity limit of 25 before mixing. Changes in attention layout
and rotary frequencies confound attribution to projection alone.
This development result closed confirmation and leaves the proposed
mixture untested.

**Avoid** retained energy as a fluency certificate, impossibility of synthesis

### O4T. Rectangular Stiefel anti-cloning, packed VQ round-trip and twin-swapped exchangeable induction

**Parents** [O3Q](#o3q-whole-model-synthesis-without-target-training), [O3R](#o3r-nonlinear-depth-seams-and-cross-species-trajectory-compilation)

**Canonical name** Rectangular Stiefel Procrustes Anti-Cloning, Physical Packed Fisher-RVQ Round-Trip and Twin-Swapped Exchangeable Bigram Induction

**Avoid** width mismatch as zero similarity, simulated quantization without bitstream decode, fixed-lag or position-imbalanced copying (`B nearest index 24`) as content-addressed induction, perplexity reduction as reasoning recovery

**Bridge** Changing width or quantizing subvectors does not by itself prove circuit novelty or standalone reasoning, so audit both full-width and semantic-subspace rectangular Procrustes alignment against scrambled and oracle donors, decode physical bitstreams from disk bytes, and test position-balanced twin-swapped exchangeable bigram induction (`<= 50%` `B`-only ceiling) alongside strictly unseen prose and unmodified downstream benchmarks.

In [Study 51](tooling/prescale_readiness/EXPERIMENTS.md#study-51-can-algebraic-compilation-or-a-compressed-hypernetwork-build-a-standalone-language-model), all `10/10` strict initial (`dea2dae0`) primary contrasts and `2/2` amended exploratory superiority contrasts achieved paired WikiText-2 `byte_perplexity` bootstrap 95% intervals strictly below `1.0` on both the unmodified `62`-document split and the strictly unseen `60`-document disjoint subset after excluding the `2/62` articles (*Du Fu* and *Kiss You (One Direction song)*) overlapping Stage-1 passages (`0.2675` to `0.5318` on `60`-doc unseen against scrambled-average and random-init controls; `0.9240` `[0.9118, 0.9356]` for `0`-gradient `48`-layer `Mamba-370M -> Llama` against `240.9s`-trained random-init SGD, while trailing `Mamba-370M` by `2.6557x` `[2.5741, 2.7509]`; `0.7519` `[0.7448, 0.7588]` for `24`-layer compiled `Mamba-130M` + `240.6s` soft-teacher KL against its equal-polishing-wall-clock `240.9s` random-init control, qualified by `+132.4s` compile preprocessing, `387 vs 320` steps, and frozen transferred Mamba lexical weights; `0.7894` `[0.7536, 0.8234]` in the combined 6-bit `FRVQP001` quantization + post-quantization closed-loop readout/`RMSNorm` calibration comparison against open-loop matrices, with `0.060159` `fp32` / `0.060108` `bf16` pure pre-calibration `2D` relative `L2` error; and `0.9372` `[0.9337, 0.9407]` for `16.25x`-compressed `r_v = 64` `basisbank_hypernetwork` against its paired `180.0s` direct `88.09M` random-init control). After disclosing that the legacy `variable_offset_induction_256` suite allowed a `1`-token positional shortcut (`copy successor of B nearest body-word index 24` = `247/256 = 96.4844%` ignoring `A`), zero-gradient `nonlinear_silu_seams` scored **`223/256` (`87.11%`, `0/256` `B`-foil capture, `109/128` both-twins correct, strict-primary Holm `p = 9.05e-66`)** on the `128`-pair twin-swapped exchangeable bigram induction suite (`<= 50.00%` `B`-only ceiling), and zero-gradient `ssm_to_transformer_zero_sgd` reached `19/64` (`29.69%`, strict-primary Holm `p = 2.10e-4`) non-degenerate open-ended continuations.

Rectangular Stiefel auditing (`3,068` verified Stiefel Parseval identities with `max |s_rect - s_projected * sqrt(coverage)| = 9.39e-07 < 1e-6`) shows why exact-shape similarity checks are insufficient: `nonlinear_silu_seams` (`d = 768`), `progressive_block_booster` (`d = 756`), and `disjoint_circuit_council` (`d = 864`) exhibit full-width embedding `s_rect` of `0.7449`, `0.8407`, and `0.9002`, yet retain `0.9005`, `0.9102`, and `0.9128` uncentered similarity inside their leading `[:576]` semantic subspace (close to the `0.9266` three-donor barycenter), whereas black-box `basisbank_hypernetwork` (`d = 512`) has centered embedding `s_rect = 0.1523` and `OV` transported cosine `0.0069`, and `50,280`-vocabulary Mamba-compiled Transformers explicitly report `UNVERIFIABLE` against `49,152`-vocabulary `SmolLM` embeddings (`<= 0.4327` cross-shape `[:576]` `OV` similarity). On unmodified `arc_challenge` (`N = 1,172`), `arc_easy` (`N = 2,376`), `piqa` (`N = 1,838`), and `hellaswag` (`N = 10,042`), **0/40** strict-primary Holm-corrected multiple-choice contrasts beat paired random-init or scrambled-average controls (`alpha = 0.05`), all candidates remain far below pretrained `SmolLM2-135M` and `Mamba-130M/370M` ceilings, and all evaluated compiled models score `0/1,319` (`0.0000`) on strict-match `gsm8k`.

**Links** [Study 51 protocol](04_weight_decoding/E_empirical_large_experiments/zero_gradient_circuit_synthesis_and_seams/PROTOCOL.md), [Study 51 results](04_weight_decoding/E_empirical_large_experiments/zero_gradient_circuit_synthesis_and_seams/RESULTS.md), [rectangular gauge auditor](04_weight_decoding/weight-decoding/src/weight_decoding/orthogonal_gauge_recovery.py), [packed Fisher-RVQ coder](04_weight_decoding/weight-decoding/src/weight_decoding/fisher_rvq_circuit_coder.py), [BasisBank hypernetwork](04_weight_decoding/weight-decoding/src/weight_decoding/basisbank_hypernetwork.py)

[The experiment catalog](tooling/prescale_readiness/EXPERIMENTS.md) connects these tests to [behavioral-fingerprinting 1.0.0](02_behavioral_fingerprinting/behavioral-fingerprinting/CHANGELOG.md), [behavioral-algebra 1.0.0](03_behavioral_algebra/behavioral-algebra/CHANGELOG.md) and [weight-decoding 1.2.0](04_weight_decoding/weight-decoding/CHANGELOG.md).
