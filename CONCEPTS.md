# Tree of Concepts

Can you tell two models apart by asking them questions? If you can, can you write a third model that gives the answers you want? These are separate problems in **Meta Universal Approximation Theory**, the MUAT research program.

## Does a closer match make a better model?

The [41-study catalog](tooling/prescale_readiness/EXPERIMENTS.md#atlas-and-compiler-results) separates three questions.

1. **Can we find a match?** Behavioral fingerprinting 0.9.0 fits whitening on a separate bridge. Active probes found more matches than uniform ZCA on the [open atlas](02_behavioral_fingerprinting/E_empirical_large_experiments/wild_hub_10k_atlas_and_isotropic_rosetta/results/heldout_report.md). A disconnect after the claim left confirmation unmeasured.
2. **Can we choose a better target?** Behavioral algebra 0.7.0 selects a donor for each prompt cluster. Adding a projected contrast trailed the stock receiver at both sizes in [open validation](04_weight_decoding/E_empirical_large_experiments/pareto_pilot_track_a_frozen_vocab_3b_8b_unmodified_harness/results/heldout_report.md). The reserved panel stayed sealed.
3. **Does the edit help?** Weight decoding 1.0.0rc2 supports sequential edits. [Fused selection](04_weight_decoding/E_empirical_large_experiments/fused_gauss_seidel_obs_compiler_ablation_1b_3b/results/heldout_report.md) reduced prose perplexity and natural-stop repetition, yet tied Base on 13/128 correct first digits and increased forced repetition. A [separate growth test](04_weight_decoding/E_empirical_large_experiments/pareto_pilot_track_b_superposition_custom_blueprint_unmodified_harness/results/heldout_report.md) stopped at the overlap screen after its claim, before any held-out scoring.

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

A question can keep the same completed text while moving a shared prefix across the answer boundary. Compare that measurement change separately from replacing the checkpoint with a rounded twin.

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

**Links** [Target operators](03_behavioral_algebra/behavioral-algebra/src/behavioral_algebra/targets.py), [mixtures](05_papers/paper1_muat/mixtures.tex)

A safe routing rule can return the strongest individual donor. Test whether any apparent gain survives removal of interior mixtures and whether the route depends on labels at inference.

### O2F. Decoding and editing ((Y*, W_0) to W)

**Parents** O1E, O1F

**Canonical name** Unified Weight Decoding and Surgical Editing

**Avoid** exact inversion, lossless edit

**Bridge** A weight generator can start with an empty model or change an existing one to meet the same behavioral request.

In `(Y*, W_0) -> W`, use `W_0 = 0` for from-scratch synthesis and `W_0 = theta_base` for a base-anchored update. For an edit, also specify the behaviors to preserve and measure their drift separately.

**Links** [From-scratch heads](04_weight_decoding/weight-decoding/src/weight_decoding/from_scratch_heads.py), [editing solver](04_weight_decoding/weight-decoding/src/weight_editing/context_damped_multiblock.py)

## Order 3. Project mechanisms, error laws and algorithms

A coordinate change can preserve a readout exactly. Generating a new model and preserving a nonzero edit through a second readout fit are separate tests.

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

**Links** [Sign witness](04_weight_decoding/B_theory/BehavioralRefinement/WeightConditioning.lean), [selection conditions](01_foundations/B_theory/ClassicalGeometry/ContinuousSelection.lean), [conditioning study](04_weight_decoding/C_controlled_small_experiments/planted_resolution_tree/README.md)

### O3C. Schedule by chunking geometry

**Parents** O2B, O2F

**Canonical name** Generation Schedule by Chunking Geometry Matrix

**Avoid** autoregression as a layout, universal best order

**Bridge** Once a decoder can write a model in pieces, we can vary both what each piece represents and when it is updated.

The study crosses seven schedules with five layouts. The layouts use flat parameter slices, sequential residual blocks, parallel `tanh` units, linear outer-product blocks and anchor-gated experts. Each linear block sums three rank-one terms fitted directly. Check which cells are defined. For fixed reads in Regime A, three cyclic sweeps reduced target MSE by 0.0200320 relative to one greedy pass on average. Joint ridge had still lower mean MSE. Compare solve counts and cost before attributing a gain to order.

On the [Mamba-370M panel](04_weight_decoding/E_empirical_large_experiments/cross_paradigm_ssm_transformer_and_recursion/results/heldout.md), one joint solve reached 0.399634 nats of forward KL against 1.248742 for three active generations. Equal fitted rank and branch count left extra candidate screening in the active arm. Iteration alone gave no improvement here.

**Links** [Compatibility matrix](04_weight_decoding/C_controlled_small_experiments/schedule_and_chunking_matrix/results/compatibility_matrix.json), [scored comparison](04_weight_decoding/C_controlled_small_experiments/schedule_and_chunking_matrix/stage2_scorer/results/heldout.md)

### O3D. Variable projection and ridge-SVD

**Parents** O2C, O2F

**Canonical name** Golub-Pereyra Variable Projection (VarPro) and Closed-Form Ridge-SVD Refiners

**Avoid** exact nonlinear solve, optimal truncated predictor

**Bridge** When a receiver is linear in some weights, solving for those weights first leaves a smaller problem for the decoder.

VarPro eliminates a linear subproblem conditional on nonlinear parameters. The ridge refiner fits a regularized operator to the current residual, factors it by truncated SVD and tests the nonlinear step. Truncation controls operator error. Uneven probe covariance can change which rank-limited predictor minimizes prediction error. In the recurrent study, both depth-two ridge variants beat 128-step AdamW on mean forward KL in all three regimes. One-step ridge scored best in each.

**Links** [Ridge implementation](04_weight_decoding/weight-decoding/src/weight_decoding/ridge_refiner.py), [recurrent study](04_weight_decoding/D_reproduced_medium_experiments/recurrent_parameter_generation/results/heldout.md)

### O3E. Disagreement and spectrum

**Parents** O2A, O2D

**Canonical name** Active Disagreement Trees and Spectral Concentration versus Numerical Rank

**Avoid** rank equals information, disagreement certificate

**Bridge** When several candidate models fit the same readings, ask a question on which their predictions differ.

Branch on the answer and repeat with the remaining candidates. A committee can share a blind spot. Compare the tree against random queries at the same budget. Numerical rank counts singular values above a stated threshold, while concentration measures how much squared magnitude lies in the leading directions. A high-rank panel can still spend nearly all its energy on one direction.

**Links** [Disagreement selection](03_behavioral_algebra/behavioral-algebra/src/behavioral_algebra/targets.py), [probe saturation](02_behavioral_fingerprinting/E_empirical_large_experiments/probe_saturation/README.md)

### O3F. Specialists and secants

**Parents** O2A, O2E

**Canonical name** Subspace Pareto Super-Subjects and Curvature-Clamped Secant Extrapolation

**Avoid** guaranteed Pareto gain, automatic scaling law

**Bridge** Aligned fingerprints let us copy a specialist's strongest answers or continue a trend observed across several models.

For each domain choose a competent specialist on validation data, then measure regret against that specialist as well as aggregate loss. A lower sum can hide regressions. For a secant `B + (gamma - 1)(B - A)`, use a third validation snapshot to limit extrapolation when the path bends. Compare against temperature scaling to isolate confidence changes.

The [7B forecast](03_behavioral_algebra/E_empirical_large_experiments/label_free_lcb_and_post_emergence_flow/results/heldout.md) tests this assumption. Uncalibrated linear logit secant flow reached 0.01771911 nats of KL. Even the [damped step](03_behavioral_algebra/behavioral-algebra/src/behavioral_algebra/post_emergence_flow.py) scored 0.00442221 against 0.00361940 for unchanged 3B. Contrast B missed by 0.000802814 nats on the improvement scale.

The [five-domain forecast](04_weight_decoding/E_empirical_large_experiments/orthogonal_1b_8b_bridge_gate/results/heldout_summary.json) shows why abstention needs a separate interpretation. Stage 1 selected 0.0 damping and enabled 0/8 clusters. The forecast then equaled temperature-scaled 3B, so it could never beat the better of that control and unchanged 3B. Unchanged 3B tracked `Qwen/Qwen2.5-7B` at `d149729398750b98c0af14eb82c78cfe92750796` more closely. Gate C failed at -0.035187 nats of KL improvement (adjusted [-0.065322, -0.004647]). Descriptive NLL improvement was -0.053146 nats. This leaves active extrapolation untested.

**Links** [Conditional bounds](03_behavioral_algebra/B_theory/BehavioralAlgebra/SuperSubjectAndSecant.lean), [specialist results](03_behavioral_algebra/C_controlled_small_experiments/specialist_pareto_and_secant/results/heldout.md)

### O3G. Soft Tikhonov projection

**Parents** O2E, O2F

**Canonical name** Soft-Tikhonov Covariance-Valley Projection

**Avoid** hard nulling, guaranteed preservation

**Bridge** A base model's answers tell an editor what should survive while it moves toward a new target.

For anchor states `H`, set `C = H^T H / n` and right-multiply a read matrix by `(I + lambda C)^(-1)`. Positive damping shrinks directions with large anchor energy most and leaves null directions unchanged. Check actual collateral drift on separate inputs.

**Links** [Projection](04_weight_decoding/weight-decoding/src/weight_decoding/stability.py), [damped edits](04_weight_decoding/weight-decoding/src/weight_editing/context_damped_multiblock.py)

### O3H. Probe-Rank Co-Scaling

**Parents** O2A, O2F

**Canonical name** Probe-Rank Co-Scaling

**Avoid** universal allocation law, rank equals probe count

**Bridge** With a fixed budget, a decoder can spend more on questions or on directions in which its answer can change.

At fixed width and channel, compare feasible pairs at cost `|P| x R` by setting the panel size to the integer part of budget divided by rank. This proxy differs from the teacher study's measured design in modeled FLOPs. There, (77, 64) beat the mean of (53, 110) and (101, 18) by 0.015514 MSE. In the separate 72M forecast, pooled R² was 0.707342 while all three within-channel R² values were negative. The evidence supports a local tradeoff only.

**Links** [Cost and allocation](04_weight_decoding/C_controlled_small_experiments/coscaling_and_symmetry_stress_matrix/analysis.py), [teacher contrasts](04_weight_decoding/C_controlled_small_experiments/coscaling_and_symmetry_stress_matrix/results/heldout.md), [forecast law](04_weight_decoding/E_empirical_large_experiments/zero_base_probe_scaling_law/law.py), [72M results](04_weight_decoding/E_empirical_large_experiments/zero_base_probe_scaling_law/results/heldout.md)

### O3I. Shared UTF-8 Lexical CLR

**Parents** O2A, O2E

**Canonical name** Shared UTF-8 Lexical Centered Log-Ratio (CLR)

**Avoid** shared token IDs, tokenizer-independent probabilities

**Bridge** Two models may assign different numbers to the same word, so compare the strings they actually emit.

At a fixed boundary, intersect exact decoded UTF-8 strings. Subtract the mean logit over the intersection from each selected logit. This removes a common offset and discards total probability outside that set. At rank 8 the receiver gained 12/256 answers over the four-choice edit, with a paired 95% interval of [-0.0078125, 0.09765625]. On validation, both the lexical and shuffled edits preserved every base choice. This fixed subspace gave no clear evidence of new skills.

**Links** [Lexical coordinates](04_weight_decoding/E_empirical_large_experiments/orthogonal_1b_8b_bridge_gate/observables.py), [rank-eight comparison](02_behavioral_fingerprinting/E_empirical_large_experiments/cross_tokenizer_dense_observables/results/heldout.md)

The [fixed-string comparison](02_behavioral_fingerprinting/C_controlled_small_experiments/tokenizer_quantization_invariance_and_scale_meter/results/heldout_report.md) reached zero split discrepancy because centering removes the common denominator. FP16 and int8 retrieved every parent but exceeded the 5% distance threshold on Pythia-410M. See [precision](02_behavioral_fingerprinting/behavioral-fingerprinting/src/behavioral_fingerprinting/precision.py) and [precision ablations](02_behavioral_fingerprinting/behavioral-fingerprinting/configs/precision.json).

### O3J. Inference-Time Prompt-Cluster LCB Routing

**Parents** O2A, O2E

**Canonical name** Inference-Time Prompt-Cluster Lower Confidence Bound (LCB) Routing

**Avoid** label-free training, oracle task routing

**Bridge** A new prompt can resemble questions on which a specialist reliably beat the usual choice.

Fit clusters and estimate paired gains on labeled development examples. Let a challenger replace the fallback only when its lower bound clears zero. At inference the prompt supplies the cluster without a domain label. The router gained 6.4 percentage points (213/250 versus 197/250). Earlier Python and SQL questions recur, limiting the claim to this panel.

In the [five-domain bridge](04_weight_decoding/E_empirical_large_experiments/orthogonal_1b_8b_bridge_gate/results/heldout_report.md), 450 labeled screen and probe examples informed routing. Validation selected the pool (+3.47 percentage points against Coder 7B). Only inference was label-free. Routing gained seven held-out answers over Qwen2.5-Coder-7B-Instruct (48.80% vs 46.93%). Math rose from 32.00% to 37.33% and clinical from 26.67% to 30.67%. Python (44.00%), SQL (81.33%) and logic (50.67%) tied. Gate A failed because the adjusted interval for +1.87 points spanned zero [-1.93, +3.78].

**Links** [Router](03_behavioral_algebra/behavioral-algebra/src/behavioral_algebra/lcb_routing.py), [paired decisions](03_behavioral_algebra/E_empirical_large_experiments/label_free_lcb_and_post_emergence_flow/results/heldout.md)

In the [pollution experiment](03_behavioral_algebra/D_reproduced_medium_experiments/non_diluting_pareto_consensus_under_wild_pollution/results/heldout_report.md), label-free quarantine and clone grouping preceded a labeled five-fold fit. Every prompt-only route fell back to a vertex. Specialist selection gained 35.972 pp without an interior mixture. See [pareto](03_behavioral_algebra/behavioral-algebra/src/behavioral_algebra/pareto.py), [atlas](03_behavioral_algebra/behavioral-algebra/src/behavioral_algebra/atlas.py) and [consensus ablations](03_behavioral_algebra/behavioral-algebra/configs/consensus.json).

### O3K. Observable load

**Parents** O2A, O2B

**Bridge** If two networks answer identically, which kinds of crowding can their answers reveal?

Estimate log2(M/d) for M planted features in width d. Pair each teacher with an output-preserving twin and measure prediction drift separately from error. The [combined estimate](02_behavioral_fingerprinting/C_controlled_small_experiments/behavioral_superposition_load_meter/results/heldout_summary.json) won 30/40 error comparisons, yet the Jacobian alone had lower mean error at every load. An output-only meter cannot detect redundant units that leave every answer unchanged.

Normalize the effective rank of the probe Jacobian by min(|P|, |C|). A width-256 planted fit reached R^2 = 0.9962 with zero twin drift. Real load remains unobserved.

### O3L. Trajectory transfer

**Parents** O2A, O2E

**Bridge** A model can learn how a familiar training run changes and still miss the next checkpoint of another family.

Forecast late answers from early and middle answers. Compare against leaving the midpoint unchanged. Separately estimate a seed mean and compare with one raw seed. The Transformer-trained predictor failed to improve on unchanged midpoints or raw single seeds on these 36 Mamba trajectories. The [family bootstrap](03_behavioral_algebra/E_empirical_large_experiments/cross_architecture_manifold_transfer/inference.py) conditions on the donor bank. Architecture alone cannot explain the result from this design.

### O3M. Conditional generation and readout polish

**Parents** O2A, O2F

**Bridge** Does a decoder know whose answers to imitate before its final readout sees the target?

A shared prior supplies common weights. A fingerprint modulates the trunk and disjoint fit probes adjust the readout. [Polish](04_weight_decoding/C_controlled_small_experiments/hypernet_prior_plus_analytic_readout_polish/results/heldout_report.md) improved all 32 controlled teachers. To measure the trunk's contribution, keep the polish target fixed while removing or shuffling modulation.

### What does a successful match establish?

[Seven held-out comparisons](tooling/prescale_readiness/EXPERIMENTS.md#comparisons-and-open-validation)
separate four questions that can give different answers on the same panel.

- **Is the correspondence unique?** A zero assignment gap leaves equally good permutations. Multimodal recall reached 41.04% despite ties. A positive gap certifies a unique optimum, yet only 1/6 teachers per Meta-KL target strictly preferred their own match.
- **Does another pass help?** The wire decoder identified 16/16 donors per panel. Four sequential sweeps minimized KL throughout, while paired superiority and tree search each passed 0/4. A tree can improve repetition without changing any choice, as in the 8/32 streaming comparison.
- **What remains invariant?** For an edit of norm at most `eps_zero`, return the original parameters before fitting. Otherwise polish inside the QR frame before inverse transport. Small drift on orthogonal twins leaves general basis changes untested. Chart calibration fits whitening and quantiles separately on calibration rows. It cannot certify a quantized parent or break a genuine tie.
- **Which outcome changed?** Two 3B readout comparisons improved reversal of supplied errors, yet no paired or final-answer comparison passed. Min-K% detected planted exposure on this panel. Actual training membership remains unknown, and screened routing stayed at 44/128 from 300 to 1,000 repositories.

The [flow study](04_weight_decoding/D_reproduced_medium_experiments/behavioral_flow_matching_and_tree_transport/results/heldout_audit_supplement.md) shows why agreement alone can mislead. On attention compilation the closed tree matched 242/256 choices, ahead of four S1 sweeps (229) and best of four (230), but behind the open tree (245). The paired lower bound was -12. Across all five settings the closed tree failed retention and exact assignment recovery, so 0/5 joint gates passed. Returning the original weights at `Delta_z == 0` is a separate property, checked directly in FP32 and FP64.

## Order 4. Formal hypotheses, gauge edge cases and implementation mechanics

In the [anchor comparison](04_weight_decoding/D_reproduced_medium_experiments/procrustes_gauge_pinning_and_teacher_scaling_law/results/heldout_report.md), Mode A and polished teacher 0 both matched 64/64 globally despite 21 versus 2 strict row wins. At 512 teachers [procrustes](04_weight_decoding/weight-decoding/src/weight_decoding/procrustes.py) weight regression missed Unpinned KL.

### O4A. Compact fibers and gauges

**Parents** O3A, O3B

**Canonical name** Compact Quotient Fibers versus Non-Compact Gauge Orbits

**Avoid** all symmetries are compact, arbitrary head swaps

**Bridge** Before choosing weights continuously, check whether equivalent implementations can run off to infinity.

A continuous observation on a compact task quotient into a metric space has compact fibers. In raw LoRA coordinates `BA = (BG)(G^(-1)A)` for invertible `G` in `GL_r`, so even scalar rescaling can give unbounded factors. Check normalization scale-shift claims against epsilon and affine compensation. Grouped-query key-value permutations require matching query groups and output wiring. Those permutations form a finite symmetry.

**Links** [Compact families](01_foundations/B_theory/ClassicalGeometry/CompactFamily.lean), [LoRA coordinates](04_weight_decoding/weight-decoding/src/weight_decoding/lora_shared_chart.py), [attention construction](01_foundations/B_theory/ClassicalGeometry/AttentionSynthesis.lean)

### O4B. Odd tanh and CanonicalRoot

**Parents** O3B, O3C

**Canonical name** Odd-tanh Sign-Canonicalized Weight-Atom Encodings and CanonicalRoot

**Avoid** unique gauge, arbitrary sign invariance

**Bridge** A history encoder should give the same summary when a change of coordinates leaves a block's computation unchanged.

Because `tanh(-x) = -tanh(x)`, flipping both read and write signs preserves the atom. Use the largest absolute coordinate to fix their joint sign before pooling and test paired flips and rank permutations. The separate `CanonicalRoot` decoder shares nested filters and combines rank-one operators. Shared coordinates alone do not establish uniqueness.

**Links** [Atom encoder](04_weight_decoding/weight-decoding/src/weight_decoding/atoms.py), [paired sign test](04_weight_decoding/weight-decoding/tests/test_stream.py), [decoder modules](04_weight_decoding/weight-decoding/src/weight_decoding/)

### O4C. Probe step gate (alpha_k*)

**Parents** O3C, O3D

**Canonical name** Probe-Monotone 1D Line-Search Step Gate

**Avoid** global line minimum, guaranteed test improvement

**Bridge** After proposing a block, compare several step sizes with leaving the current model alone.

Choose `alpha_k*` by approximate search over nonnegative scales, including zero. Require a strict improvement in the deterministic fixed-panel loss plus a nonnegative quadratic step penalty. A tie keeps zero. For `k > K_train` the gate can still protect that probe loss, while error on unseen inputs can grow. Report both curves.

**Links** [Step gate](04_weight_decoding/weight-decoding/src/weight_decoding/ridge_refiner.py), [gate tests](04_weight_decoding/weight-decoding/tests/test_ridge_refiner.py), [exact scalar lemma](04_weight_decoding/B_theory/BehavioralRefinement/GreedyResolution.lean)

### O4D. Three-tensor checkpoint state

**Parents** O3B, O3C

**Canonical name** Pure 3-Tensor Markov Checkpoint State

**Avoid** constant total training memory, hidden mutable history

**Bridge** A decoder can replay a block if it saved the fit states, probe states and weight summary that the step used.

With fixed parameters, inputs and step index, advance `(h_fit, h_probe, w_state)` without mutating history. Recompute one block during backpropagation and compare losses and gradients with an uncheckpointed run. The `O(1)`-block claim covers temporary replay work. Saved boundary tensors still accumulate with depth.

**Links** [Checkpoint step](04_weight_decoding/weight-decoding/src/weight_decoding/stream.py), [gradient parity tests](04_weight_decoding/weight-decoding/tests/test_recurrent.py)

### O4E. Target versus realization

**Parents** O3A, O3E, O3F

**Canonical name** Compiled Target Quality versus Realized Weight Quality and Competence Gating

**Avoid** target gain equals model gain, full-vocabulary chance

**Bridge** Check whether the specialists give useful answers before asking how closely a standalone model can copy them.

Screen each home specialist on independent data against Base and, where applicable, uniform chance over its valid alphabet of size `m` with loss `log(m)`. Apply the prespecified margins. Compare compiled `y*` with the reference to diagnose target quality and observation limits (`E_obs`). Compare the final `f^(K)` with that target on the same evaluation rows to diagnose realization losses including `E_sel`. These gaps need not isolate a single theoretical term.

In the [blinded orbit study](03_behavioral_algebra/E_empirical_large_experiments/compact_anchor_and_verifier_purification/results/heldout.md), pre-emergent self-clamping with a verifier gained one answer in 256. The lower bound was zero despite a 1.004766 perplexity ratio. This N=1 self-training comparison missed its rule. Four phrasings of a question still form one sampling unit.

In [standalone cross-tokenizer compilation](04_weight_decoding/E_empirical_large_experiments/orthogonal_1b_8b_bridge_gate/results/heldout_report.md), the routed target scored 48.80%. The fixed-backbone rank-32 linear MLP edits yielded 22.93% on SmolLM2-1.7B-Instruct, one more answer than unchanged (22.67%). Gate B failed against TinyLlama-1.1B at 28.80% (-5.87 percentage points, adjusted [-13.79, -1.89]). Calibration and general perplexity ratios (0.9995x and 1.0056x) tested feasibility under a 1.01x cap. General prose helped select the step. Technical perplexity (1.0013x) was descriptive. Preserving prose likelihood did not establish transfer to fresh families.

**Links** [Competence gates](03_behavioral_algebra/behavioral-algebra/src/behavioral_algebra/targets.py), [realization metrics](03_behavioral_algebra/behavioral-algebra/src/behavioral_algebra/diagnostics.py), [query study](04_weight_decoding/C_controlled_small_experiments/query_pool_decoupling/README.md)

### O4F. Strict full-replay LOEO

**Parents** O3A, O3G

**Canonical name** Strict Full-Replay Leave-One-Edit-Out (LOEO) and Subject-Prefix Token Averaging

**Avoid** subtract-one attribution, batch flip as causal credit

**Bridge** When edits share a fitted update, removing one request can change what the others do.

For each retained edit, average its subject-token keys across the chosen prefixes. To omit an edit, remove all its contexts before fitting, rebuild the update from the same base and score every original row. Count a necessary flip only when the full batch flips that row and the omission loses it. Report interference on the other rows separately.

**Links** [Context averaging](04_weight_decoding/weight-decoding/src/weight_editing/context_damped_multiblock.py), [omission evaluator](04_weight_decoding/weight-decoding/src/weight_editing/loeo_attribution.py), [routing study](04_weight_decoding/C_controlled_small_experiments/causal_subject_routing_v3/README.md)

### O4G. Streaming inducing-point compilation

**Parents** O3D, O3H

**Canonical name** Streaming Inducing-Point Compilation

**Avoid** constant total memory, free probes

**Bridge** Keep the running sums needed for a fit and discard each batch of probe activations after it contributes.

For fixed inducing queries, update a running maximum, softmax denominator and weighted numerator per query. Rescale earlier sums whenever the maximum increases. With fixed width, rank, batch and inducing count, working memory is O(1) in the number of branches. Backward replay still reads batches again. A separate normal-equation stream measured the same peak allocation for 256 and 65,536 branches. The two algorithms retain different statistics.

**Links** [Inducing attention](04_weight_decoding/weight-decoding/src/weight_decoding/inducing_attention.py), [normal equations](02_behavioral_fingerprinting/behavioral-fingerprinting/src/behavioral_fingerprinting/streaming_accumulator.py), [allocation measurements](02_behavioral_fingerprinting/E_empirical_large_experiments/cross_tokenizer_dense_observables/stream.json)

### O4H. Content-Normalized Continuation Readouts

**Parents** O3E, O3I

**Canonical name** Content-Normalized Continuation Readouts

**Avoid** option letter as content, prior-free competence

**Bridge** A model that always favors the letter B can still assign different probabilities to the full answers.

Score each complete continuation by log probability per UTF-8 byte. Subtract a development-selected multiple of the same score after the null prefix `Answer:`, then center over options. Removing letter-only labels eliminates that source of option-prior collapse. Native token paths, content priors and task difficulty remain. Check option counts and accuracy separately on fresh families.

**0 / 3 bridge gates passed.** The [paired replay](04_weight_decoding/E_empirical_large_experiments/orthogonal_1b_8b_bridge_gate/paired.py) treats 375 new items as 10 reserved families, two per domain. It reselects each best comparator after resampling whole families. The 10,000 draws (seed 513071, 0.025/3 per tail) cover 243 multiplicity patterns. More draws cannot supply more independent families.

The [recovery receipt](04_weight_decoding/E_empirical_large_experiments/orthogonal_1b_8b_bridge_gate/results/heldout_recovery_receipt.json) records a Sandbox `Volume.commit()` abort before any held-out access (0 items loaded, 0 base-7B cache entries). The second attempt used a [mounted function](04_weight_decoding/E_empirical_large_experiments/bridge_stage2_function_runner/).

**Links** [Letter audit](04_weight_decoding/E_empirical_large_experiments/orthogonal_1b_8b_bridge_gate/results/open_split_competence_audit.md), [continuation scoring](04_weight_decoding/E_empirical_large_experiments/orthogonal_1b_8b_bridge_gate/content.py), [validation](04_weight_decoding/E_empirical_large_experiments/orthogonal_1b_8b_bridge_gate/results/validation.md)

### O4I. Conditional Appended Circuit Growth

**Parents** O3C, O3J

**Canonical name** Conditional Appended Circuit Growth

**Avoid** guaranteed isolation, equal rank means equal storage

**Bridge** A receiver can activate an extra block only on inputs that resemble its training cases.

Compare a routed update with a fixed update at equal nominal rank and again at equal stored floats. Eight appended blocks gained 4.30 percentage points on SmolLM2-360M (59/256 against 48/256 for either fixed head). Both rates fell below 25% uniform guessing. The router stayed off on 64 calibration passages but fired on 31/32 technical passages. A calibration perplexity cap alone cannot certify isolation.

**Links** [Circuit implementation](04_weight_decoding/E_empirical_large_experiments/routed_block_growth_and_subspace_beam/circuits.py), [matched controls](04_weight_decoding/E_empirical_large_experiments/routed_block_growth_and_subspace_beam/results/heldout.md), [coupled solve](04_weight_decoding/weight-decoding/src/weight_decoding/coupled_varpro.py)

The [projected 1.7B update](04_weight_decoding/E_empirical_large_experiments/trust_region_repacking_and_superposition_net2wider_1b_3b/results/heldout_report.md) moved from 408 to 533 correct choices out of 960. Forced problem repetition rose from 48.33% to 60.17%. All three contrasts failed. See [repacking](04_weight_decoding/weight-decoding/src/weight_decoding/repacking.py) and [repacking ablations](04_weight_decoding/weight-decoding/configs/repacking.json).

### O4J. Assignment and polish controls

**Parents** O3D, O3M

**Bridge** A lower average loss can hide a generator that gives several teachers the same favorite student.

Form a teacher-by-student KL matrix on held-out inputs. Compare each row's minimum with the minimum-cost one-to-one assignment. The [chunked comparison](04_weight_decoding/D_reproduced_medium_experiments/unstarved_chunked_hypernetwork_bakeoff/results/heldout_report.md) matched 16/16 under a familiar-base design. In [dense synthesis](04_weight_decoding/E_empirical_large_experiments/clean_slate_dense_transformer_synthesis/results/heldout_summary.json), all five rows favored Math. Constrained matching recovered 2/5 (p = 31/120). With true polish the shared prior beat the full hybrid. A small binary KL reduction cannot establish identity or fluency.

### O4K. Matched families and two-hop scoring

**Parents** O3J, O3L

**Bridge** The last answer can be right even when the first prediction was wrong.

For a composite, use the predicted branch to select the next question and the template to select the donor. Count final hits and joint hits separately. Resample families sharing first-hop primitives together and reselect the strongest comparator per draw. In the [expansion panel](04_weight_decoding/E_empirical_large_experiments/elastic_dense_expansion_and_repacking_1b_8b/results/heldout_report.md), handoff got 266 final and 238 joint hits out of 600. Shuffling got 267 and 236. Neither matched-family test supported an advantage for widening or routing.

### O4L. Probe-observability gauge section

**Parents** O3I, O3M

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

[The experiment catalog](tooling/prescale_readiness/EXPERIMENTS.md) connects these tests to [behavioral-fingerprinting 0.7.0](02_behavioral_fingerprinting/behavioral-fingerprinting/CHANGELOG.md), [behavioral-algebra 0.5.0](03_behavioral_algebra/behavioral-algebra/CHANGELOG.md) and [weight-decoding 0.9.0](04_weight_decoding/weight-decoding/CHANGELOG.md).
