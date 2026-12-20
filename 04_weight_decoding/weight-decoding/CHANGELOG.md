# Changelog

## 1.2.0

- Separate closed-form algebraic [orthogonal gauge recovery](src/weight_decoding/orthogonal_gauge_recovery.py) (shared-vocabulary generalized Procrustes, tied-endpoint polar bridges and two-ended boundary-zipper transport) from gradient-assisted Riemannian $O(d)$ gauge alignment via scalar-RMS tangent momentum in $\mathfrak{so}(d)$ (which evaluates Riemannian gradients on $O(d)$ during gauge recovery while taking zero post-compilation weight gradient steps). Audit rectangular Stiefel similarity $s_{\mathrm{rect}}(A, B) = \|A^T B\|_* / (\|A\|_F \|B\|_F)$ across mismatched hidden widths in both centered and uncentered frames with donor-projected energy coverage, transported operator checks $V_{\mathrm{out}}^T M_c V_{\mathrm{in}}$ and explicit `"UNVERIFIABLE"` status on missing or incomparable inputs. See [configuration](configs/orthogonal_gauge_recovery.json).
- Add closed-form [progressive block boosting](src/weight_decoding/progressive_block_boosting.py) with covariance-weighted float64 Cholesky ridge, Hungarian `linear_sum_assignment` SwiGLU neuron fusion, collision-free orthogonal rotary plane projection ([configuration](configs/progressive_block_boosting.json)), and zero-cross-term [disjoint circuit council](src/weight_decoding/disjoint_circuit_council.py) slot packing with closed-loop `DAgger` linear readout calibration ([configuration](configs/disjoint_circuit_council.json)).
- Compare closed-form Cholesky and damped alternating least-squares [nonlinear SiLU seams](src/weight_decoding/nonlinear_silu_seams.py) against linear orthogonal Procrustes seams on stage boundaries, and construct analytical half-split 2D-RoPE relative-lag shift heads ($\Delta \in \{1, 2\}$) and low-frequency 2-gram $(A, B)$ copy heads bounded by planar rotary drift $\Delta \cdot \omega_i = \Delta \cdot \theta^{-2i / d_h}$ (attenuation $\cos(\Delta \cdot \omega_{20}) \approx 0.8304$ at $i = 20, \Delta = 511, \theta = 50000$; phase drift $\approx 0.3162\text{ rad}$ at $i = 16, \Delta = 100, \theta = 100000$). See [configuration](configs/nonlinear_silu_seams.json).
- Add donor-derived [Fisher-RVQ circuit compression and re-synthesis](src/weight_decoding/fisher_rvq_circuit_coder.py) with skew-orthogonal $J \in SO(2m)$ transformation satisfying $x^T J x = 0$ identically for empirical skip-path self-token logit attenuation, half-split rotary pair permutation before two-stage residual product vector quantization, and self-contained packed bitstream round-trip accounting over multi-subspace centroid tables, packed assignment indices and per-column scale metadata. See [configuration](configs/fisher_rvq_circuit_coder.json).
- Add cross-species [SSM-to-Transformer compilation](src/weight_decoding/ssm_to_transformer_compiler.py) with `1:1` and block-grouped residual-stream layer-delta decomposition, long-horizon (`1024`-lag) half-split rotary Fourier SVD attention kernel synthesis from discrete-time state-space decay spectra and selective $C_t^T B_s$ bilinear interactions, covariance-regularized Bayesian Cholesky ridge fitting for `o_proj` and prior-anchored `down_proj`, cross-shape rectangular singular-value spectrum diagnostics with explicit `"UNVERIFIABLE"` status on missing or incompatible inputs, and optional phase-preserving soft-teacher KL calibration freezing zero rotary `q_proj` and `k_proj` bias drift. See [configuration](configs/ssm_to_transformer_compiler.json).
- Add factorized [BasisBank autoregressive hypernetwork](src/weight_decoding/basisbank_hypernetwork.py) primitives $H_\phi(z, \ell, s_{\ell-1})$ with shared low-rank lexical basis banks, overcomplete column-orthonormal spectral operator template banks modulated by a depth-recurrent LSTM controller and bilinear behavioral coordinates $z$, zero-DC-wire tomographic output-logit SVD initialization, and deterministic standalone `LlamaForCausalLM` weight emission forward-parity verification. See [configuration](configs/basisbank_hypernetwork.json).

## 1.1.0

- Route additive [product keys](src/weight_decoding/ultra_circuit_kernels.py) with a factorized momentum state and compact sink assignments before SwiGLU. Install `weight-decoding[cuda]` for Triton inference or `weight-decoding[vllm]` for the [optional registry plugin](src/weight_decoding/vllm_ultra_circuit_plugin.py). The default path uses PyTorch. See [Study 48](../../tooling/prescale_readiness/EXPERIMENTS.md#study-48-does-faster-routing-lower-decode-cost).
- Fit FP64 probe statistics in bounded expert blocks and [condition atom banks](src/weight_decoding/omnimodal_hypernetwork.py) on tagged operators. Record eligibility separately for each suite. See [Study 49](../../tooling/prescale_readiness/EXPERIMENTS.md#study-49-does-response-prediction-cross-modalities).
- [Print causal models](src/weight_decoding/from_scratch_model_printer.py) from fingerprints, compare constrained transport with unaligned averaging, and audit tensor similarity and lineage attribution. The planted tests check these mechanisms on small models. They do not establish transfer to large checkpoints. See [Study 50](../../tooling/prescale_readiness/EXPERIMENTS.md#study-50-can-a-fingerprint-produce-a-fluent-model).

## 1.0.0

- Extend damping to 0.12, 0.06 and 0.03. The [sweep configuration](configs/adaptive_sweep_controller.json) allows up to 0.15 percentage points of extra repetition below a 2% baseline. This calibration allowance is configurable and leaves final retention limits unchanged.
- Fit ridge mixtures of eligible functional donor responses in the receiver cone. Use the same fit panel for dense edits, non-uniform widening and native Qwen2 MoE circuits.
- [Study 47](../../tooling/prescale_readiness/EXPERIMENTS.md#study-47-do-eligible-donors-improve-the-receiver) paired 17 arms with same-size Stock. All five routed variants passed retention through 32B. None of eight primary comparisons confirmed a capability gain.

## 1.0.0rc4

- Select damped sweeps on disjoint calibration panels. Factor aligned SwiGLU edits and compare closed-form routing controls on live hidden states. Install `weight-decoding[circuits]` for [native Qwen2 MoE export](src/weight_decoding/circuit_of_experts.py) and [benchmark screening and durable call records](src/weight_decoding/resilient_stage2_custody.py).

## 1.0.0rc3

- Fingerprint word shingles and normalized 50-character windows across splits. Build upstream evaluation and merge commands, check stock scores and persist detached Modal call handles.

## 1.0.0rc2

- [Multiple Gauss-Seidel sweeps](src/weight_decoding/gauss_seidel_multisweep_contract.py). Add sequential block updates, [fused candidate selection](src/weight_decoding/fused_gauss_seidel_obs_compiler.py), [frozen-vocabulary compilation](src/weight_decoding/unmodified_harness_track_a_compiler.py) and [compensated block growth](src/weight_decoding/superposition_custom_blueprint_compiler.py).
- The [fused edit](../E_empirical_large_experiments/fused_gauss_seidel_obs_compiler_ablation_1b_3b/RESULTS.md) tied Base at 13/128. Lower prose perplexity and natural-stop repetition did not offset higher forced repetition. Neither pilot produced held-out scores.

## 1.0.0rc1

- Guard S0, S1, S2 and four sequential S1 sweeps with `||Delta_z|| <= eps_zero` before generation. Default to exact zero and four sweeps. Polish and calibrate in the QR frame before inverse transport. See [configuration](configs/guarded_decoder.json).
- Four sweeps had the lowest KL on 4/4 wire panels, without a tree superiority pass. The unguarded synthetic Meta-KL S1 and S2 zero edits drifted by 0.004798 and 0.012535. Streaming edits tied Base at 8/32 across 17 arms. See the [comparison records](../../tooling/prescale_readiness/EXPERIMENTS.md#comparisons-and-open-validation).
- [Held-out tree transport](../D_reproduced_medium_experiments/behavioral_flow_matching_and_tree_transport/results/heldout_audit_supplement.md) passed 0/5 joint gates after a separately authorized recovery. The closed tree beat both controls on agreement in 1/5 settings and failed retention and strict assignment identity in all five. Separate zero-edit checks passed in FP32 and FP64 with zero decoder calls.

## 0.9.0

- Add [repacking](src/weight_decoding/repacking.py) for covariance damping, calibration projection with primal and dual readouts, and symmetry-broken SwiGLU Net2Wider. The [1.7B comparison](../E_empirical_large_experiments/trust_region_repacking_and_superposition_net2wider_1b_3b/results/heldout_receipt.json) gained +13.02 pp on choices but failed all three contrasts. Forced 256-token rollouts exposed post-answer repetition. Drift across problem and prose prefixes was +5.79 to +10.11 pp for projected first-order repacking and widening.
- Add sequential [procrustes](src/weight_decoding/procrustes.py) alignment (3.69e-14 FP64 twin drift). [At 512 teachers](../D_reproduced_medium_experiments/procrustes_gauge_pinning_and_teacher_scaling_law/results/heldout_report.md), conditional KL reached 1.0801 versus 4.0348 for polished Prior. Anchor pinning failed to beat Unpinned KL even though Mode B solved 1,020/1,024.
- Add the [observability](src/weight_decoding/observability.py) Iwasawa-QR section and inverse witness, plus the [shape decoder](src/weight_decoding/shape_decoder.py) for Any-to-Any generation and transported editing. The section had 5.28e-14 FP64 drift on open validation. The [held-out panel](../D_reproduced_medium_experiments/any_architecture_probe_observability_decoder/results/heldout_report.md) passed 0/4 gates. True-target polish erased the detectable scarce conditioning gain. Neither unseen intervention established one. Native-coordinate damped polish after restoration admitted 0.0464 drift on nonzero edits. Apply polish before inverse transport. See [gauge transport ablations](configs/gauge_transport.json) and [repacking ablations](configs/repacking.json).

## 0.8.0

- Generate chunks from a learned shared prior and graph-conditioned low-rank
  updates in `weight_decoding.generation`. Evaluate assignment on independent
  logits and withhold accuracy when the best matching is ambiguous.
- Refine a frozen trunk's output map or sweep over block readouts with
  disjoint fit and acceptance probes. Support reduced-rank variable projection.
- Widen pointwise networks, add zero-write residual capacity and route
  sequences using contrastive keys calibrated against background probes.

## 0.7.0

Add online inducing attention, Fisher-to-anchor subspaces, coupled reduced-rank regression with anchor checks and centroid routing.

## 0.6.0

Unify one-shot decoding, multi-resolution residual streams and base-anchored editing. The three distributions now cover fingerprinting, behavioral algebra and weight decoding. `AutoregressiveWeightRefiner` names the dual-state refiner. Existing `weight_editing` and `behavioral_refinement` imports remain available. Install `behavioral-algebra==0.2.0` for target construction.


## 0.5.1

- Added two-sided training subspaces, a zero-initialized conditional core,
  linearized probe-logit ridge and an explicit abstention check.
- Compared these methods on [disjoint domains and mixtures of eight skills](../C_controlled_small_experiments/transformer_lora_hillclimb%5Fv2/).

## 0.5.0

- Added slot-equivariant image decoders, a differentiable probe ridge head,
  residual gate controls and a direct conditional emulator. See the
  [paired CIFAR-100 study](../E_empirical_large_experiments/from_scratch_hillclimb%5Fv2/).
- Added scaled LoRA operators, raw factor regression, a gauge witness and
  a [Pythia synthesis study](../C_controlled_small_experiments/transformer_lora_synthesis/).

## Previously unreleased

- Added decoder heads that generate complete classifiers from behavioral
  observations and layer-sharded reverse replay. The [CIFAR-100 study](../E_empirical_large_experiments/from_scratch_bakeoff/)
  reports transfer, update checks and measured memory use.

## 0.3.0

- Added a slot-equivariant behavioral encoder, channel-aligned operator decoder,
  coupled functional adjoint replay and independent window control.

## 0.2.0

- Added stratified CIFAR training probes, train-only behavioral calibration
  and conditioned full-network sampling and reconstruction.
- Added differentiable SANE unpacking, whole-classifier and classifier-head
  distillation, and optional penultimate feature capture.
- Added frozen causal language model suffix contrasts, a passive control
  with a matched forward schedule and the train-only
  `SubspaceConsistentProjector` for Text-to-LoRA. The two recipes condition
  on descriptions alone or include support examples.

## 0.1.0

First standalone packaging of existing research methods. Study revisions and results are recorded in the corresponding experiment changelogs.

## Earlier editing releases



## 0.4.0

Add development-calibrated block selection, sequential residual ridge
updates, leave-one-edit-out attribution and reciprocal anchor protection
for two specialist deltas. The multiblock configuration includes matched
controls and development grids for task arithmetic and TIES merging.

## 0.2.0

Add the Yoneda behavioral sensor, adaptive refresh policy and float64
Woodbury inverse diagnostics for sequential edits.

## 0.1.0

First standalone packaging of existing research methods. Study revisions and results are recorded in the corresponding experiment changelogs.

## 0.5.0

Add prefix-averaged editing keys, token-normalized covariance damping,
relative weight caps and residuals computed from the realized weights.
Add reciprocal soft ridge protection after TIES sign election and a
norm-matched scalar control. Include the paired follow-up configuration.

## Earlier refinement releases



## 0.2.0

- On the query-pool tasks, both trained decoders trailed the untrained
  covariance initialization in all seven larger-panel cells at depth eight.
  `ClosedLoopRidgeResidualRefiner` fits an operator directly on live states
  without the 128-unit hidden layer. The comparison did not isolate width
  as the cause. A zero-initialized network can learn additive corrections.
- Planted dual-state MSE rose from 0.045427 at depth eight to 0.050272 at
  depth 24. `fit_monotone_step_gate` rejects non-improving probe updates.
  Its guarantee applies only to the chosen probe loss.
- The specialist receiver regressed on all 16 home-domain comparisons.
  Optional anchor-weighted local solves reserve rank per subspace.
  `summarize_target_vs_weight_realization` separates the gain in the
  compiled target from the loss incurred by realizing it in weights.
- Addition and parity specialists passed a 64-way screen near chance on
  their valid answer sets. `verify_valid_alphabet_competence` checks both
  the baseline and valid-answer chance before selection.

These observations describe the frozen 0.1.1 studies. No study was rescored.

## 0.1.1

- Separate anchor context, residual scaling and position from the four feedback masks. Report active and allocated parameters.
- Generate blocks from probe and weight states while checkpointing prefix losses on disjoint fit inputs.
- Project reads on normalized states. Count retained atom updates and report both greedy comparisons.
- Compare raw and clamped secants, screen individual specialists and bind split identities to raw row hashes.

## 0.1.0

- Evaluate and supervise any prefix of a low-rank residual stream. Cache probe boundaries and recompute emitted weights during training.
- Compare four feedback masks, autonomous and depth-indexed generation, and a parallel decoder with the same parameter count.
- Regularize anchor responses and compare candidate search with deeper greedy decoding on disjoint inputs.
- Compose domain, secant, orbit, analogy and subtraction targets. Fit a validation temperature control.
- Measure probe disagreement, unobserved operator norm, prefix fidelity and perturbation sensitivity.
