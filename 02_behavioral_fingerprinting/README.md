# Behavioral fingerprinting

Which questions tell two models apart? A fingerprint records answers on a fixed panel. Its value depends on what those answers predict about other questions and other model families.

The [Python package](behavioral-fingerprinting/README.md) (1.0.0) selects nested LogDet panels, estimates SiLU gate scales and streams response statistics. [Behavioral algebra](../03_behavioral_algebra/README.md) combines readings in shared coordinates. [Weight decoding](../04_weight_decoding/README.md) tests whether a model can realize the requested behavior.

## [behavioral-fingerprinting 1.0.0](behavioral-fingerprinting/src/behavioral_fingerprinting/omnimodal_bridge_panel.py)

How many of 160,000 pinned Hugging Face repositories support a direct
comparison? [Study 46](../tooling/prescale_readiness/EXPERIMENTS.md#study-46-do-paired-views-predict-another-chart)
measured 158 checkpoints. The six charts include 73,235 causal text models,
40,917 bidirectional encoders, 18,858 vision or diffusion models, 14,694
audio or speech models, 11,554 vision-language models and 742 state-space
or recurrent models. The [split](E_empirical_large_experiments/full_hub_160k_behavioral_and_superposition_atlas/manifest.json)
kept 115,060 fit, 22,390 validation and 22,550 held-out repositories
separate by recorded lineage. No known parent or weight alias crossed sets.

The panel selected 256 paired probes on fit data. Ten held-out checkpoints
supplied 28 directed comparisons. The [screen](E_empirical_large_experiments/full_hub_160k_behavioral_and_superposition_atlas/clean_donors_manifest.json)
combined Min-K%, syntax-tree (AST), token and ancestry checks. Missing
evidence counted as ineligible. It cannot establish contamination.

[Study 49](../tooling/prescale_readiness/EXPERIMENTS.md#study-49-does-response-prediction-cross-modalities) tested how much a fingerprint predicts.
Direct OBS-SVD retrieval reached R² = 0.9584 on alternating probe
responses for 24 held-out receivers. Predicting another modality from
the source alone gave negative R² for all seven methods.

## [behavioral-fingerprinting 0.9.1](behavioral-fingerprinting/src/behavioral_fingerprinting/tikhonov_rosetta.py)

Fit ZCA whitening on bridge rows, remove dominant directions and check whether the best chart assignment is unique. Add [atlas search and sizing](behavioral-fingerprinting/src/behavioral_fingerprinting/wild_10k_atlas_cartographer.py).

Of 5,000 reserved uploads in the [10,000-entry atlas](E_empirical_large_experiments/wild_hub_10k_atlas_and_isotropic_rosetta/heldout/heldout_summary.json), 559 yielded fingerprints. The screen caught all 559 planted exposures. Across 13 benchmarks, 6,516/7,267 donor-benchmark pairs passed Min-K% (89.67%). Active Rosetta retrieved 244/576 directed matches in the top five (42.36%). These are separate tests of exposure and retrieval.

On [96 new interventions](D_reproduced_medium_experiments/tikhonov_shrinkage_rosetta_and_per_benchmark_harvester/heldout/heldout_summary.json), Tikhonov shrinkage retrieved 213/576 matches (36.98%). Isotropic whitening found 174 (30.21%) and active differences found 257 (44.62%). Shrinkage recovered 39 more matches than whitening and 44 fewer than active differences.

See the [42-study catalog](../tooling/prescale_readiness/EXPERIMENTS.md#atlas-and-compiler-results) for the two panels and their limitations.

## [behavioral-fingerprinting 0.8.0](behavioral-fingerprinting/src/behavioral_fingerprinting/chart_calibration.py)

Fit a separate regularized whitening transform and empirical mid-quantiles per chart using calibration rows only. Exclude NF4 as a parent surrogate. Only FP16 and int8 with unique retrieval and drift below 5% qualify. See the [ablation settings](behavioral-fingerprinting/configs/chart_calibration.json).

[Multimodal confirmation](D_reproduced_medium_experiments/multimodal_rosetta_stone_and_relational_atlas/results/heldout_summary.json) passed 0/3. Active differences reached 41.04% Recall@5 and 81.25% alignment, but ties defeated uniqueness. Random differences left lower counts of -12 and -11. The wider text encoder had lower rank. Calibration is a new option for fresh data. The frozen comparison did not test it.

## Confirmed mechanisms, falsified hypotheses and exact boundary conditions

| Confirmed mechanism | Falsified hypothesis | Exact boundary conditions |
|---|---|---|
| [Study 46](E_empirical_large_experiments/full_hub_160k_behavioral_and_superposition_atlas/heldout.json) found lower coordinate MSE with correct pairing than with shuffled partners. | Two shared coordinates would predict a new view reliably. | R² = -44.66 across 28 dependent pairs. Only 158 of 160,000 rows were direct observations. |
| Suite screening yielded 48 fit donors from 20 lineages. | The same pool would qualify across suites. | 777 positive cells in 2,400,000 decisions (160,000 x 15). [Study 47](../tooling/prescale_readiness/EXPERIMENTS.md#study-47-do-eligible-donors-improve-the-receiver) retained two donors from one lineage for ten suites. |
| [Healing and centered scores](C_controlled_small_experiments/tokenizer_quantization_invariance_and_scale_meter/results/heldout_report.md) remove the fixed-string split discrepancy. | Stable segmentation alone would ensure precision invariance. | FP16 and int8 retrieved 4/4 but missed 5% drift on Pythia-410M (6.04% and 5.92%). NF4 retrieved 3/4 with 0/4 below 5%. |
| Normalized probe rank predicts planted load (R^2 = 0.9962, zero gauge drift). | A warm timing or a planted fit would validate real load. | 40 width-256 teachers. Four real checkpoints ran below 50 ms warm on L40S, without load labels. |

Version 0.7.0 provides [precision](behavioral-fingerprinting/src/behavioral_fingerprinting/precision.py) and [precision ablations](behavioral-fingerprinting/configs/precision.json). The gauge assumptions matter when comparing probe responses.

The [35 public Lean theorems on gauge and block geometry](../04_weight_decoding/B_theory) use exact arithmetic. For the [probe section](../04_weight_decoding/B_theory/WeightDecoding/ProbeSection.lean), supply a positive-diagonal QR of the **square**, covariant probe cross-matrix. A one-dimensional identity embedding, unit probe and unit observation give cross-matrix 1 at depth zero, so the hypotheses have an instance. This establishes neither rank for a particular panel nor numerical stability. The global orthogonal frame leaves the readout unchanged. Rounding and tying the readout to the embedding require separate checks.

## Evidence

- **Controlled probes.** The [output permutation check](C_controlled_small_experiments/output_permutation.py) tests whether reordering output coordinates changes a concept fingerprint. Invariance to that permutation alone says little about transfer.
- **Reproduction.** [ProbeX](D_reproduced_medium_experiments/probex/) and its [cross-precision confirmation](E_empirical_large_experiments/cross_precision.py) measured cross-architecture membership prediction on Model-J. FP32 macro ROC-AUC reached 0.9311 and 0.9099 in the two directions. Quantizing ResNet-101 to NF4 erased much of the advantage.
- **Across families.** The [atlas](E_empirical_large_experiments/yoneda_atlas/) lost to model size on pooled error. In the [200-model panel](E_empirical_large_experiments/probe_saturation/), slow rank growth did not establish accuracy saturation. [Development](E_empirical_large_experiments/probe_hillclimb%5Fv2/) and [reserved-family results](E_empirical_large_experiments/probe_multichannel_joint%5Fv2/) separate predictable answer contrasts from poorly predicted correctness.
- **Open text.** [open_texts.json](behavioral-fingerprinting/src/behavioral_fingerprinting/open_texts.json) supplies 96 observation passages and 32 targets across seven math domains and programming. [Relative loss prediction](E_empirical_large_experiments/probe_relative_normalization_v3/) reused four reserved families. The [completion record](E_empirical_large_experiments/fixtures/multichannel_200_manifest.json) binds the original `complete_2b.json` digest `2f55793135c02bbf8f46819cd6ca8308304314c7016f562fc7b247a5c6accf14`.
- **Across tokenizers.** At rank 8, [shared lexical readings](E_empirical_large_experiments/cross_tokenizer_dense_observables/results/heldout.md) scored 151/256 against 139/256 for four-choice byte loss. The 95% interval for the gain was [-0.78125, 9.765625] percentage points. Transfer remains inconclusive. [Prefix-tree streaming](behavioral-fingerprinting/src/behavioral_fingerprinting/prefix_tree_probes.py) with [fixed-size accumulators](behavioral-fingerprinting/src/behavioral_fingerprinting/streaming_accumulator.py) uses O(1) working storage in branch count at fixed dimensions. [Measured allocation](E_empirical_large_experiments/cross_tokenizer_dense_observables/stream.json) stayed at 7073.05224609375 MiB from 256 through 65,536 branches.

## What can a probe measure?

[Active probes](C_controlled_small_experiments/active_boundary_probes_and_gauge_canonicalization/results/heldout_report.md) reduced error against both controls on all 32 teachers. Unpaired probes also recovered scale. The SiLU transformation changed behavior, so the result does not establish a need for boundary pairs.

The [load meter](C_controlled_small_experiments/behavioral_superposition_load_meter/results/heldout_report.md) beat the better baseline error on 30/40 planted teachers and resisted the tested output-preserving transformations. The Jacobian alone had higher R² (0.8869 vs 0.8400). Separation tied at AUROC 1.0. Silent redundancy remains invisible and real checkpoint capacity remains open. See [O3K](../CONCEPTS.md#o3k-observable-load).

The [experiment catalog](../tooling/prescale_readiness/EXPERIMENTS.md) gives replay coverage and checkpoint identities.
