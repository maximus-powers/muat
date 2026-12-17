# Experiment catalog and offline replay

From the repository root, with Python, NumPy, SciPy and CPU PyTorch available, run

```sh
python -m tooling.prescale_readiness replay --verify
```

Use `--repo-root PATH` for another plain source tree, `--json-out FILE` to
save the JSON printed to stdout, and `--require-fidelity-benchmark` to make
the optional fidelity report mandatory. The [saved report](offline_replay_summary.json)
uses repository-relative names. The command needs no Git metadata, network,
weights or private run directory. It checks input digests and study results
on each run. With `--verify` it also checks the saved report, with absolute
tolerance 1e-10 on floating-point results and exact digest agreement.
Replay covers 41 required studies and 269 historical entries. Of these,
38 include held-out results. The other three have a verified development
freeze and a [record of why confirmation stopped](#atlas-and-compiler-results).
[Seven held-out comparisons](#comparisons-and-open-validation)
extend the earlier catalog. See the
[six paired studies](#paired-studies-of-probes-growth-and-generation),
[four tests of load, transfer and synthesis](#load-transfer-and-dense-synthesis) and
[five held-out confirmations](#held-out-stage-2-results).
The public report uses descriptive selection and joint-readout keys for five historical follow-ups. The [path mapping](replay.py) preserves the original checksum inputs.
The legacy workspace reconstructs 81 files across three historical package
trees using current sources and [archived fixtures](fixtures/).

## Linux x86_64 replay verification

Both commands below exited 0 in a Git-free tree with CPython 3.12.16,
NumPy 2.4.6, SciPy 1.18.1 and PyTorch 2.16.0+cpu. With no domain packages installed,
they verified 41/41 studies and 269 historical entries. The
stdout SHA-256 for both commands was
`258b47eb7ac75723201c4920fbfe67275d1fd3937a9b5fec8c3f2274866f5615`.

The [historical package reconstruction](releases.py) restores pinned project
metadata and removes known later modules in a temporary copy. The [comparison
reader](comparisons.py) authenticates study inventories before importing
the offline verifiers. They check the package sources and configurations
bound at freeze time. A receipt records an authorization reference. Replay
cannot establish who granted it.

Use `numpy>=2.2,<2.5` for historical replay. These commands leave NumPy
CPU dispatch at its default.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NPY_DISABLE_CPU_FEATURES=""
python -m tooling.prescale_readiness replay --verify
python -m tooling.prescale_readiness.replay --verify
```

For the historical pytest suite, set
`NPY_DISABLE_CPU_FEATURES=X86_V4,AVX512_ICL,AVX512_SPR` before starting
Python. Those tests require exact equality for historical confidence bounds.

### Earlier 30-study reference

These historical hashes cover the earlier 30 studies and 269 entries with
SciPy 1.16.3, PyTorch 2.8.0+cpu and the SkylakeX OpenBLAS kernel.
For the default AVX-512 comparison, unset `NPY_DISABLE_CPU_FEATURES`.

| NumPy | SIMD dispatch | Stdout SHA-256 |
| --- | --- | --- |
| 2.4.6 | Baseline | `a2e8ef25c65b406311cf7972ca9f8dba6c7c05320cffa5bd96ae13e95a3d85f0` |
| 2.4.6 | Default AVX-512 (ICL) | `de8092bfe653e950e4a82aa7bcb65de56b297b5750f4bec847bf611d70ffb173` |
| 2.2.6 | Baseline | `0cc06093146c3cd7153624c0b13870745d3a153584034e035250b7290c419f29` |

All five new studies matched the saved report exactly. The largest historical
difference from that report was 2.01e-12, within the 1e-10 tolerance. An earlier
Linux x86_64 replay with PyTorch 2.8.0+cpu and 2.14.0+cpu recorded
`8f5413db5f53f6a8e59797bfa096cf639de36329fe70ba62e9d485082e002e68`.
Its NumPy and BLAS dispatch settings were unrecorded. The stdout digest can
vary with those settings. NumPy 2.5.x can change BLAS rounding enough to fail
the frozen design hash at [frozen_fit.py line 68](../../02_behavioral_fingerprinting/E_empirical_large_experiments/probe_relative_normalization_v3/frozen_fit.py#L68).

## Atlas and compiler results

These studies use methods now in behavioral-fingerprinting 0.9.0,
behavioral-algebra 0.7.0 and weight-decoding 1.0.0rc2. Replay restores
the original package initializers before checking source hashes. For runs
without scores it verifies the development scorer, receipts and report.
The scorer's sealed message alone cannot distinguish an unused reservation
from a spent one.

| Study | Evidence | Reservation and outcome |
| --- | --- | --- |
| [10,000-entry atlas](../../02_behavioral_fingerprinting/E_empirical_large_experiments/wild_hub_10k_atlas_and_isotropic_rosetta/results/heldout_report.md) | Open Recall@5 was 209/384 for active probes and 148/384 for uniform ZCA. Min-K% caught 398/398 planted cases with 4/398 false alarms. | The client disconnected from the ephemeral app after the claim. One claim, one lock, zero outputs. No held-out estimate. |
| [Fused Gauss-Seidel edit](../../04_weight_decoding/E_empirical_large_experiments/fused_gauss_seidel_obs_compiler_ablation_1b_3b/results/heldout_report.md) | On held-out prose, perplexity was 0.99372x Base. Repeated four-grams changed by -2.35 pp with natural EOS and +2.87 pp at forced length. | The joint gate failed. Both models got the same 13/128 immediate bare digits right. Forced repetition exceeded the +1.00 pp limit. This tests the first token only. |
| [Frozen vocabulary](../../04_weight_decoding/E_empirical_large_experiments/pareto_pilot_track_a_frozen_vocab_3b_8b_unmodified_harness/results/heldout_report.md) | On open validation the champion plus projected contrast scored 50/80 vs 51/80 at 3B and 55/80 vs 57/80 at 7B. | Permanently sealed before reservation. Zero claims, locks or outputs. |
| [Compensated block growth](../../04_weight_decoding/E_empirical_large_experiments/pareto_pilot_track_b_superposition_custom_blueprint_unmodified_harness/results/heldout_report.md) | Open accuracy was 5/24 vs 4/24 for stock 3B. The paired lower bound was -2 items. Repetition rose by 2.77 pp against stock 1.5B. | Four probe and reserved text pairs shared character 8-grams. The screen stopped the run before GPU launch. One claim, one lock, zero outputs. Overlap alone does not establish leakage. |

## Comparisons and open validation

### [Wire-conditioned decoding](../../04_weight_decoding/D_reproduced_medium_experiments/wire_conditioned_equivariant_search_decoder/results/heldout_report.md)

S1 identified the donor on 4/4 panels with 16/16 hits per panel and assignment gaps of 1.20M-1.28M. Paired superiority passed 0/4 and S2 passed 0/4. Four sequential S1 sweeps had the lowest mean KL on 4/4 panels. Teacher forcing also had lower KL than one S1 sweep throughout. The same 16 families recur across panels. Equal expansion counts and measured matrix FLOPs neither establish equal runtime nor isolate pruning.

Polishing in the QR frame before inverse transport gave maximum S1 parameter drift of 6.55651e-7 in FP32 and 1.44329e-15 in FP64 on the tested orthogonal twins only. Zero-edit drift was exactly 0.0.

### [Functional Meta-KL transfer](../../04_weight_decoding/D_reproduced_medium_experiments/functional_meta_kl_cross_species_compiler/results/heldout_report.md)

**0/3 confirmatory targets passed.** Terminal S1 and Relational S1 each matched the teacher on 16/1,152 choices. Relational S1 retained 18/18. Positive gaps made the assignments unique, yet only 1/6 models per target strictly preferred their own teacher. S2 beat both matched controls on KL in 2/18 cases, a descriptive result. A separate synthetic zero edit gave 0.0 drift for S0 and unguarded drift of 0.004798 for S1 and 0.012535 for S2.

### [Second-order streaming edits](../../04_weight_decoding/D_reproduced_medium_experiments/second_order_obs_streaming_tree_compiler/results/heldout_report.md)

**0/17 joint gates passed.** Base and all 17 eligible arms always selected digit 1 and scored 8/32. Retention passed for 8/17. On custom receiver B, Tree had a 0.993417 PPL ratio and -1.53 pp repetition drift. Best of four had 0.989912 and -6.67 pp. Repetition measures repeated four-grams during forced 256-token generation. The custom causal stream was excluded before confirmation because its open ratio of 1.007373 exceeded 1.007.

### [Multimodal relational charts](../../02_behavioral_fingerprinting/D_reproduced_medium_experiments/multimodal_rosetta_stone_and_relational_atlas/results/heldout_summary.json)

**0/3 confirmation gates passed.** Audio-image and image-text ties (`min_gap == 0`) defeated uniqueness for A and B. Active differences scored 41.04% Recall@5 and 81.25% alignment. Paired lower counts for retrieval and alignment were +142/+63 against Relative (18.23% recall) and +158/+44 against Mutual-kNN (15.31%). Against random differences (38.33%) the bounds were -12 and -11. The data do not establish a benefit from active selection.

C failed because text rank was 5.45 at width 896 versus audio and image ranks of 14.56 and 15.14 at width 768. Chart gauge drift was 1.07e-14. Denoising MSE drift was a separate 4.34e-19.

### [Frontier readout transfer](../../03_behavioral_algebra/E_empirical_large_experiments/frontier_scale_deltas_and_cot_trajectory_cones/results/heldout_stage2/summary.json)

**2/24 superiority comparisons passed.** Both concerned planted-error reversal at 3B. The count gain and paired lower bound were +35/+20 against Native and +37/+21 against Fuse. Gate B passed 0/12, the 1.5B receiver passed 0/12 and final-answer plus paired clean/error comparisons passed 0/16. Peak active VRAM reached 1.069 GB across 14 checkpoints up to 32B. The intervention changed only the answer readout on supplied traces. These measurements do not establish general self-correction.

### [Wild donor screening and scale](../../03_behavioral_algebra/E_empirical_large_experiments/wild_hub_1k_stratified_ingestion_and_decontamination/results/heldout_report.md)

The study measured 118/120 eligible reserved donors with 0 infrastructure failures. All 187 L4 LoRA swaps passed the 500 ms limit (33.3 ms median, 297.4 ms maximum). Only 232/237 probe gates ran in under 100 ms, failing the timing requirement.

Shi et al. Min-K% paired with a renamed twin detected 237/237 planted exposures with 0 false alarms. The three-signal union failed with 12/237 false alarms (5.063%). Planted exposure does not establish pretraining membership. On this fixed roster, screened routing plateaued at 44/128 from 300 through 1,000 repositories. The best screened single scored 55/128, a paired difference of -11 with a 95% interval of [-24, 3].

### [Behavioral flow and tree transport](../../04_weight_decoding/D_reproduced_medium_experiments/behavioral_flow_matching_and_tree_transport/results/heldout_audit_supplement.md)

**0/5 settings passed the joint confirmation gate.** Only attention compilation gave the closed tree more agreements than both controls. Its 242 agreements still fell short of the open tree's 245. All five paired lower bounds were nonpositive. Every closed tree exceeded the 1.010 retention limit and failed strict assignment identity.

Agreement counts are out of 256. The paired lower bound compares closed minus open tree counts. Max retention is the largest closed-tree perplexity ratio across the eight subjects.

| Setting | Open tree | Closed tree | 4x S1 | Best of four | Lower bound | Max retention | Strict identity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Edit attention | 178 | 178 | 186 | 178 | 0 | 1.012790 | Fail |
| Edit SSM | 131 | 138 | 138 | 141 | -36 | 1.030929 | Fail |
| Compile attention | 245 | 242 | 229 | 230 | -12 | 1.018317 | Fail |
| Compile SSM | 160 | 151 | 143 | 160 | -50 | 1.023709 | Fail |
| Compile hybrid | 199 | 199 | 199 | 199 | 0 | 1.051689 | Fail |

Strict identity requires exact permutation recovery with positive global and within-pair assignment gaps. Separate FP32 and FP64 checks returned the original receiver at `Delta_z == 0` with zero decoder calls. The results give no reason to replace four causal S1 sweeps with tree search. The decoder polishes in the canonical Iwasawa-QR frame before inverse transport.

Attempt 1 stopped before persistence because the assignment checker compared a tuple of block gaps with a list. The original reservation remains spent and the abort record is unchanged. Separate human authorization permitted one `stage2_recovery` evaluation on an L4 ($0.0048, `retries=0`). Replay checks the [original freeze](../../04_weight_decoding/D_reproduced_medium_experiments/behavioral_flow_matching_and_tree_transport/results/dev_freeze_manifest.json), [recovery ledger](../../04_weight_decoding/D_reproduced_medium_experiments/behavioral_flow_matching_and_tree_transport/stage2_recovery/attempt1_abort_ledger.json), four exports and both audit files. It recomputes the decisions from [paired vectors](../../04_weight_decoding/D_reproduced_medium_experiments/behavioral_flow_matching_and_tree_transport/results/heldout_paired_vectors.json).

## Study index

Each row links to the study under its pillar. C denotes a controlled test, D a reproduction and E a larger evaluation. Numbers in the version column refer to the original distribution or, where marked, the study protocol. Historical refinement and editing packages now ship with weight decoding. The [concept tree](../../CONCEPTS.md) defines the node IDs. Accuracy differences are proportions unless marked pp (percentage points). KL is forward KL in nats. PPL ratios compare against the unchanged receiver.

**Full paired** means the saved observations support resampling at the stated unit. **Task-family** enumerates changes of task mix. **Aggregate + digest** checks published totals, bindings and file identities. An external tensor digest identifies a remote artifact whose bytes are unavailable here. **Report** points to evidence outside this CLI. **Check** denotes a standalone numerical test. A development result never counts as a held-out verdict.

### 02 Behavioral fingerprinting

| Study | Version and nodes | Evidence and scope | Replay |
| --- | --- | --- | --- |
| C [Precision twins and load](../../02_behavioral_fingerprinting/C_controlled_small_experiments/tokenizer_quantization_invariance_and_scale_meter/results/heldout_report.md) | 0.6.0, O3I O3K | 40 planted teachers and four parents. Precision target failed. | Full paired |
| C [Output permutation](../../02_behavioral_fingerprinting/C_controlled_small_experiments/output_permutation.py) | 0.6.0 workspace, O2A O2B | Invariance to output reordering on synthetic logits. No transfer endpoint. | Check |
| D [ProbeX](../../02_behavioral_fingerprinting/D_reproduced_medium_experiments/probex/) and E [cross precision](../../02_behavioral_fingerprinting/E_empirical_large_experiments/cross_precision.py) | 0.1.0-0.3.0 study, O2A O3E | Model-J, 160 fresh checkpoints. FP32 ResNet-to-DINO and reverse macro ROC-AUC 0.9311 and 0.9099 vs 0.5046 and 0.4998. NF4 ResNet-to-DINO fell to 0.5099. | Report |
| E [Yoneda atlas](../../02_behavioral_fingerprinting/E_empirical_large_experiments/yoneda_atlas/) | 0.2.0, O2D O3E | 63 held-out conditions, pooled Spearman 0.0392 vs size 0.0608. Partial R² -0.1659. Family rankings did not transfer. | Report |
| E [Probe saturation](../../02_behavioral_fingerprinting/E_empirical_large_experiments/probe_saturation/) | 0.4.0, O2A O3E | At 512 observations grouped accuracy R² -0.07911 on 200 models and -0.09581 on 120 parents. Both inconclusive. | Grouped folds and spectra |
| E [Readout search](../../02_behavioral_fingerprinting/E_empirical_large_experiments/probe_hillclimb%5Fv2/) | 0.4.0, O3E O4E | Nested development R² on 12 families, accuracy -0.008392, relative loss -0.033765, item contrasts 0.866400. | Nested selection |
| E [Joint channels](../../02_behavioral_fingerprinting/E_empirical_large_experiments/probe_multichannel_joint%5Fv2/) | 0.4.0, O2A O4E | Four reserved families, full / deduplicated open-domain R² 0.998062 / 0.993868. Relative profile R² -0.993794 / -3.046382. All reserved accuracy R² negative. | Frozen readouts |
| E [Relative normalization](../../02_behavioral_fingerprinting/E_empirical_large_experiments/probe_relative_normalization_v3/) | 0.4.0, O3E O4E | Reused families. Selected R² 0.927344 / 0.860239 vs raw 0.918144 / 0.887027. No consistent advantage. | Nine readouts per cohort |
| E [Shared lexical observations](../../02_behavioral_fingerprinting/E_empirical_large_experiments/cross_tokenizer_dense_observables/results/heldout.md) | 0.5.0, O3I O4G O4H | Study 3. Rank 8, +0.046875, interval crosses zero. | Full paired, 256 items |
| C [Superposition load](../../02_behavioral_fingerprinting/C_controlled_small_experiments/behavioral_superposition_load_meter/) | 0.6.0, O3K | 2/3 passed. Lower error and drift on planted teachers, ceiling tie on separation. | 8 matched seeds |

The [confirmation guide](../../02_behavioral_fingerprinting/E_empirical_large_experiments/README.md) gives the ProbeX driver. The [original panel](../../02_behavioral_fingerprinting/E_empirical_large_experiments/probe_saturation/panel.json) gives each collection attempt's repository and 40-character revision. The [weight-free fixtures](../../02_behavioral_fingerprinting/E_empirical_large_experiments/fixtures/) retain the data needed for the historical calculations. The [open-text bank](../../02_behavioral_fingerprinting/behavioral-fingerprinting/src/behavioral_fingerprinting/open_texts.json) has SHA-256 `dc40b484de506309f66f9f3e483a105dbed9508dca41179e6184768b4be112ef`. The [completion manifest](../../02_behavioral_fingerprinting/E_empirical_large_experiments/fixtures/multichannel_200_manifest.json) records `complete_2b.json` SHA-256 `2f55793135c02bbf8f46819cd6ca8308304314c7016f562fc7b247a5c6accf14`.

### 03 Behavioral algebra

| Study | Version and nodes | Evidence and scope | Replay |
| --- | --- | --- | --- |
| D [Polluted consensus](../../03_behavioral_algebra/D_reproduced_medium_experiments/non_diluting_pareto_consensus_under_wild_pollution/results/heldout_report.md) | 0.4.0, O3J | All three synthetic gates passed. No interior mixture gain. | Full paired |
| C [Specialists and secants](../../03_behavioral_algebra/C_controlled_small_experiments/specialist_pareto_and_secant/results/heldout.md) | Refinement 0.1.1, O3F O4E | Eight-block dual regressed on 16/16 home comparisons. Raw gamma 2 KL 0.851343 vs unchanged 4L 0.183378. Four cohorts and four depth seeds. | Cohort regrets and paired depths |
| D [Weight merge controls](../../03_behavioral_algebra/D_reproduced_medium_experiments/README.md) | Refinement 0.2.0, O2E O4E | Embedded in E1. Linear 0.385417 and TIES 0.203125 vs routed 0.854167. The routed target can call several contributors. | E1 controls |
| E1 [Cross-family synthesis](../../03_behavioral_algebra/E_empirical_large_experiments/cross_family_llm_synthesis/results/heldout.md) | Refinement 0.2.0, O3C O3F O4E | All three adjusted tests missed on 192 questions. See intervals below. | Full paired, items |
| E [Cluster routing and scale flow](../../03_behavioral_algebra/E_empirical_large_experiments/label_free_lcb_and_post_emergence_flow/results/heldout.md) | 0.3.0, O3F O3J | Study 2. Prompt routing passed. Damped 7B forecast lost to unchanged 3B. | Aggregate + digest |
| E [Compact anchors and verifier](../../03_behavioral_algebra/E_empirical_large_experiments/compact_anchor_and_verifier_purification/results/heldout.md) | 0.2.0, O3F O4E | Study 8. All three lower bounds were at or below zero. | Full paired, 64 orbits |
| E [Manifold transfer](../../03_behavioral_algebra/E_empirical_large_experiments/cross_architecture_manifold_transfer/) | 0.4.0, O3L O4K | 0/3 supported. Forecast and reconstruction lost on Mamba. Mixed-bank consensus beat 71/90 donors. | 48 families |

**E1 decision intervals.** The routed target minus best specialist was -0.0208333333 (paired 95% [-0.0520833333, 0.0052083333], adjusted [-0.0572916667, 0.0104166667]). The cyclic receiver minus base was +0.0052083333 ([-0.0260416667, 0.0364583333], adjusted [-0.0312500000, 0.0416666667], PPL 1.0064399965). Temperature minus directional KL at 1.4B was +0.0073759960 ([0.0010727639, 0.0144364685], adjusted [-0.0001253667, 0.0160134968]). Only the marginal interval excluded zero for the last contrast.

### 04 Weight decoding and editing

| Controlled study | Version and nodes | Held-out finding or purpose | Replay |
| --- | --- | --- | --- |
| E [Trust-region repacking](../../04_weight_decoding/E_empirical_large_experiments/trust_region_repacking_and_superposition_net2wider_1b_3b/results/heldout_report.md) | 0.8.0, O4I | All three gates failed on 48 families. | Full paired |
| D [Procrustes pinning](../../04_weight_decoding/D_reproduced_medium_experiments/procrustes_gauge_pinning_and_teacher_scaling_law/results/heldout_report.md) | 0.8.0, O4J | Identification passed. Weight regression did not improve KL. | Full paired |
| D [Probe observability](../../04_weight_decoding/D_reproduced_medium_experiments/any_architecture_probe_observability_decoder/results/heldout_report.md) | 0.8.0, O4L | All four gates failed on a synthetic panel. | Full paired |
| [Adapter reconstruction](../../04_weight_decoding/C_controlled_small_experiments/adapter_reconstruction.py) and [preserved subspace](../../04_weight_decoding/C_controlled_small_experiments/preserved_subspace.py) | 0.8.0 workspace, O2B O3G | Factorized vs dense update MSE and the projector for a known spectrum. | Checks |
| [Planted tree](../../04_weight_decoding/C_controlled_small_experiments/planted_resolution_tree/results/heldout_summary.json) | Refinement 0.1.1, O3B O4B | Dual interaction -0.0033339004 MSE, 95% [-0.0058395048, -0.0010191507]. One seed and unequal enabled capacities. | Full paired, 32 teachers |
| [Query pools](../../04_weight_decoding/C_controlled_small_experiments/query_pool_decoupling/results/heldout.md) | Refinement 0.1.1, O3E O4E | Disjoint minus reuse +0.009294812 KL, descriptive 95% [-0.003423893, 0.022270426]. Eight overlapping tasks. | Full paired, tasks |
| [Schedule and chunking](../../04_weight_decoding/C_controlled_small_experiments/schedule_and_chunking_matrix/stage2_scorer/results/heldout.md) | Refinement 0.2.0, O3C O4C | Three sweeps minus greedy -0.0200320 MSE, 95% [-0.0222693, -0.0178800]. Joint ridge 0.1929850 beat cyclic 0.2006599. | Full paired, 16 subjects |
| [Co-scaling and symmetry](../../04_weight_decoding/C_controlled_small_experiments/coscaling_and_symmetry_stress_matrix/results/heldout.md) | Frozen dual ridge source, O3H O4A | Study 1. Allocation passed, gauge comparison missed. | Full paired, 32 teachers |
| [LoRA synthesis](../../04_weight_decoding/C_controlled_small_experiments/transformer_lora_synthesis/) | 0.5.0, O2F O4E | SVD minus base +4.48718 nats/byte. Conditional prefix 2.17539 vs base 2.51971, better on two of four domains. | Frozen scores |
| [LoRA abstention](../../04_weight_decoding/C_controlled_small_experiments/transformer_lora_hillclimb%5Fv2/) | 0.5.1, O3D O4C | Checked ridge minus base +1.42652 disjoint and +0.59160 compositional nats/byte. Both lost. | Seed and unit means |
| [Conic multitoken](../../04_weight_decoding/C_controlled_small_experiments/transformer_lora_conic_multitoken_v3/) | Study 0.5.2, O3E O4E | Six steps minus base -0.37918 disjoint, +0.13561 compositional nats/byte. Only unit conversion gained on disjoint tasks. | Seed and unit means |
| [Secant KL](../../04_weight_decoding/C_controlled_small_experiments/transformer_lora_secant_kl_v4/) | Study 0.5.3, O3F O4C | Refined minus linear +0.088454 disjoint, -0.283083 compositional nats/byte on reused panels. | Seed and unit means |
| [410M scale gate](../../04_weight_decoding/C_controlled_small_experiments/transformer_lora_scale_gate_410m_v5/) | Study 0.6.0, O4E | Locked loss 1.723252 to 1.607325, both 5/256 exact. Selected loss 1.389223, only 2/256 exact. | Seed and unit means |
| [Multi-block edits and merges](../../04_weight_decoding/C_controlled_small_experiments/multiblock_editing_and_merging/) | Editing 0.4.0, O3G O4F | At 32 edits, sequential vs single strict flips 27 vs 25 on Pythia and 21 vs 6 on SmolLM2 (+46.9 pp, 95% [25.0, 65.6]). Sequential PPL 1906.89 and 510.7. | Paired omission records |
| [Collateral controls](../../04_weight_decoding/C_controlled_small_experiments/multiblock_collateral_hillclimb%5Fv2/RESULTS.md) | Editing 0.5.0, O3G O4F | Reused panel, combined strict 29/32 and 22/32, paraphrase 8/64 and 12/64, PPL 142.36 and 55.50. | Paired omission records |
| [Subject routing](../../04_weight_decoding/C_controlled_small_experiments/causal_subject_routing_v3/) | Study 0.5.1, O4F | Early minus late paraphrase flips 0 pp [0, 0] and +6.25 pp [-1.56, 14.06]. Neither clear. | Paired bootstrap and exact tests |
| [Relation frames](../../04_weight_decoding/C_controlled_small_experiments/relation_frame_paraphrase_v4/) | Study 0.5.2, O4F | Five verb changes reduced flips from 8 to 5 and 15 to 11 of 64. Reused panel with prior source exposure. | Paired omission records |
| [Paraphrase scale gate](../../04_weight_decoding/C_controlled_small_experiments/scale_gate_paraphrase_v5/) | Study 0.6.0, O4F | SmolLM2-360M 26/64 and Pythia-410M 30/64 or 24/64. Every route 0/32 on both wordings. | Paired omission records |

The [large-study guide](../../04_weight_decoding/E_empirical_large_experiments/README.md) links the shared AlphaEdit runner. The first four editing rows report Pythia-70M then SmolLM2-135M. Counts at different edit budgets refer to different batches. The [scorecard](overnight_hillclimb_scorecard.md) separates transfer, strict attribution and collateral effects.

| Reproduction or larger study | Version and nodes | Evidence and scope | Replay |
| --- | --- | --- | --- |
| D [SANE](../../04_weight_decoding/D_reproduced_medium_experiments/sane/) | 0.1.0-0.2.0, O2F O4E | CIFAR-10 accuracy Spearman 0.5427 vs -0.0484 upstream. A constant code led CIFAR-100 ranking. Reused folds. | Report |
| D [Text-to-LoRA](../../04_weight_decoding/D_reproduced_medium_experiments/text_to_lora/) | Study 0.1.0-0.3.0, O2F O4E | OpenBookQA 74.40% vs 54.40% base, 500 items. Five reconstruction media failed. Later SFT development results include no new benchmark score. | Report |
| D [AlphaEdit](../../04_weight_decoding/D_reproduced_medium_experiments/alphaedit/muat/) and E [sequential edits](../../04_weight_decoding/E_empirical_large_experiments/sequential_edits.py) | Editing 0.1.0-0.2.0, O3G O4F | GPT-2 XL, 1,000 edits. Refresh raised preference 0.8587 to 0.8638 and reduced PPL 15.7164 to 15.4863. At 3,000 edits adaptive vs static preference 0.8297 vs 0.8198. Single order. | Report |
| D [Recurrent generation](../../04_weight_decoding/D_reproduced_medium_experiments/recurrent_parameter_generation/results/heldout.md) | Refinement 0.2.0, O3C O3D | Behavioral minus noise diffusion +0.450758 KL, descriptive 95% [0.414482, 0.492653]. Lost on 8/8 tasks. One-step ridge KL 0.177657 aligned and 0.326593 cross-architecture. | Full paired, tasks and draws |
| E [Scratch comparison](../../04_weight_decoding/E_empirical_large_experiments/from_scratch_bakeoff/) | Pre-release heads, O2F O4E | Best 24.81% vs 10% zero and 64.96% teacher on familiar layouts. All six functional arms incurred higher KL than zero weights on a new residual layout. | Assignment and sign tests |
| E [Scratch follow-up](../../04_weight_decoding/E_empirical_large_experiments/from_scratch_hillclimb%5Fv2/) | 0.5.0, O3D O4C | 36.54%, 0.83521 KL. Change vs SANE -0.32364 [-0.35499, -0.29302]. Augmented minus strict +0.00148 [-0.00401, 0.00604] on residual tasks. | 320 rows, 40,320 assignments |
| E [Dense Qwen fine-tunes](../../04_weight_decoding/E_empirical_large_experiments/llm_weight_decoding/) | Study 0.1.0-0.2.1, O3A O4E | Five held-out checkpoints, behavioral R² -7.0018 and reconstruction cosine 0.01373. No decoder passed the synthesis gate. | Report |
| E [Yoneda decoding](../../04_weight_decoding/E_empirical_large_experiments/yoneda_decode/) | 0.3.0, O2D O2F | ViT to ResNet-18 56.8375% on unseen ten-way tasks. Pythia held-out teachers averaged 25.13% on four choices. Weak symbolic transfer. | Report |
| E [Yoneda grafting](../../04_weight_decoding/E_empirical_large_experiments/yoneda_graft/) | Study 0.1.0, O2D O4E | Whisper retrieval 157/200 after 128 anchors. All hits came from calibration-present words. | Report |
| E [72M forecast](../../04_weight_decoding/E_empirical_large_experiments/zero_base_probe_scaling_law/results/heldout.md) | Study-local law, O3H O4G | Study 4. Pooled R² 0.707342, all within-channel R² negative. | 60 forecasts and task-family |
| E [Coupled GSVD](../../04_weight_decoding/E_empirical_large_experiments/coupled_multilayer_gsvd_decoding/results/heldout.md) | 0.7.0, O3D O4G | Study 5. +0.171875 for native vs cyclic on reused questions. | Aggregate + digest |
| E [Routed blocks and beam](../../04_weight_decoding/E_empirical_large_experiments/routed_block_growth_and_subspace_beam/results/heldout.md) | 0.6.0, algebra 0.2.0, O3C O4I | Study 6. Both primary tests passed. | Full paired, 256 items |
| E [SSM transfer and recursion](../../04_weight_decoding/E_empirical_large_experiments/cross_paradigm_ssm_transformer_and_recursion/results/heldout.md) | 0.6.0, algebra 0.2.0, O3C O4E | Study 7. Neither test passed. | Full paired, 256 items |
| E [Five-domain bridge](../../04_weight_decoding/E_empirical_large_experiments/orthogonal_1b_8b_bridge_gate/) | 0.7.0, algebra 0.3.0, fingerprinting 0.5.0, O3J O4G O4H | Study 9. Seven extra correct answers for routing, 0 / 3 gates passed. | Full paired, 375 items |
| E [Dense synthesis](../../04_weight_decoding/E_empirical_large_experiments/clean_slate_dense_transformer_synthesis/) | 0.8.0, O3M O4J | 1/4 passed. Small binary KL gain, 2/5 assignment and collapsed rollouts. | 72 families |
| E [Expansion and repacking](../../04_weight_decoding/E_empirical_large_experiments/elastic_dense_expansion_and_repacking_1b_8b/) | 0.8.0, O3J O4K | 0/5 passed. Repacking led receivers but exceeded the prose cap. | 80 families and 40 matched pairs |

### Decisions and limits of the nine studies

The [replay implementation](frontier.py) checks the [pinned lists and payloads](_frontier_pins.py) before computing any endpoint. The following intervals use the original sampling units. Supplementary 95% intervals are descriptive where a separate adjusted rule decided the test.

#### Study 1. [Probe-rank allocation](../../04_weight_decoding/C_controlled_small_experiments/coscaling_and_symmetry_stress_matrix/results/heldout.md)

The development manifest identifies the weight-decoding dual ridge solver by SHA-256 `5d17f8cc75a444c61a0d86e63b0c11f0f27d6a2857c8a77112b6070f7710282f`. Resample 32 teachers together across arms, 10,000 draws with seed 17893. Negative MSE favors the proposed allocation. At 96,778,240 modeled FLOPs, (77 probes, rank 64) minus the mean of (53, 110) and (101, 18) was -0.0155140283, 95% [-0.0170724141, -0.0139747192], upper -0.0137454414. A passed.

Under combined gauge changes, behavioral minus raw was +0.0332605844, 95% [0.0283363303, 0.0381490242], upper +0.0389947738. B failed. The two controls do not establish a global optimum.

#### Study 2. [Prompt routing and 7B prediction](../../03_behavioral_algebra/E_empirical_large_experiments/label_free_lcb_and_post_emergence_flow/results/heldout_summary.json)

Labels informed development. Inference used prompt clusters alone. A gained +0.064 (213/250 vs 197/250), 95% [0.036, 0.096], adjusted [0.032, 0.100], pass.

Problem reuse from E1 affected 41/50 Python and 40/50 SQL questions. Those domains contributed zero net gain. Math added nine hits and clinical recall seven.

B took the better of unchanged and temperature-scaled 3B KL minus the damped forecast. The effect was -0.0008028139700781813 nats, 95% [-0.0011373776113448877, -0.0005079734012266064], adjusted [-0.0011960909590763922, -0.00046927551513323946]. Unclamped secant KL was 0.0177191091 vs unchanged 0.0036193998.

Intervals are recorded from 10,000 draws (seed 571), grouping clinical pairs.

The [receipt](../../03_behavioral_algebra/E_empirical_large_experiments/label_free_lcb_and_post_emergence_flow/results/unseal_start_receipt.json) binds the run. Summary SHA-256 is `2d914e17ce5eae15089abee24eefe10bd8687e21783bf0c1edc7aacc9f41e29a`. The remote `paired_results.safetensors` on `muat-refinement-vol` has recorded SHA-256 `8a6712f634c38b3f255e2405098bff576af93d32e3710ffce1380bc65179043c`.

#### Study 3. [Cross-tokenizer comparison](../../02_behavioral_fingerprinting/E_empirical_large_experiments/cross_tokenizer_dense_observables/results/heldout_summary.json)

At rank 8, lexical CLR vs byte NLL scored 151 vs 139 of 256, +0.046875, 95% [-0.0078125, 0.09765625], inconclusive. The [pairs](../../02_behavioral_fingerprinting/E_empirical_large_experiments/cross_tokenizer_dense_observables/results/heldout_receipt.json) yield 32 vs 20 exclusive hits. Resample within four domains of 64, 10,000 draws with seed 571. PPL ratios 1.0 and 1.001654531477136 both passed 1.01.

Different observation budgets and no held-out base arm prevent attributing the gain to transfer. The lexical and shuffled edits each preserved all 128 validation choices.

#### Study 4. [Zero-base forecast](../../04_weight_decoding/E_empirical_large_experiments/zero_base_probe_scaling_law/results/heldout_summary.json)

The 72M model starts with zero output logits on nonzero features. The [local law](../../04_weight_decoding/E_empirical_large_experiments/zero_base_probe_scaling_law/law.py) has no separate distribution version. The 60 predictions from 1M, 10M and 35M give R² 0.707341781 and RMSE 0.841631720. Scalar, random dense and active dense R² were -110.013023713, -37.123423396 and -74.577214274.

At 65,536 probes and rank 512, active minus scalar closed-form KL was -3.250859380 vs predicted -1.301355608. Random dense scored 1.148602 vs active 1.189563. Bandwidth and selection changed together.

All 256 ordered four-family resamples kept prose weight at 50%, giving exploratory 95% [-3.703240171, -2.798478052]. This measures task mix only. One seed and task means cannot quantify query or training variation.

#### Study 5. [Coupled GSVD](../../04_weight_decoding/E_empirical_large_experiments/coupled_multilayer_gsvd_decoding/results/heldout.json)

The [reuse declaration](../../04_weight_decoding/E_empirical_large_experiments/coupled_multilayer_gsvd_decoding/results/panel_reuse_scope.json) identifies 192 prior E1 test and 64 prior validation items. Both tests are exploratory.

The complete native configuration scored 177/256 vs cyclic 133/256, +0.171875, 95% [0.12109375, 0.22265625], adjusted sign-flip p = 0.00002. PPL ratios 1.0081115894 and 1.0081969529 passed 1.01.

The gate gained five hits on SmolLM2 and lost three on Qwen. The equal-weight mean was +0.00390625, 95% [-0.013671875, 0.021484375], adjusted p = 0.82846, miss. Both gated ratios were 1.0 on calibration anchors used as keys.

The recorded 208-cluster tests and intervals rely on external `paired.safetensors`, SHA-256 `fec9c59c6ed445d3ef040b37e08ee689170b1a05532cc5abb997ae0a6241a594`. Replay checks all 104 [source pins](../../04_weight_decoding/E_empirical_large_experiments/coupled_multilayer_gsvd_decoding/results/manifest.json), including [original package metadata](fixtures/weight-decoding-0.7.0/pyproject.toml) at `378fb05382e85a92770896bbeb46aa07e1e63ba82722e28e36007d8c033dd109`.

After a claim or saved pairs, [the guard](../../04_weight_decoding/E_empirical_large_experiments/coupled_multilayer_gsvd_decoding/integrity.py) rejects preflight with `PermissionError("Attempt consumed")`. With the claim mounted, [test_partitions](../../04_weight_decoding/E_empirical_large_experiments/coupled_multilayer_gsvd_decoding/test_protocol.py) also reaches the [development guard](../../04_weight_decoding/E_empirical_large_experiments/coupled_multilayer_gsvd_decoding/protocol.py) while requesting screen queries and raises `PermissionError("Development only")`. The [synthetic tests](../../04_weight_decoding/E_empirical_large_experiments/coupled_multilayer_gsvd_decoding/test_stage2_preflight.py) also require a second claim to fail after an interrupted attempt. Keep the lock intact.

#### Study 6. [Routed growth and beam](../../04_weight_decoding/E_empirical_large_experiments/routed_block_growth_and_subspace_beam/results/heldout_paired_vectors.json)

Four domains of 64, 10,000 draws, seed 37829. Primary contrast A compared the same nominal rank (64) on SmolLM2-360M, with 132,496 floats routed vs 122,888 merged. A passed at 59 vs 48 correct, +0.04296875, 98.75% lower +0.01171875, 95% [0.015625, 0.0703125]. Both rates were below the 25% uniform-guess baseline.

In a separate descriptive comparison, the exact storage-matched rank-69 GSVD control and the router each used 132,496 floats on SmolLM2 and 123,664 on Qwen2.5-0.5B. On SmolLM2 the GSVD and merged heads had identical 256-item correctness vectors. On Qwen the routed gain over GSVD was +0.02734375, lower -0.04296875, 95% [-0.03515625, 0.08984375].

Neither comparison included an unmodified held-out arm. Both routers met the 1.005 calibration cap at 1.0 but fired on 31/32 technical prose passages.

B passed with greedy minus beam KL +0.009119426651795383, lower +0.003856600726831126, 95% [0.0044809028963133804, 0.013764126348530565]. Both scored 49/256.

#### Study 7. [Mamba transfer](../../04_weight_decoding/E_empirical_large_experiments/cross_paradigm_ssm_transformer_and_recursion/results/heldout_paired_vectors.json)

Four domains of 64, 10,000 draws, seed 81731. A fell from 51/256 to 49/256, -0.0078125, lower -0.0234375, 95% [-0.01953125, 0]. B compared one-pass joint KL 0.399634 against three-generation active KL 1.248742. Difference -0.8491081590779527, lower -0.8697394360484554, 95% [-0.8671098491409907, -0.8314654789538877]. Both missed despite meeting the 1.01 anchor PPL cap.

Each fitted 3,072 branches at rank three per matrix. Active updates screened another 3,072 then 2,048 candidates, while the joint solve used a fixed permutation. Screening and refitting costs differ.

#### Study 8. [Blinded two-step evaluation](../../03_behavioral_algebra/E_empirical_large_experiments/compact_anchor_and_verifier_purification/results/heldout_report.json)

The scorer committed [predictions and receipt](../../03_behavioral_algebra/E_empirical_large_experiments/compact_anchor_and_verifier_purification/results/unseal_receipt.json) before the [independent key audit](../../03_behavioral_algebra/E_empirical_large_experiments/compact_anchor_and_verifier_purification/results/blinded_key_audit.json) and scoring.

The [seal test](../../03_behavioral_algebra/E_empirical_large_experiments/compact_anchor_and_verifier_purification/test_study.py) `test_independent_key_is_sealed` expects a pre-claim denial. With the permanent claim present, the [reader](../../03_behavioral_algebra/E_empirical_large_experiments/compact_anchor_and_verifier_purification/references.py) reaches the deliberately absent key and can raise `FileNotFoundError`. Retain the claim.

Replay shares 10,000 draws of [64 whole orbits](../../03_behavioral_algebra/E_empirical_large_experiments/compact_anchor_and_verifier_purification/results/heldout_paired_orbits.json), seed 87109, reselecting the best member after averaging each draw. Lower limits use 0.025/3.

Compact minus same-scale A +0.015625, lower -0.0322265625. Best member minus pool B -0.011764918453991413 nats, lower -0.025790733459871262. Verifier-clamped minus base C +0.00390625, lower 0, PPL 1.0047658567660267. All three missed. The N=1 pre-emergent self-training result concerns a single small receiver.

#### Study 9. [Five-domain bridge](../../04_weight_decoding/E_empirical_large_experiments/orthogonal_1b_8b_bridge_gate/results/heldout_report.md)

**0 / 3 confirmatory gates passed.** Each required a strictly positive adjusted lower bound. The [375 ordered items](../../04_weight_decoding/E_empirical_large_experiments/orthogonal_1b_8b_bridge_gate/results/heldout_paired_vectors.json) came from 10 fresh families held out together, two per domain (37 and 38 items). The independent sampling units were families. The [paired bootstrap](../../04_weight_decoding/E_empirical_large_experiments/orthogonal_1b_8b_bridge_gate/paired.py) drew two whole families with replacement per domain, averaged items within domain, then weighted the five domains equally. It reselected the best comparator for each gate on every draw. All 243 multiplicity patterns occurred in 10,000 draws with seed 513071 and 0.025/3 per tail.

| Gate | Held-out comparison | Gain | Adjusted interval | Decision |
| --- | --- | ---: | ---: | --- |
| A. Super-Subject routing | Router 48.80% vs Qwen2.5-Coder-7B-Instruct 46.93% | +1.87 pp | [-1.93, +3.78] pp | Fail |
| B. Standalone cross-tokenizer compilation | Merged SmolLM2-1.7B-Instruct 22.93% vs TinyLlama-1.1B 28.80% | -5.87 pp | [-13.79, -1.89] pp | Fail |
| C. Frozen scale forecast | Best control KL minus forecast KL against base 7B | -0.035187 nats | [-0.065322, -0.004647] nats | Fail |

**A.** The router beat the strongest of 11 individual donors by seven answers (183 vs 176). Math rose from 32.00% to 37.33% and clinical from 26.67% to 30.67%. Python (44.00%), SQL (81.33%) and logic (50.67%) tied. The direction agrees with Study 2 (+6.40 pp) and [7B validation](../../04_weight_decoding/E_empirical_large_experiments/orthogonal_1b_8b_bridge_gate/results/validation.md) (+3.47 pp). With only two families per domain the interval spans zero. Routing was label-free at inference only. Development used 450 labeled screen and probe items and validation selected the 16-cluster pool.

**B.** The receiver scored 86/375 against 108/375 for the best of six small donors. It gained one answer over unchanged SmolLM2 (85/375, 22.67%, a 0.26 pp gap between displayed rates). The selected rank-32 linear edits to three MLP projections at step 0.125 met the <= 1.01x prose perplexity cap. Calibration (0.9995x) and general prose (1.0056x) measured feasibility. General prose informed step acceptance after calibration-only selection failed. Technical prose (1.0013x) was descriptive. On these novel, non-saturating tasks the tested fixed-backbone edit failed to reproduce the 48.80% routed target in a standalone 1.7B model. Other edit families remain untested.

**C.** The reserved reference was `Qwen/Qwen2.5-7B` at `d149729398750b98c0af14eb82c78cfe92750796`. The Stage 1 backtest fixed damping at 0.0 and enabled 0/8 clusters. Abstention made the forecast identical to temperature-scaled 3B, one of the controls. A positive margin was impossible. Unchanged 3B had lower forward KL (0.005866 vs 0.041053 nats). Descriptive best-control minus forecast NLL was -0.053146 nats. Active extrapolation was never exercised.

**Execution and replay.** Attempt 1 spent its claim and aborted at Sandbox `Volume.commit()` before loading any items (0 base-7B cache entries). Attempt 2 used a mounted [`@app.function`](../../04_weight_decoding/E_empirical_large_experiments/bridge_stage2_function_runner/) with zero retries. The [recovery receipt](../../04_weight_decoding/E_empirical_large_experiments/orthogonal_1b_8b_bridge_gate/results/heldout_recovery_receipt.json) links both bindings, the paired vectors and the [summary](../../04_weight_decoding/E_empirical_large_experiments/orthogonal_1b_8b_bridge_gate/results/heldout_summary.json). Replay requires 25/25 development, 5/5 scorer and 5/5 recovery entries, plus all four published files. Both claims remain spent.

### Checkpoint revisions

The table groups repeated Hugging Face revisions by study. E1 is cross-family synthesis. Numbers 2 through 8 refer to the comparisons above. The [large probe panel](../../02_behavioral_fingerprinting/E_empirical_large_experiments/probe_saturation/panel.json) and [dense fine-tune census](../../04_weight_decoding/E_empirical_large_experiments/llm_weight_decoding/qwen2p5_1p5b_models.json) retain the complete per-checkpoint lists in `revision_sha` and `commit_sha`. The [grafting roster](../../04_weight_decoding/E_empirical_large_experiments/yoneda_graft/revisions.py) also pins the source encoders.

| Repository | Revision | Studies |
| --- | --- | --- |
| `BAAI/bge-large-en-v1.5` | `d4aa6901d3a41ba39fb536a557fa166f842b0e09` | Grafting |
| `EleutherAI/pythia-1.4b` | `fedc38a16eea3bd36a96b906d78d11d2ce18ed79` | E1 |
| `EleutherAI/pythia-160m` | `50f5173d932e8e61f858120bcb800b97af589f46` | E1, 2 |
| `EleutherAI/pythia-1b` | `f73d7dcc545c8bd326d8559c8ef84ffe92fea6b2` | E1 |
| `EleutherAI/pythia-410m` | `9879c9b5f8bea9051dcb0e68dff21493d67e9d4f` | E1, 2, 3, LoRA and editing |
| `EleutherAI/pythia-70m` | `a39f36b100fe8a5377810d56c3f4789b9c53ac42` | E1, 2, LoRA and editing |
| `HuggingFaceTB/SmolLM2-1.7B` | `effd688a12921b4cc83e3312b6feb579f70f9c71` | E1, 3 |
| `HuggingFaceTB/SmolLM2-1.7B-Instruct` | `31b70e2e869a7173562077fd711b654946d38674` | 2, 5, 6, 7, 8, Bridge |
| `HuggingFaceTB/SmolLM2-135M` | `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` | Editing |
| `HuggingFaceTB/SmolLM2-360M` | `f8027fd0eaeea54caa13c31d31b9fdc459c38b49` | E1, 3, 5, 6, 7, 8, Editing |
| `MIT/ast-finetuned-audioset-10-10-0.4593` | `f826b80d28226b62986cc218e5cec390b1096902` | Grafting |
| `Qwen/Qwen2.5-0.5B` | `060db6499f32faf8b98477b0a26969ef7d8b9987` | E1, 2, 5, 6, 8, Bridge |
| `Qwen/Qwen2.5-1.5B` | `8faed761d45a263340a0528343f099c05c9a4323` | E1, 2, 8, Bridge |
| `Qwen/Qwen2.5-3B` | `3aab1f1954e9cc14eb9509a215f9e5ca08227a9b` | 2, Bridge, Grafting |
| `Qwen/Qwen2.5-3B-Instruct` | `aa8e72537993ba99e69dfaafa59ed015b17504d1` | Grafting |
| `Qwen/Qwen2.5-7B` | `d149729398750b98c0af14eb82c78cfe92750796` | 2, Bridge |
| `Qwen/Qwen2.5-Coder-1.5B` | `df3ce67c0e24480f20468b6ef2894622d69eb73b` | E1, 2, 3, 5, 6, 7, 8 |
| `Qwen/Qwen2.5-Coder-3B` | `09d9bc5d376b0cfa0100a0694ea7de7232525803` | Bridge |
| `Qwen/Qwen2.5-Coder-7B-Instruct` | `c03e6d358207e414f1eca0bb1891e29f1db0e242` | Bridge |
| `Qwen/Qwen2.5-Math-1.5B` | `4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2` | E1, 2, 5, 6, 8, Bridge |
| `Qwen/Qwen2.5-Math-7B-Instruct` | `ef9926d75ab1d54532f6a30dd5e760355eb9aa4d` | Bridge |
| `SakanaAI/text-to-lora` | `6e571eda2188b216f027263cd28c99c0fdcf2fa3` | Text-to-LoRA |
| `TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T` | `59f6f375b26bde864a6ca194a9a3044570490064` | E1, 2, 3, 8, Bridge |
| `facebook/dinov2-base` | `f9e44c814b77203eaa57a6bdbbd535f21ede1415` | Grafting |
| `facebook/wav2vec2-base-960h` | `22aad52d435eb6dbaf354bdad9b0da84ce7d6156` | Grafting |
| `google/siglip-base-patch16-224` | `7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed` | Grafting |
| `google/vit-base-patch16-224` | `3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3` | Grafting |
| `gpt2-xl` | `15ea56dee5df4983c59b2538573817e1667135e2` | AlphaEdit |
| `intfloat/e5-large-v2` | `f169b11e22de13617baa190a028a32f3493550b6` | Grafting |
| `microsoft/resnet-50` | `34c2154c194f829b11125337b98c8f5f9965ff19` | Grafting |
| `mistralai/Mistral-7B-Instruct-v0.3` | `c170c708c41dac9275d15a8fff4eca08d52bab71` | Bridge |
| `openai/whisper-small` | `973afd24965f72e36ca33b3055d56a652f456b4d` | Grafting |
| `state-spaces/mamba-1.4b-hf` | `6e46eae61c27280517feef46f536d16b91076f08` | 7, Bridge |
| `state-spaces/mamba-370m-hf` | `b519127f5bfaaa1c27dd938dad051ec360972b23` | 7 |
| `thenlper/gte-large` | `4bef63f39fcc5e2d6b0aae83089f307af4970164` | Grafting |
| `unsloth/Llama-3.2-3B-Instruct` | `006f5dcd1393c3add266de40994ba96225e9689d` | Grafting |

## Historical study paths

Use `legacy-layout` for studies that resolve paths relative to their original
files. It restores the separate decoding, editing and refinement packages,
their studies and the five experiment links. Changed package files come from
[fixtures](fixtures/) at revision `8e9b67fe7241`. The builder and mount check
work offline from a plain archive. Use `--repo-root PATH` to select the source.

```sh
python -m tooling.prescale_readiness legacy-layout --check-mounts
python -m tooling.prescale_readiness legacy-layout --output-dir /tmp/muat-history
python -m tooling.prescale_readiness legacy-layout -- sh -c 'python -m pytest -q \
  03_weight_decoding/C_controlled_small_experiments/transformer_lora_hillclimb_* \
  04_weight_editing/C_controlled_small_experiments/relation_frame_paraphrase_v4'
```

The mount check records local sources and remote destinations in JSON using
a stand-in for Modal. A missing or empty input fails the check before any
command runs. No image is built and no job is submitted.

Use an empty output directory outside the source tree. Without one, the
workspace is temporary. Treat staged files as read-only. Editing a hardlink
in place changes the source. Files are copied when linking is unavailable.

A command after `--` or `--run` runs in the workspace with the four package
source directories and workspace root first on `PYTHONPATH`. The launcher
returns its exit code. For tests that read Git history, including the
relation-frame suite above, launch from a checkout containing the original
commits. The launcher uses a private index and reads local Git objects.

## Behavioral refinement

Replay also checks the six earlier studies in behavioral algebra and weight decoding, their checksum
lists, pinned source trees, freeze digests and start receipts. It recomputes
the teacher interaction and sign swaps, task means and disjoint-pool contrast,
specialist regrets and paired depth contrasts. The bootstrap uses the original
CPU generators. Replay reads saved observations without loading weights or
dispatching scoring. See the [study tables](../../04_weight_decoding/README.md).

## Behavioral fingerprinting

The promoted workspace uses behavioral-fingerprinting 0.6.0, behavioral-algebra
0.4.0 and weight-decoding 0.8.0. Frozen lists still require the original
[fingerprinting 0.5.0](fixtures/behavioral-fingerprinting-0.5.0/pyproject.toml),
[algebra 0.3.0](fixtures/behavioral-algebra-0.3.0/) and
[decoding 0.7.0](fixtures/weight-decoding-0.7.0/pyproject.toml) metadata.
Replay hashes those files against the original digests. No installed release
is needed.

The [0.4.0 fixtures](fixtures/behavioral-fingerprinting-0.4.0/) preserve the metadata, readouts and tests pinned before 0.5.0. Replay imports the three historical modules in a temporary package and checks the current streaming sources separately. The original 269 manifest entries and 14 archived versions remain required.

On Linux x86-64, replay uses scalar logarithms and exponentials in the
isolated historical modules to avoid differences in vector math. Six derived
designs have separate exact SHA-256 values paired with their original hashes
in the verifier. This accounts for platform rounding in log and Gram features.
The four Gram-based designs also have pins for the 256-column OpenBLAS reduction.
All source, input archive, prediction and metric checks still apply.

The [fixtures](../../02_behavioral_fingerprinting/E_empirical_large_experiments/fixtures/)
contain observations from 200 models. The saturation study used 16 families
and a seeded subset of 120 of the 142 declared parents. The report reproduces
both published grids and adds the 142-parent curve under `all_parents`.
The latter is a descriptive calculation outside the frozen comparison.

The development replay repeats nested leave-one-family-out selection on
12 families for accuracy, relative domain NLL and item contrasts. The joint
study scores frozen readouts on four reserved families. The open-text bank
has seven math buckets and one programming bucket. Each contributes 12
observation passages and four evaluation items. Eligibility leaves 149 and
92 development rows, then 35 and 19 reserved rows, respectively.

The relative study reuses those reserved outcomes. It is exploratory.
Pooled R² uses the development mean as its reference. Within-row R² centers
both profiles, divides squared error by the centered target energy for that
model, and averages model scores equally. Standardized R² also divides each
centered profile by its own population standard deviation. It equals twice
the mean centered cosine minus one on the same directional rows.

We treat population standard deviations at or below `std_tol` (default
1e-12) as constant. We exclude constant targets from all within-row
averages. For the remaining `valid_target_rows`, a constant prediction has
zero centered profile and contributes 0 to within-row centered R².
Only pairs with both profiles varying count toward `directional_valid_rows`
for cosine and standardized R². Each metric returns `None` (JSON `null`)
when its eligible count is zero. Pooled R² against the development mean
still uses all rows.

## Weight decoding

The bakeoff verifies frozen scores and 106 recorded tensor comparisons per
device. It repeats the assignment and sign tests. The follow-up reconstructs
320 rows across eight methods and five layouts, averages layouts by task and
tests all 40,320 assignments. LoRA v2 through v5 aggregate two seeds per
unit before averaging units. Exact counts use the example denominators.
Gate 1 uses the saved pairwise distances on 16 training adapters.

## Weight editing and scorecards

Versions 0.4.0 through 0.6.0 reconstruct strict leave-one-edit-out flags
from Base misses, edited hits and omission outcomes. Anchor perplexity
uses total NLL divided by total tokens before exponentiation. The replay
repeats the original paired bootstrap and the exact McNemar tests where
paired hits were recorded. It reconstructs both scorecards from their inputs
and checks the optional fidelity report when present.

## A2 single-pass fidelity

When the [fidelity summary](consistent_fidelity_summary.json) is present,
`replay --verify` checks its SHA-256 digest and aggregate invariants,
including teacher gates, subject means, swap counts and edit outcomes.
The 95% sequence-bootstrap intervals are recorded intervals from the
benchmark run. The aggregate JSON lacks the sequence data needed to
recompute them offline. The benchmark reads its earlier length audit from
a separate [hash-pinned pilot](consistent_fidelity_length_pilot.json).

These checks replay evaluation and statistics. They do not retrain models,
repeat model forward passes or establish a general approximation theorem.

## Paired studies of probes, growth and generation

These six studies follow the first 15. Each uses 10,000
paired bootstrap draws. [Replay](paired.py) checks the [pinned lists and
receipts](_paired_pins.py), then runs the frozen statistical functions on
`results/heldout_paired_vectors.json`. It never invokes a held-out evaluator.
The SHA-256 values below identify the two checksum lists, development
manifest, scorer binding, receipt and three outputs for each study.

From any of these six scored directories, run `python -S score_frozen.py replay --verify`
for the standalone replay with Python 3.12.13. The repository command above
also works across Python versions. The development commands below are for
separate reproduction copies with fresh state and the study's recorded
dependencies. They can write files. Keep the scored directories intact.

### [Active boundary probes and gauge canonicalization](../../02_behavioral_fingerprinting/C_controlled_small_experiments/active_boundary_probes_and_gauge_canonicalization/results/heldout_report.md)

At 128 probes under the combined transformation, A passed against both
controls. LogDet reduced behavioral MSE on 32/32 teachers against each
control. The mean difference vs Random-Dense was -2.43816144e-06
(upper -1.96848671e-06) and vs Variance-Greedy was -5.70985012e-07
(upper -4.45820913e-07). B passed for behavioral canonicalization vs
uncanonicalized decoding with the hybrid panel, -0.01617096
(upper -0.01432749). The bootstrap resampled teachers with seed 81357.

SiLU rescaling changed the observed function (teacher drift MSE 0.0108061).
Unpaired LogDet also recovered scale (MAE 2.43e-16) and had lower behavioral
MSE than the hybrid boundary split on 32/32 teachers. B does not establish
that boundary pairs are necessary.

Reproduce development with `python evaluate.py`.

<details>
<summary>File digests (SHA-256)</summary>

```text
a8a2f9bdf9ee62a4d2f89388350bd8a0562ef52ba1ef50f3036f06a4282250ff  SHA256SUMS
09a2447b5ac19fb97d4881b7895cc6e1bf0d5f0304525414e4ab856530dd0816  stage2_scorer/SHA256SUMS_STAGE2
f15d7f6a8e79fab6b05413aa37df7c01cb902cc8c27ebea1430e33b9aef6cdf8  results/dev_freeze_manifest.json
57bea9e8f950b22225db9c43030020905e97ae6307770b9b528785224dc24d2a  stage2_scorer/scorer_binding.json
3a47c2b369be5eae4fea62b51a9eede5347e0411ae170fb9fe8246855664a8cc  results/heldout_receipt.json
65015590cca3564c44e4ee8df14485c584daf7ed50d626eb7d1d9b7edbc7b790  results/heldout_paired_vectors.json
5cbf113192912e8addd6c4efdaae11349850ec0709851781f16454435cdd6f34  results/heldout_summary.json
d0ce45fa255e921beeaae0afb1a2237eeb9f744d853d8ccc9ce26114276d6a01  results/heldout_report.md
```

</details>

### [Hypernetwork prior and analytic readout polish](../../04_weight_decoding/C_controlled_small_experiments/hypernet_prior_plus_analytic_readout_polish/results/heldout_report.md)

A passed against the raw prior on 32/32 teachers. The MSE difference was
-0.03199204 (upper -0.02730287) and the median update took 7.816313 ms
(< 50 ms). B passed against the identically polished mean-response control,
-0.24014003 (upper -0.22374243). Seed 85113 resampled 16 familiar and 16
unseen combinations separately.

These comparisons leave relative efficiency open. Three shared sweeps
narrowly beat the selected disjoint panel (0.051802 vs 0.052265 MSE).
Descriptively, 16 gradient replay steps reached 0.039275 in 6.973 ms vs
7.865 ms total for the selected method, at higher modeled FLOPs.
Python 3.12.13 reproduces the summary floats byte for byte. On Python
3.11.18, summation can move a bootstrap upper bound by one ULP (about
1e-17). The repository verifier allows 1e-10 absolute error on floats only.

Reproduce development with `python model.py`, `python development.py validate`
and `python development.py freeze`, in that order.

<details>
<summary>File digests (SHA-256)</summary>

```text
c5fadbbe934ebbbc3b8dff3104f99eec61408ab5ca4a6ccc8ca62c62dbc53934  SHA256SUMS
4ddfe2935670f04b1a9698c28d8df6f9357bc0d3abd484ef31dd515c1501c7c0  stage2_scorer/SHA256SUMS_STAGE2
39181fdc262bfd6c14cb22c52bbb0b52bcc4fe605bdeaaca44667a75894ba798  results/dev_freeze_manifest.json
dfd2c9c201a85570ebf4fe28b30fe0ab32023af1bca2478ae9bfaa7e27801834  stage2_scorer/scorer_binding.json
ed8e861e94b2f9efa6f4a34ed0d1ea655fef445f277688e21e1b18bb2f1cca46  results/heldout_receipt.json
848bcaf8f73813df4c695dd3f446f8ec285dfd7c64ba18a207adcc340d0b19f8  results/heldout_paired_vectors.json
14e3ef2c728d60b517a70410c727b586e25d0943da4e15be63d3ff9999dc1351  results/heldout_summary.json
565b4ec342a20f4e892e5b002713d75c4f7db6c46acc3bf3d3cd679f307933e4  results/heldout_report.md
```

</details>

### [Shared dense growth and compartmentalized experts](../../04_weight_decoding/C_controlled_small_experiments/shared_dense_growth_vs_compartmentalized_experts/results/heldout_report.md)

Each grown arm used 46,928 total FP32 bytes (+12,960 bytes or +3,240
floats) and 31,597,682,688 matrix FLOPs. A failed. Widening and the selected
contrastive router both solved 77/512 compositions, with widening KL
+0.015866 nats higher.

B passed only the frozen directional rule. Widening solved 128/768 tasks
vs 126/768 for repacking (+0.2604 pp), with background NLL ratio 0.999814.
The descriptive 95% interval was [-0.3906, +0.9115] pp, resampling ordered
pairs and primitive skills within type (seed 3941). There was one training
seed. C failed because both contrastive and cosine routers fired on 0/256
background examples, leaving no strict decrease.

Reproduce development with `python develop.py` then `python freeze.py`.
The study used mypy 1.19.1 for `mypy --strict .`.

<details>
<summary>File digests (SHA-256)</summary>

```text
eb40936fca5e71a01ceb90a879b96647561bad857e859c53b4fa8ef7a3ec53b6  SHA256SUMS
e6301cb3ddff932de7be795030d5db3418fc2b1d9249a7786b973bec17c9341a  stage2_scorer/SHA256SUMS_STAGE2
bc47e4cb4097c4db36220d914a1ab6a643501e015da76c21550672a4a374e041  results/dev_freeze_manifest.json
0778b38f9b480385fdfcdbc2ee6294d351857253cc169afc9be9f25164a1e8b0  stage2_scorer/scorer_binding.json
38cf0ad3074723e7b11693e212e0c9ef28fcdebc3fd4b68f065bc8949f9dd0a5  results/heldout_receipt.json
d913b7acc13796bf985113e80390d1af5c1b940c33cbe0cd91bd82d2195949a0  results/heldout_paired_vectors.json
036eb8880a4af2af74d5407143563794b257f2982e100e3f3bacbb3e3be0481f  results/heldout_summary.json
c387b6fdc67a7d0192f4a6e077ffc2c636c753a22bc87571654fbc27a5f0453b  results/heldout_report.md
```

</details>

### [Nonlinear superposition and linear nullspace editing](../../04_weight_decoding/C_controlled_small_experiments/nonlinear_superposition_vs_linear_nullspace/results/heldout_report.md)

All three adjusted upper bounds were negative. A passed for clean generation
vs linear editing at M/d >= 2, with fresh-token MSE difference -0.00949659
(upper -0.00834769). B passed against the parameter- and FLOP-matched delta
editor, -0.00812087 (upper -0.00750269), weighting tangled bases 1/2, gate
bases 1/4 and up bases 1/4. C passed on task MSE against the better of mean
and swap for each teacher, -0.02398534 (upper -0.01962612). Seed 390
resampled assignment pairs within cells. A separate swap-only test enumerated
all 65,536 sign patterns of 16 pairs, giving a one-sided tail of 1/65,536.

At M/d = 1 linear editing beat clean generation. At M/d = 4 fresh background
drift was 0.017652 for clean generation vs 0.000425 for linear editing.
The drift cap applied only on probes. The [scorer](../../04_weight_decoding/C_controlled_small_experiments/nonlinear_superposition_vs_linear_nullspace/stage2_scorer/evaluate_heldout.py#L51)
sets two PyTorch CPU threads at line 51.

Reproduce development with `python development.py`, `python validate.py`
and `python freeze.py`.

<details>
<summary>File digests (SHA-256)</summary>

```text
fb25c18a6c55f754e24e08413697e1f1eb72c04006a04ff59165dc1339d99be4  SHA256SUMS
c7a75ec6fe4977dd7e5ee1777c524ffb0f446da10229ee260af3eb38cd097775  stage2_scorer/SHA256SUMS_STAGE2
07f6c25f56f4643c26735cdf07574276ec5fdad72627a7fabe7ed8953600af51  results/dev_freeze_manifest.json
0d07bf1a8d4f5dfa120113ad7bf7f3f36e8e86b7e923b77d6b000ef0ea8284ee  stage2_scorer/scorer_binding.json
d4e85d5c34e6509004b529d26448beeb21c947ab19cacfe46ef2994bb9169836  results/heldout_receipt.json
71ab2196b99352ece3bf411e2fc34ebc654264ff2f1bd48b489e857e574bbbcc  results/heldout_paired_vectors.json
87bc3ecfa05788f49634aab69cfaa9aa0575a45e934e9538bc390e117e23ea39  results/heldout_summary.json
87c2ae5f4136a701fb13c5f682f678db3ae02cf6975f876dfb3b4c813a5322a8  results/heldout_report.md
```

</details>

### [Generalist manifold denoising and fusion](../../03_behavioral_algebra/E_empirical_large_experiments/generalist_manifold_denoising_and_fusion/results/heldout_report.md)

The 864 items span 40 single-hop and 32 composite families with 12 items
each. Seed 41819 resampled families and recomputed the strongest control
in each draw. The intervals below adjust for three contrasts.

- **A passed.** Consensus gained +10.9954 pp [+4.9769, +15.2778] against
  the best overall direct donor. Single-hop items accounted for 86/95 net
  gains (287/480 vs 201/480). On composites alone the best direct donor
  scored 106/384 vs 105/384 for consensus. There is no composite advantage
  for consensus here.
- **B failed.** Handoff gained +5.7292 pp [-3.3854, +12.5000] on composites,
  with 140/384 correct vs 118 shuffled and 112 for the best same-donor
  control. Descriptively, both hops were correct on 121/384 vs 70/384
  shuffled. In the retrospective subset where no donor solved both hops,
  the counts were 35/145 vs 16/145.
- **C passed.** The autoencoder reduced forward KL by +0.0718847 nats
  [+0.0291232, +0.1229230] vs the stronger of the linear secant and
  unchanged midpoint. This tests new items at step 60 on 24 known
  SmolLM2-135M trajectories. Open calibration included later stages.
  Single-hop logic accounted for 70.2% of the gain. Single-hop SQL was
  +0.0887154 nats worse.

On the scored tree run `python -S score_frozen.py replay --verify`.
For a fresh development reproduction run the following in order.

```sh
python bank.py pilot
python bank.py
python capture.py
python development.py
python -S diagnostics.py
python freeze.py
```

<details>
<summary>File digests (SHA-256)</summary>

```text
31ec6930777d0ca1d890f5ea548b63a80d5e3abb2ade89655f480e67cfb8e3ca  SHA256SUMS
aae850d076db7a3e8f08656353cf566592a98b462dee3e401371f7e423345259  stage2_scorer/SHA256SUMS_STAGE2
5de0234d73e0ad9b56e06c76c0628a4e56df89e09054b0fb8fdca57464b040e3  results/dev_freeze_manifest.json
b553baed5b0b8845e22e81b085c56353b59aefd0c6e0db681f9219d5bc041155  stage2_scorer/scorer_binding.json
950ad36903764c1988313ce7efd3d33e26960156d63463ba121cf8ffdef7e335  results/heldout_receipt.json
743b249b9a8dbe2dc926daee592f1abfac0d5bf44b8a49409f1484fda8dd97a4  results/heldout_paired_vectors.json
427b996d97c51c8799cc66f35d4d69fe1ed03df3507873656c29b534c500f0f5  results/heldout_summary.json
1f1fb05a1f55163718a7d9d0c754b7ba5538fef61ba6f408153918601b5a571f  results/heldout_report.md
```

</details>

### [Chunked hypernetwork bakeoff](../../04_weight_decoding/D_reproduced_medium_experiments/unstarved_chunked_hypernetwork_bakeoff/results/heldout_report.md)

The [frozen README](../../04_weight_decoding/D_reproduced_medium_experiments/unstarved_chunked_hypernetwork_bakeoff/README.md) covers Stage 1.
Part A (CIFAR-100) and the trunk-vs-polish comparison remain validation-only.
Part B evaluated the selected HybridTrunk-AnalyticReadout on 16 held-out
math/SQL specializations from three familiar bases, using 96 shared synthetic
sequences. Zero-base means no teacher trunk was supplied. The hybrid used a
learned dense prior, a shared fixed embedding and six extra readout probes.

Mean forward KL was 0.0239396682 nats/token and agreement was 83.1217%.
The unique minimum-cost assignment of the 16 x 16 matrix matched 16/16.
The exact tail 1/16! assumes uniformly exchangeable labels. Within each
base the correct student strictly beat all alternatives in its row
(70/70 comparisons, minimum gap 0.00502778 nats/token). This check is
descriptive. Paired teacher intervals (seed 181) are also descriptive.
KL differences were -0.0189868953 [-0.0227866909, -0.0154067571] vs shuffled
and -0.0570809515 [-0.0594486898, -0.0546366051] vs mean. The protocol
specified no binary held-out gate.

Reproduce development in the recorded environment with the following commands.
The frozen study was clean under Ruff 0.17.7. Ruff 0.14.9 reports E402 at
`stage2_scorer/evaluate_heldout.py:13`.

```sh
export OMP_NUM_THREADS=2
python bridge.py
python diagnostics.py
python teachers.py
python bakeoff.py --pilot
python bakeoff.py
python panel_control.py
python freeze.py
```

<details>
<summary>File digests (SHA-256)</summary>

```text
bab7accac40d0e11368771a03cd32974d432416f1d71c2e6760a8710b20f5c87  SHA256SUMS
a57a8be8958130c0c1bbb00cbc391b81d9b3b9e5a95654385bf8e2cfecfb8d28  stage2_scorer/SHA256SUMS_STAGE2
47d97bf4a4e434730efe4942419525c67c94070db7f7463e71d695e46bad2a50  results/dev_freeze_manifest.json
4184eef0d65631839d14dda15dcd188486f13f83dd266d8fbc3b9f79348eb4ad  stage2_scorer/scorer_binding.json
713b2ea179bb8d08e0437286587b3719c4a39ad1513e68fd7f314932cf74fafc  results/heldout_receipt.json
daed55167fffb5a07a3a7de75aea7213b9c492cc1f54e924d1e1dfa671669dc9  results/heldout_paired_vectors.json
61d2b66a175fc22e3c3e92afaf2aee6d459493560054811240b4f5fd48aec700  results/heldout_summary.json
01d807216bf2dec4b2671d84f1dd9c14bc348ac56b84e727271478c62c3e8628  results/heldout_report.md
```

</details>

## Load, transfer and dense synthesis

Each of these four studies used zero retries and 10,000
bootstrap draws. The [integrity checks](paired.py) authenticate the file maps
(17 load and 21 transfer entries), the synthesis and expansion checksum lists
(28 + 3 and 24 + 4 entries), all receipts and the package sources before
accepting the results. Replay uses frozen observations without running inference.

### [Behavioral superposition load meter](../../02_behavioral_fingerprinting/C_controlled_small_experiments/behavioral_superposition_load_meter/results/heldout_report.md)

**2/3 contrasts passed.** Forty planted teachers of width 16 formed eight
matched seed clusters. The target was log2(M/d). The [paired observations](../../02_behavioral_fingerprinting/C_controlled_small_experiments/behavioral_superposition_load_meter/results/heldout_paired_vectors.json)
retain all five loads per cluster. The bootstrap used seed 302191 and
one-sided Bonferroni bounds.

| Contrast | Estimate | Bound | Decision |
| --- | ---: | ---: | --- |
| A. Combined squared error minus the smaller baseline error per teacher | -1.0929783185 | upper -1.0101530075 | Pass |
| B. Combined drift minus the smaller baseline deviation | -1.8834768763 | upper -1.8641726563 | Pass |
| C. Separation advantage in AUROC | 0 | lower 0 | Fail |

A compared the combined MUAT estimate with participation ratio (PR) and
the validation-selected sparse autoencoder (SAE, TopK 4 at 4x expansion).
It won 30/40 comparisons. In a post-hoc split A was +0.1732 on eight
cluttered low-load teachers (3/8 wins) and -1.4095 on the other 32.
The Jacobian-only ablation had lower mean squared error at every load.
The subset in the last column **includes M/d = 1**.

| Predictor | All R² | All Spearman | R² at M/d >= 1 |
| --- | ---: | ---: | ---: |
| Combined | 0.8400 | 0.9418 | 0.7542 |
| Jacobian only | 0.8869 | 0.9602 | 0.8246 |
| PR | - | - | 0.1543 |
| Selected SAE | - | - | 0.1539 |

Under the tested output-preserving transformations, combined drift rounded
to zero at ten decimals. B took the smaller of PR drift and the maximum SAE
deviation across the original and twin grid relative to the selected original.
PR supplied the minimum on 40/40 teachers (mean 1.8835). Selected SAE drift
was 2.0145 and worst-grid deviation was 2.3730. Grid coefficient of variation
had median 0.7064 and mean 0.7076. Four paired half-load clutter controls
moved mean PR/d from 0.3463 to 0.9793 with zero rounded combined change.
Outputs cannot reveal silent redundancy.

C tied at the ceiling (AUROC 1.0 on 16 clean high-load and eight scarred
low-load teachers). No method established superiority. Adaptation slack
rho = 0.0517 applies to this edit only. Five of six exploratory open profiles
hit the -1.0 calibration floor. None entered confirmation. These data cannot
establish capacity in real checkpoints.

### [Cross-architecture manifold transfer](../../03_behavioral_algebra/E_empirical_large_experiments/cross_architecture_manifold_transfer/results/heldout_summary.json)

**0/3 directional hypotheses supported.** The Transformer-trained predictor failed to improve on unchanged midpoints or raw single seeds on these 36 Mamba trajectories.
Both disadvantages appeared in all 48 generator-family averages. The bank
crossed 130M and 370M with six specializations and three seeds.

| Transfer test | Learned KL | Control KL | Control minus learned (nats) | Adjusted interval |
| --- | ---: | ---: | ---: | --- |
| Forecast, steps 4 and 12 to 20 | 0.003167 | unchanged midpoint 0.002244 | -0.000923314442 | [-0.001077782194, -0.000782709284] |
| Reconstruction, steps 4 and 12 | 0.000656 | raw single seed 0.000244 | -0.000411744628 | [-0.000451206572, -0.000381246548] |

The forecast beat the linear secant (0.004938) and temperature (0.017425)
in aggregate. On open validation SmolLM2's -0.000901 nats used the secant
as reference. Its gain against the unchanged midpoint was -0.000706.
Denoising targeted the inclusive three-seed probability mean.

Four-choice distributions came from byte-normalized continuations conditioned
on labeled probes. The fixed 24-item global panel contained six Python, five
SQL, eight math and five synthetic clinical/register items, with zero logic
or prose items. All six domains entered local evaluation. The 48-family
bootstrap (seed 93431) conditions on this bank. It cannot isolate architecture
as the cause or establish that transfer is impossible.

**Mixed-bank consensus** used known task-domain tags, two prompt variants
and labeled fit calibration across 54 Transformer and 36 Mamba donors.
Routing excluded held-out query labels. Matched byte lengths and balanced
positions give the programmatic length rule 25%. Clinical refers to
synthetic register tasks.

Consensus scored 241/576 (41.84%) against 258/576 (44.79%) for the
Qwen2.5-0.5B register specialist, seed 101. The -2.9514 pp difference
(adjusted [-9.8958, -0.1736] pp) uses an in-sample maximum reselected
on each draw. Holding that winner fixed gave a descriptive 95% interval
of [-7.29, +1.39] pp, crossing zero. Consensus beat 71/90 donors, including
all 36 Mambas. Exploratory accounting attributes nine of the 17 missing
answers to math and five to register tasks.

### [Clean-slate dense Transformer synthesis](../../04_weight_decoding/E_empirical_large_experiments/clean_slate_dense_transformer_synthesis/results/heldout_report.md)

**1/4 gates passed.** Gate 1 found a small mean binary KL improvement with a
polish-to-unpolished PPL cap. Changing the control changed both the fingerprint
and the polish target. The maximum PPL ratio was 1.003579 (fused 1.002412).

| Target | Mean KL | Assigned minus control | Adjusted upper | Relative reduction |
| --- | ---: | ---: | ---: | ---: |
| Assigned | 0.306489 | - | - | - |
| Mean | 0.307466 | -0.000977 | -0.000514 | 0.32% |
| Cyclic | 0.307098 | -0.000609 | -0.000375 | 0.20% |

All five rows of the [cost matrix](../../04_weight_decoding/E_empirical_large_experiments/clean_slate_dense_transformer_synthesis/results/heldout_paired_vectors.json)
independently preferred generated column index 2 (Math). Constraining the
assignment to be one-to-one recovered 2/5 (p = 31/120 = 0.2583). Only 2/5
diagonal costs beat the cyclic alternative. Resampling 72 task families
(seed 87251) conditions on a single Seed D initialization. This offers
little evidence of reliable teacher identification or independence across seeds.

**Removing trunk modulation improved KL.** With the true target retained
for polish, Shared-Prior + True-Polish reached **0.232428** (full minus
this ablation +0.074061). Shuffled-Trunk + True-Polish worsened KL by only
0.000274 to 0.306763. No foreign Pythia-160M transfer interval excluded zero.
The tied pretrained vocabulary stayed fixed. Gains from larger meta-training
populations remain an untested hypothesis.

**Free-form generation collapsed.** In 32 saved 24-token continuations
(24 problems and eight prose prefixes), the full hybrid emitted just two
token IDs under the pinned tokenizer. ID 33 was the digit "1" (494 tokens)
and ID 15442 a nonbreaking space (274 tokens). The shared prior emitted
768 copies of "1". All 23 models scored 0/24 (0/552 total). Eight-passage
WikiText NLL was 10.0336 for the full hybrid, 10.2058 for the shared prior
and 11.6531-16.2740 for specialists. Neither these losses nor the templated
PPL ratios support a fluency claim.

**Gate 2 failed** (R² = -42.4401). This is the held-out test of the frozen
forecast, superseding the future tense in [line 12 of the report](../../04_weight_decoding/E_empirical_large_experiments/clean_slate_dense_transformer_synthesis/results/heldout_report.md#L12).
The 27-cell Seed C fit used scaling penalty 10 and already included 135M.
The nine 135M cells test a new seed (Seed D) at a familiar size. LogDet won
6/9, with paired adjusted upper -0.000333. The test cannot assess unseen-size
extrapolation.

**Gates 3 and 4 failed** on the Seed A/B fused target. Generator and editor
each got 266/576 correct and agreed on 576/576 binary items. Validation
verified constant "1" behavior for Seed C. Seed D correctness vectors
establish zero disagreements but do not identify which digit was emitted.
Linear-GSVD got 305/576 and the best of 20 specialists (C3) got 340/576.

The initial CLI deserialization error (`fc-01MA06NDHEYWXJ9D8B6RTJQ8GB`)
preceded execution and made zero claims. One claimed run
(`fc-01MA06X564C7WCDGVPBD66ANQS`) produced the scores with zero retries.

### [Elastic dense expansion and repacking](../../04_weight_decoding/E_empirical_large_experiments/elastic_dense_expansion_and_repacking_1b_8b/results/heldout_report.md)

**0/5 comparisons passed.** Four-choice scoring used byte-normalized
continuations on 1,200 new items in known templates. The 600 composites
are included in that total and share first-hop primitives with the 600
singles. Final-answer accuracy credits a correct last answer. Both-hop
counts require both predictions to be correct.

| Receiver | Added tensor bytes | All final answers | Composite finals / 600 | Both hops / 600 | General PPL ratio | Technical PPL ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 0 | 289/1200 (24.08%) | 138 | 69 | 1.0000000 | 1.0000000 |
| Repacking | 0 | 319/1200 (26.58%) | 152 (25.33%) | 108 | 1.0571203 | 0.9950881 |
| Widening | +453,033,984 | 287/1200 (23.92%) | 135 | 75 | 1.0000606 | 0.9986806 |
| Deepening | +453,033,984 | 286/1200 (23.83%) | 130 | 75 | 0.9964961 | 0.9987082 |
| Contrastive | +453,033,984 | 290/1200 (24.17%) | 135 | 68 | 1.0000000 | 1.0000000 |
| Cosine | +453,033,984 | 279/1200 (23.25%) | 127 | 62 | 1.0000000 | 1.0000000 |

Repacking replaced slices in 24/24 layers (+0 floats, zero net added slots).
It led receivers descriptively but failed the 1.01 general-prose cap.
A keeps that comparator. Validation-selected widening lost to the stronger
of Base and Repacking by 32/1,200 (-0.026666666667). Equal expansion bytes
measure tensor storage only. Latency was unmeasured. Both expert routers
fired on all 3,600 task rows including counterfactuals and 0/128 in each
templated general and technical prose panel. The contrastive router showed
no specificity advantage.

| Comparison | Difference (pp) | Original lower (pp) | Matched-40 lower (pp) |
| --- | ---: | ---: | ---: |
| A. Widening vs stronger of Base and Repacking | -2.667 | -5.500 | -6.083 |
| B_width. Deepening vs Widening on composites | -0.833 | -3.000 | - |
| B_route. Deepening vs Contrastive on composites | -0.833 | -4.167 | - |
| C. ClusterLCB vs strongest large donor | -1.250 | -4.417 | -4.750 |
| D. Handoff vs strongest same donor or shuffle | -3.333 | -8.500 | - |

The [analysis](../../04_weight_decoding/E_empirical_large_experiments/elastic_dense_expansion_and_repacking_1b_8b/analysis_plan.py)
used one-sided Bonferroni bounds (alpha 0.01 each) and reselected the
strongest comparator per draw. The original analysis resampled 40 single
and 40 composite families separately. B and D used only composites.
A and C also resampled 40 matched family pairs, restarting `Random(329501)`
for each 10,000-draw analysis. All five `passes` values were false. Both
paired supplements and both `robust_pass` values were false.

ClusterLCB used correctness on open fit data. It scored 584/1200 (48.67%)
versus 599/1200 (49.92%) for Qwen2.5-Coder-7B-Instruct. The predicted
first hop chose the downstream question and the template selected the
donor. Handoff scored 266/600 (44.33%) against shuffled 267/600 (44.50%)
and best same donor 286/600 (47.67%). Both-hop counts were 238, 236 and
257 respectively. Of 164 composites no single donor solved on both hops,
handoff solved three and shuffle two, descriptively. The 315 donor switches
are a saved aggregate.

#### Execution and recovery

1. After panel construction, `OfflineModeIsEnabled` stopped the original run
   before inference (`fc-01MA073P3TND80DRSEWWS4ZEMG` /
   `ta-01MA073PANJN3BNQQ7RM8YG8NR`). No prompts or indices were logged or viewed.
2. Modal 1.7.0 input-ID validation stopped `fc-01MA09QT55H1S5YMC4BMHVADRS`
   before reservation with zero claims and zero prompts.
3. Scratch launch `fc-01MA0B00JY9HWA5BXVK5ZBS5JK` never started.
4. The single-use offline-snapshot L40S recovery completed with zero retries
   (`fc-01MA0B5DKTQG591QB1K03Y04SD` / `ta-01MA0B5EKCX848068HV7W98FZR`).

Unified replay runs both commands below, each from its own scored directory.
The original verifier alone cannot attest the recovery identity. The
[sibling receipt](../../04_weight_decoding/E_empirical_large_experiments/elastic_expansion_stage2_recovery_runner/results/heldout_recovery_receipt.json)
has SHA-256 `64e6607fd136a1ae737ab378dc576d63ecb8ee6a4f8696ce713cca7b55d659f6`
and links all four original exports.

```sh
python -S score_frozen.py replay --verify
cd ../elastic_expansion_stage2_recovery_runner
python -S verify_recovery.py \
  --approved-original-binding 73116c096c3fbd2a29409df7706c830694a8154003fad422fb4eba1305e79fb5 \
  --approved-recovery-binding 6b93fc2a913ecf8a05543665f1a0886f6dcc067d0294b42b18d9b0543d896adc \
  --human-authorization human:recovery:ba448c22-72a2-4165-921b-ec8b99913400
```

The original suite passed 12 tests on the scored tree. The recovery suite
passed 86 in an unscored archive of parent `26f76daaeef5`. Its synthetic
reservation fixtures require absent outputs. Running that suite directly on
the scored tree gives 55 failed and 31 passed. Keep the 11/11 pinned recovery
files, live receipts and locks intact and use the parent archive for those tests.

## Held-out Stage 2 results

The five single-use studies below preserve 125 development and 16 scorer checksums plus 20 independently pinned exports. Replay verifies local bytes and recomputes decisions. It cannot audit remote claim stores, establish who authorized a run or repeat private training. Each scorer reserves a claim before protected work. A failed reservation or run provides no permission to retry.

### [Tokenizer boundaries, precision twins and load](../../02_behavioral_fingerprinting/C_controlled_small_experiments/tokenizer_quantization_invariance_and_scale_meter/results/heldout_report.md)

Moving shared bytes across a fixed completion gave zero healed discrepancy versus 1.844807 for naive slicing. The prompt denominator cancels algebraically when four log ratios are centered. This checks fixed strings only. Mean healed paraphrase and frame distances were 0.6565 and 0.3194 of the cross-repository BF16 median. All three methods ranked the correct chat model first on the sole eligible base/chat pair.

| Relative distance to parent | Pythia-410M | Qwen 1.5B base | Qwen 1.5B Instruct | SmolLM2 360M Instruct | Below 5% | Strict retrieval |
|---|---:|---:|---:|---:|---:|---:|
| FP16 | 6.04% | 1.57% | 1.69% | 1.66% | 3/4 | 4/4 |
| int8 | 5.92% | 3.15% | 3.32% | 4.73% | 3/4 | 4/4 |
| NF4 | 23.03% | 19.60% | 36.73% | 35.77% | 0/4 | 3/4 |

NF4 missed the Qwen instruct parent and had median distance 29.40%. Rowwise int8 and blockwise NF4 were dequantized for execution. These are sensitivity tests. No format met both universal thresholds.

The frozen width-16/64 calibration reached zero-shot log2-load R^2 = 0.996219 at width 256 (40 planted teachers, eight matched seeds, five loads). Jacobian and prediction drift were zero under reciprocal value/readout scaling. Real checkpoint load lacks ground truth. The four L40S medians were 18.10, 48.32, 49.49 and 23.43 ms. Each used five synchronized warm measurements after one warmup, excluding loading, tokenization and separate likelihood scoring.

The receipt binds the authorization reference, scorer and three outputs with zero retries. A reference records approval but cannot authenticate its author.

### [Pareto consensus and atlas retrieval](../../03_behavioral_algebra/D_reproduced_medium_experiments/non_diluting_pareto_consensus_under_wild_pollution/results/heldout_report.md)

**3/3 contrasts passed** on simulated four-choice data. Each regime used 100 donors, 90 pollutants and 120 independent families of six questions. Quarantine and clone detection use unlabeled probes. Five-fold route selection uses labeled fit examples. Inference assigns clusters from the prompt alone. Across both regimes all 12 routes selected vertices, giving zero evidence of an interior mixing benefit. Removing the quotient left accuracy unchanged.

- Under pollution, the selected donor tied the reselected oracle at 487/720 (0.000 pp, lower bound 0.000). Prior ClusterLCB scored 450/720 (+5.139 pp for the new rule) and inverse entropy 0/720 (+67.639 pp). Without fallback the simplex scored 485/720.
- With specialists, routing scored 588/720 versus the best single donor's 329/720 (+35.972 pp, lower bound +29.861 pp). Prior routing also scored 588/720. The bootstrap reselects the best donor on each of 10,000 paired family draws.
- On one synthetic power-law graph of 160,000 vectors, centered Quotient-HNSW recovered 9,927/10,000 strict IDs (Recall@10 0.9927, query lower bound 0.9891) versus 9,866/10,000 raw. Ranks 10 and 11 contained identical vectors for 43/1,000 queries. Median single-query latency was 2.567 ms and p99 was 68.73 ms. Construction, loading and exact reference search are excluded. Resampling queries cannot quantify graph-to-graph variation.

The receipt stores the authorization digest, nonce, seed, binding and three output hashes. Zero retries come from the pinned scorer. Offline checks rebuild clusters and routes and resample the recorded hits and times. They do not reconstruct the private graph or retime hardware.

### [Trust-region repacking and SwiGLU widening](../../04_weight_decoding/E_empirical_large_experiments/trust_region_repacking_and_superposition_net2wider_1b_3b/results/heldout_report.md)

**0/3 contrasts passed** on SmolLM2-1.7B-Instruct. All six fitted arms had zero initial drift on the receiver probe and used 117,568 padded fit tokens. The 48 families reuse arithmetic operations across 480 new pairs. Superposition-Net2Wider raised accuracy from 408/960 to 533/960 (+13.02 pp), joint hits from 110/480 to 185/480 and solves from 27/48 to 34/48. General perplexity ratio was 0.979793.

Forcing 256 tokens despite natural stopping points measures post-answer repetition. Duplicate four-grams rose from 48.33% to 60.17% on 48 problem rollouts while falling from 15.42% to 11.66% on six prose prefixes. Across all 54, projected arms drifted +5.79 to +10.11 pp against a +1 pp cap. This stress test cannot establish ordinary conversational collapse.

| Frozen comparison | Gain (pp) | Exact 99% lower count | Decision |
|---|---:|---:|---|
| A, trusted repack vs base | +6.98 | 35/960 | Fail on repetition |
| B, selected widening vs cold | +4.17 | 15/960 | Fail on repetition |
| B, selected vs lowest load | +0.52 | -13/960 | Fail on gain and repetition |
| C, solves vs base | +14.58 | -1/48 | Fail on gain and repetition |
| C, final choices vs base | +18.12 | 56/480 | Fail on repetition |

Both the frozen float analysis and [integer adjudication](trust_region_exact_adjudication.py) use 10,000 draws of 48 paired families. Lowest load solved 38/48 versus 34/48 for the validation selection, a descriptive result only. The local channel-mask gradient chose blocks (23,19,11,10,12,15). The separate MLP/residual response ratio suggests (0,1,23,7,8,10). These measure different sensitivities.

The claim links task, call, input, approval reference and binding. The binding fixes zero retries. The sealed-only test `test_freeze` asserts no exports exist. Replay checks the scored tree without deleting any export.

### [Procrustes pinning and teacher count](../../04_weight_decoding/D_reproduced_medium_experiments/procrustes_gauge_pinning_and_teacher_scaling_law/results/heldout_report.md)

**1/3 contrasts passed.** Mode A uses teacher 0 as a fixed chassis with behavioral loss. Mode B and Unpinned add weight regression to aligned and raw weights respectively, with no external base. Prior is polished teacher 0. All arms see true-target repair data. Procrustes twins changed by at most 3.69e-14 in FP64. The separate probe section reached 5.28e-14 on open validation.

- A passed at 512 fit teachers. Forward KL was 1.080077 versus 4.034762 Prior and 1.771164 Shuffle. Both A and Prior matched 64/64 uniquely, with only 21/64 and 2/64 strict row wins. Shuffle matched 0/64 globally and 64/64 within domain. The [integer assignment check](procrustes_unique_assignment_adjudication.py) found global gaps of 48,055,232, 140,366,793 and 31,947 nanonats respectively. All eight within-domain optima were unique in each arm.
- B failed. Mode B KL 1.056159 exceeded Unpinned 1.022438 (paired difference +0.033721, upper +0.051905). The 16, 64 and 256 fit sizes forecast 1.016546 at 512. The three-point crossover N* = 2.13 lies below the measured range and remains descriptive.
- C failed. A solved 440/1,024 against Unpinned 1,008/1,024 and B 1,020/1,024. Selection for KL did not select the best solver. The external prose audit covered open teachers only. All 544/544 exceeded 1.8 nats/byte, so low in-generator NLL supplies no external fluency evidence.

The hierarchical bootstrap resamples eight domains then teachers 10,000 times. The receipt links binding, paired vectors and derived files. The binding fixes zero retries. The public receipt alone does not identify the approving person or prove external lock state.

### Probe observability and shape-conditioned decoding

**0/4 frozen gates passed** in the [probe observability test](../../04_weight_decoding/D_reproduced_medium_experiments/any_architecture_probe_observability_decoder/results/heldout_report.md). The 32 users and 32 foreign donors faced shared prompts with recurring rules. Transfer covered one unseen synthetic Transformer structure (7 layers, width 144, feed-forward width 400, 6 query heads, 3 KV heads, vocabulary 576). This gives no universal architecture guarantee.

1. **Precision.** FP32 execution met the broader 1e-6 goal in 0/64 models, the original 1e-5 limit in 45/64 and the revised 5e-5 limit in 64/64 (maximum 4.196e-5). All 64 models met both frozen FP64 thresholds for execution (`< 1e-12`, maximum 1.279e-13) and round-trip inverse error (`< 1e-12`, maximum 1.117e-13). Gate 1 failed because only 61/64 met the separate 2e-6 storage limit for FP32-rounded weights executed in FP64 (maximum 3.860604e-6).
2. **Scarce output.** Pooled KL was 1.004892 versus 0.723357 native. None of four paired upper bounds cleared zero. The raw control also changes the matching loss.
3. **Unseen output.** Pooled and the Mean shape prior produced the same complete permutation, including every error (20/32 each, paired p = 1.0). Strict row wins were 4 versus 3. Unique assignment gaps were 0.002092 versus 0.001255 total KL. Every transfer arm used true-target readout polish, so the matches cannot be attributed to fingerprint conditioning. The frozen fixed-point null permutes across rules. The descriptive within-rule tail was 18,048/110,075,314,176 (p = 1.640e-7). Paired correctness tests assume exchangeability despite one-to-one coupling. Pooled rollouts passed 0/32 times. Fifteen distinct sequences from one prefix and a printability/diversity screen establish no fluency.
4. **Editing.** Alignment improved donor KL from 1.873678 to 1.838370 and accuracy from 32.62% to 33.89% against the unedited user. Upper bounds failed for donor KL versus raw editing (+0.007006), original-rule NLL retention (+8.268% against 2%) and prose versus replacement (+0.560275). Zero edits bypass computation. For nonzero edits, damped ridge polish after restoring native coordinates admits 0.0464 gauge drift. The package applies optional polish in canonical coordinates before undoing the frame.

**Exploratory evidence.** Matched versus shuffled conditioning improved scarce KL before polish (upper bound -0.040101), but the advantage disappeared after polish (+0.003651). Neither unseen intervention cleared zero (+0.125237 before and +0.031003 after). Refinement changes compute, capacity and objectives together. The frozen bounds use 10,000 paired draws at one-sided alpha 0.0025.

The [35 public Lean theorems on gauge and block geometry](../../04_weight_decoding/B_theory) use exact arithmetic. For the [probe section](../../04_weight_decoding/B_theory/WeightDecoding/ProbeSection.lean), supply a positive-diagonal QR of the **square**, covariant probe cross-matrix. A one-dimensional identity embedding, unit probe and unit observation give cross-matrix 1 at depth zero, so the hypotheses have an instance. This establishes neither rank for a particular panel nor numerical stability. The global orthogonal frame leaves the readout unchanged. Rounding and tying the readout to the embedding require separate checks.

The 34 development and three scorer entries remain sealed. The receipt binds authorization, input, vectors and summary. The scorer binding fixes zero retries. Replay pins the report separately and recomputes unique 32 by 32 assignments for all six arms.
