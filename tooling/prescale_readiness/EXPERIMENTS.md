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

## Study index

Each row links to the study under its pillar. C denotes a controlled test, D a reproduction and E a larger evaluation. Numbers in the version column refer to the original distribution or, where marked, the study protocol. Historical refinement and editing packages now ship with weight decoding. The [concept tree](../../CONCEPTS.md) defines the node IDs. Accuracy differences are proportions unless marked pp (percentage points). KL is forward KL in nats. PPL ratios compare against the unchanged receiver.

**Full paired** means the saved observations support resampling at the stated unit. **Task-family** enumerates changes of task mix. **Aggregate + digest** checks published totals, bindings and file identities. An external tensor digest identifies a remote artifact whose bytes are unavailable here. **Report** points to evidence outside this CLI. **Check** denotes a standalone numerical test. A development result never counts as a held-out verdict.

### 02 Behavioral fingerprinting

| Study | Version and nodes | Evidence and scope | Replay |
| --- | --- | --- | --- |
| C [Output permutation](../../02_behavioral_fingerprinting/C_controlled_small_experiments/output_permutation.py) | 0.5.0 workspace, O2A O2B | Invariance to output reordering on synthetic logits. No transfer endpoint. | Check |
| D [ProbeX](../../02_behavioral_fingerprinting/D_reproduced_medium_experiments/probex/) and E [cross precision](../../02_behavioral_fingerprinting/E_empirical_large_experiments/cross_precision.py) | 0.1.0-0.3.0 study, O2A O3E | Model-J, 160 fresh checkpoints. FP32 ResNet-to-DINO and reverse macro ROC-AUC 0.9311 and 0.9099 vs 0.5046 and 0.4998. NF4 ResNet-to-DINO fell to 0.5099. | Report |
| E [Yoneda atlas](../../02_behavioral_fingerprinting/E_empirical_large_experiments/yoneda_atlas/) | 0.2.0, O2D O3E | 63 held-out conditions, pooled Spearman 0.0392 vs size 0.0608. Partial R² -0.1659. Family rankings did not transfer. | Report |
| E [Probe saturation](../../02_behavioral_fingerprinting/E_empirical_large_experiments/probe_saturation/) | 0.4.0, O2A O3E | At 512 observations grouped accuracy R² -0.07911 on 200 models and -0.09581 on 120 parents. Both inconclusive. | Grouped folds and spectra |
| E [Readout search](../../02_behavioral_fingerprinting/E_empirical_large_experiments/probe_hillclimb_v2/) | 0.4.0, O3E O4E | Nested development R² on 12 families, accuracy -0.008392, relative loss -0.033765, item contrasts 0.866400. | Nested selection |
| E [Joint channels](../../02_behavioral_fingerprinting/E_empirical_large_experiments/probe_multichannel_joint_v2/) | 0.4.0, O2A O4E | Four reserved families, full / deduplicated open-domain R² 0.998062 / 0.993868. Relative profile R² -0.993794 / -3.046382. All reserved accuracy R² negative. | Frozen readouts |
| E [Relative normalization](../../02_behavioral_fingerprinting/E_empirical_large_experiments/probe_relative_normalization_v3/) | 0.4.0, O3E O4E | Reused families. Selected R² 0.927344 / 0.860239 vs raw 0.918144 / 0.887027. No consistent advantage. | Nine readouts per cohort |
| E [Shared lexical observations](../../02_behavioral_fingerprinting/E_empirical_large_experiments/cross_tokenizer_dense_observables/results/heldout.md) | 0.5.0, O3I O4G O4H | Study 3. Rank 8, +0.046875, interval crosses zero. | Full paired, 256 items |

The [confirmation guide](../../02_behavioral_fingerprinting/E_empirical_large_experiments/README.md) gives the ProbeX driver. The [original panel](../../02_behavioral_fingerprinting/E_empirical_large_experiments/probe_saturation/panel.json) gives each collection attempt's repository and 40-character revision. The [weight-free fixtures](../../02_behavioral_fingerprinting/E_empirical_large_experiments/fixtures/) retain the data needed for the historical calculations. The [open-text bank](../../02_behavioral_fingerprinting/behavioral-fingerprinting/src/behavioral_fingerprinting/open_texts.json) has SHA-256 `dc40b484de506309f66f9f3e483a105dbed9508dca41179e6184768b4be112ef`. The [completion manifest](../../02_behavioral_fingerprinting/E_empirical_large_experiments/fixtures/multichannel_200_manifest.json) records `complete_2b.json` SHA-256 `2f55793135c02bbf8f46819cd6ca8308304314c7016f562fc7b247a5c6accf14`.

### 03 Behavioral algebra

| Study | Version and nodes | Evidence and scope | Replay |
| --- | --- | --- | --- |
| C [Specialists and secants](../../03_behavioral_algebra/C_controlled_small_experiments/specialist_pareto_and_secant/results/heldout.md) | Refinement 0.1.1, O3F O4E | Eight-block dual regressed on 16/16 home comparisons. Raw gamma 2 KL 0.851343 vs unchanged 4L 0.183378. Four cohorts and four depth seeds. | Cohort regrets and paired depths |
| D [Weight merge controls](../../03_behavioral_algebra/D_reproduced_medium_experiments/README.md) | Refinement 0.2.0, O2E O4E | Embedded in E1. Linear 0.385417 and TIES 0.203125 vs routed 0.854167. The routed target can call several contributors. | E1 controls |
| E1 [Cross-family synthesis](../../03_behavioral_algebra/E_empirical_large_experiments/cross_family_llm_synthesis/results/heldout.md) | Refinement 0.2.0, O3C O3F O4E | All three adjusted tests missed on 192 questions. See intervals below. | Full paired, items |
| E [Cluster routing and scale flow](../../03_behavioral_algebra/E_empirical_large_experiments/label_free_lcb_and_post_emergence_flow/results/heldout.md) | 0.3.0, O3F O3J | Study 2. Prompt routing passed. Damped 7B forecast lost to unchanged 3B. | Aggregate + digest |
| E [Compact anchors and verifier](../../03_behavioral_algebra/E_empirical_large_experiments/compact_anchor_and_verifier_purification/results/heldout.md) | 0.2.0, O3F O4E | Study 8. All three lower bounds were at or below zero. | Full paired, 64 orbits |

**E1 decision intervals.** The routed target minus best specialist was -0.0208333333 (paired 95% [-0.0520833333, 0.0052083333], adjusted [-0.0572916667, 0.0104166667]). The cyclic receiver minus base was +0.0052083333 ([-0.0260416667, 0.0364583333], adjusted [-0.0312500000, 0.0416666667], PPL 1.0064399965). Temperature minus directional KL at 1.4B was +0.0073759960 ([0.0010727639, 0.0144364685], adjusted [-0.0001253667, 0.0160134968]). Only the marginal interval excluded zero for the last contrast.

### 04 Weight decoding and editing

| Controlled study | Version and nodes | Held-out finding or purpose | Replay |
| --- | --- | --- | --- |
| [Adapter reconstruction](../../04_weight_decoding/C_controlled_small_experiments/adapter_reconstruction.py) and [preserved subspace](../../04_weight_decoding/C_controlled_small_experiments/preserved_subspace.py) | 0.7.0 workspace, O2B O3G | Factorized vs dense update MSE and the projector for a known spectrum. | Checks |
| [Planted tree](../../04_weight_decoding/C_controlled_small_experiments/planted_resolution_tree/results/heldout_summary.json) | Refinement 0.1.1, O3B O4B | Dual interaction -0.0033339004 MSE, 95% [-0.0058395048, -0.0010191507]. One seed and unequal enabled capacities. | Full paired, 32 teachers |
| [Query pools](../../04_weight_decoding/C_controlled_small_experiments/query_pool_decoupling/results/heldout.md) | Refinement 0.1.1, O3E O4E | Disjoint minus reuse +0.009294812 KL, descriptive 95% [-0.003423893, 0.022270426]. Eight overlapping tasks. | Full paired, tasks |
| [Schedule and chunking](../../04_weight_decoding/C_controlled_small_experiments/schedule_and_chunking_matrix/stage2_scorer/results/heldout.md) | Refinement 0.2.0, O3C O4C | Three sweeps minus greedy -0.0200320 MSE, 95% [-0.0222693, -0.0178800]. Joint ridge 0.1929850 beat cyclic 0.2006599. | Full paired, 16 subjects |
| [Co-scaling and symmetry](../../04_weight_decoding/C_controlled_small_experiments/coscaling_and_symmetry_stress_matrix/results/heldout.md) | Frozen dual ridge source, O3H O4A | Study 1. Allocation passed, gauge comparison missed. | Full paired, 32 teachers |
| [LoRA synthesis](../../04_weight_decoding/C_controlled_small_experiments/transformer_lora_synthesis/) | 0.5.0, O2F O4E | SVD minus base +4.48718 nats/byte. Conditional prefix 2.17539 vs base 2.51971, better on two of four domains. | Frozen scores |
| [LoRA abstention](../../04_weight_decoding/C_controlled_small_experiments/transformer_lora_hillclimb_v2/) | 0.5.1, O3D O4C | Checked ridge minus base +1.42652 disjoint and +0.59160 compositional nats/byte. Both lost. | Seed and unit means |
| [Conic multitoken](../../04_weight_decoding/C_controlled_small_experiments/transformer_lora_conic_multitoken_v3/) | Study 0.5.2, O3E O4E | Six steps minus base -0.37918 disjoint, +0.13561 compositional nats/byte. Only unit conversion gained on disjoint tasks. | Seed and unit means |
| [Secant KL](../../04_weight_decoding/C_controlled_small_experiments/transformer_lora_secant_kl_v4/) | Study 0.5.3, O3F O4C | Refined minus linear +0.088454 disjoint, -0.283083 compositional nats/byte on reused panels. | Seed and unit means |
| [410M scale gate](../../04_weight_decoding/C_controlled_small_experiments/transformer_lora_scale_gate_410m_v5/) | Study 0.6.0, O4E | Locked loss 1.723252 to 1.607325, both 5/256 exact. Selected loss 1.389223, only 2/256 exact. | Seed and unit means |
| [Multi-block edits and merges](../../04_weight_decoding/C_controlled_small_experiments/multiblock_editing_and_merging/) | Editing 0.4.0, O3G O4F | At 32 edits, sequential vs single strict flips 27 vs 25 on Pythia and 21 vs 6 on SmolLM2 (+46.9 pp, 95% [25.0, 65.6]). Sequential PPL 1906.89 and 510.7. | Paired omission records |
| [Collateral controls](../../04_weight_decoding/C_controlled_small_experiments/multiblock_collateral_hillclimb_v2/RESULTS.md) | Editing 0.5.0, O3G O4F | Reused panel, combined strict 29/32 and 22/32, paraphrase 8/64 and 12/64, PPL 142.36 and 55.50. | Paired omission records |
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
| E [Scratch follow-up](../../04_weight_decoding/E_empirical_large_experiments/from_scratch_hillclimb_v2/) | 0.5.0, O3D O4C | 36.54%, 0.83521 KL. Change vs SANE -0.32364 [-0.35499, -0.29302]. Augmented minus strict +0.00148 [-0.00401, 0.00604] on residual tasks. | 320 rows, 40,320 assignments |
| E [Dense Qwen fine-tunes](../../04_weight_decoding/E_empirical_large_experiments/llm_weight_decoding/) | Study 0.1.0-0.2.1, O3A O4E | Five held-out checkpoints, behavioral R² -7.0018 and reconstruction cosine 0.01373. No decoder passed the synthesis gate. | Report |
| E [Yoneda decoding](../../04_weight_decoding/E_empirical_large_experiments/yoneda_decode/) | 0.3.0, O2D O2F | ViT to ResNet-18 56.8375% on unseen ten-way tasks. Pythia held-out teachers averaged 25.13% on four choices. Weak symbolic transfer. | Report |
| E [Yoneda grafting](../../04_weight_decoding/E_empirical_large_experiments/yoneda_graft/) | Study 0.1.0, O2D O4E | Whisper retrieval 157/200 after 128 anchors. All hits came from calibration-present words. | Report |
| E [72M forecast](../../04_weight_decoding/E_empirical_large_experiments/zero_base_probe_scaling_law/results/heldout.md) | Study-local law, O3H O4G | Study 4. Pooled R² 0.707342, all within-channel R² negative. | 60 forecasts and task-family |
| E [Coupled GSVD](../../04_weight_decoding/E_empirical_large_experiments/coupled_multilayer_gsvd_decoding/results/heldout.md) | 0.7.0, O3D O4G | Study 5. +0.171875 for native vs cyclic on reused questions. | Aggregate + digest |
| E [Routed blocks and beam](../../04_weight_decoding/E_empirical_large_experiments/routed_block_growth_and_subspace_beam/results/heldout.md) | 0.6.0, algebra 0.2.0, O3C O4I | Study 6. Both primary tests passed. | Full paired, 256 items |
| E [SSM transfer and recursion](../../04_weight_decoding/E_empirical_large_experiments/cross_paradigm_ssm_transformer_and_recursion/results/heldout.md) | 0.6.0, algebra 0.2.0, O3C O4E | Study 7. Neither test passed. | Full paired, 256 items |
| E [Five-domain bridge](../../04_weight_decoding/E_empirical_large_experiments/orthogonal_1b_8b_bridge_gate/) | 0.7.0, algebra 0.3.0, fingerprinting 0.5.0, O3J O4G O4H | Study 9. Seven extra correct answers for routing, 0 / 3 gates passed. | Full paired, 375 items |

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
python -m tooling.prescale_readiness legacy-layout -- python -m pytest -q \
  03_weight_decoding/C_controlled_small_experiments/transformer_lora_hillclimb_v2 \
  04_weight_editing/C_controlled_small_experiments/relation_frame_paraphrase_v4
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

In addition to the nine studies above, replay checks the six earlier studies in behavioral algebra and weight decoding, their checksum
lists, pinned source trees, freeze digests and start receipts. It recomputes
the teacher interaction and sign swaps, task means and disjoint-pool contrast,
specialist regrets and paired depth contrasts. The bootstrap uses the original
CPU generators. Replay reads saved observations without loading weights or
dispatching scoring. See the [study tables](../../04_weight_decoding/README.md).

## Behavioral fingerprinting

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

## Clean-Slate Hypernetwork, Superposition and Elastic Dense Studies

Controlled, medium-scale and large-scale studies on this branch will extend
offline replay without a `.git` directory as each study completes its
single-use held-out evaluation.
