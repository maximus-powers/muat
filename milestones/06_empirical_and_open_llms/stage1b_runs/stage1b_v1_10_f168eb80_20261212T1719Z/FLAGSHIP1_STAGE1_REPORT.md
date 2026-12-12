# Flagship 1 Stage-1B Empirical Report (`v1.7`): `MUAT-Atlas` ($\Phi$) & Unified `Hyper-TANGENT` ($\Psi$)

- **LLM Evaluation Panel Sample Size:** `n=64 per sub-benchmark (640 total held-out items across 10 open benchmarks)` (`LiveCodeBench-PublicIO-64`, `HumanEval-OfficialCheck-64`, `MBPP-TestList-64`, `TheoremQA-64`, `MATH-500-64`, `GSM8K-64`, `MMLU-Pro-64`, `ARC-Challenge-64`, `IFEval-64`, `BBH-64`; 1,000-draw hierarchical 4-pillar `0.25 x 4` paired bootstrap 95% CIs)
- **Vision Evaluation Panel Sample Size:** `n=256 test images per domain (768 clean test images + 15 CIFAR-C corruptions)`
- **Atlas Coverage & Lineage Provenance (`v1.5` `Items 2, 3`):** `193` measured Stage-1 nodes (`<= 2.0B`, `191` `VERIFIED_DECLARED_OR_CANONICAL_LINEAGE` + `2` `UNDECLARED_UPSTREAM_ANCESTRY_SINGLETON` across `67` connected lineage components, `0` cross-fold parent->child edges) + `45` Stage-2 metadata-only frontier schema slots = `238` total nodes in `muat_hf_atlas.json`
- **4-Role Data Split, Wave-1 Shard Freeze Binding, & Contamination Firewall (`v1.5` `Item 1`):** `P_enc` overlaps = `0`, `D_kl_train/val` overlaps = `0`, `D_eval_benchmark` items accessed during Wave-1/Wave-2 training or $z^*$ freeze = `0`
- **INT8 Execution Mode:** `dequantized_bf16_simulation_exact_int8_grid` (`UnmergedQuantizedAdapterLinear/Conv2d` factored `O(r(d_out + d_in))` streaming evaluation; isolated `block_network=True, secrets=[], volumes={}` CPU code judge)
- **Human Publication Gate:** `0` public Hugging Face uploads; standalone `BF16` `model.safetensors` + `config.json` and `INT8` QLoRA-stable artifacts staged strictly on private Modal Volume `muat-flagship1-hyper-decoder`.

## 1. Leave-One-Family-Out (`LOFO`) 4-Pillar Linear Geometry (`n=64 per sub-benchmark (640 total held-out items across 10 open benchmarks)`)

Features standardized strictly inside each training fold (`0` test-fold leakage):

| Predictor / Baseline | Composite R^2 | 95% CI Low | 95% CI High | Spearman rho | Composite MAE |
|---|---|---|---|---|---|
| MUAT-Atlas z (10-D Behavioral) | -1.1130 | -2.5276 | -0.4434 | 0.1018 | 0.1095 |
| ProbeX Spectral SVD (16-D) | -6.4002 | -14.1966 | -2.2521 | 0.1779 | 0.1768 |
| DSProbe Neuron Moments (16-D) | -49.7304 | -135.5878 | -12.1510 | -0.0089 | 0.3608 |
| ProbeX + DSProbe Combined (32-D) | -140.3722 | -395.5816 | -29.1177 | 0.2559 | 0.6524 |
| log10(N_params) Scale-Only | -0.0942 | -0.4622 | 0.0429 | -0.0397 | 0.0783 |
| Chance (Training-Fold Mean) | -0.0748 | -0.3375 | -0.0270 | -0.3380 | 0.0776 |
| Chance (Training-Fold Permutation) | -1.3968 | -4.3717 | -0.1227 | -0.0247 | 0.1047 |

## 2. Continuous-Spectrum Effective Rank (`B_eff`) & Column-Pivoted QR Continuous-Simplex Probe Leverage

- **Global Spectrum:** `d_z(95%)` = `33`, `B_eff(95%)` continuous = `32.7903`, `B_eff_PR` = `8.5680`, `B_eff_Shannon` = `72.1559`, `B_eff_Energy` = `19.1297`

| Probe Budget P_sub | QR logdet(G) | Random logdet(G) | QR kappa_2 | Random kappa_2 | QR Synthetic Simplex R^2 | Random Synthetic Simplex R^2 | QR Real-Model Transfer R^2 | Random Real-Model Transfer R^2 |
|---|---|---|---|---|---|---|---|---|
| 16 | 14.7912 | 2.2755 | 4.662 | 8.818 | 0.9983 | 0.9860 | 0.2955 | 0.2210 |
| 32 | 18.3813 | 9.1742 | 3.389 | 5.697 | 0.9989 | 0.9955 | -0.0939 | 0.1199 |
| 64 | 21.5721 | 15.1775 | 2.992 | 3.791 | 0.9994 | 0.9983 | -1.3167 | -0.4813 |
| 128 | 24.2913 | 21.7046 | 2.860 | 3.134 | 0.9995 | 0.9993 | -7.5003 | -8.6530 |

## 3. Post-Training Pairwise Principal Angles (`[0, 90]` deg) & Signed Directional Angles (`[0, 180]` deg)

| Origin Backbone | Shift Pair | Principal Angle [0,90] (deg) | Signed Angle [0,180] (deg) | Signed Cosine |
|---|---|---|---|---|
| Qwen/Qwen2.5-1.5B | Coder-1.5B-Instruct vs Instruct-1.5B | 17.18 | 17.18 | 0.9554 |
| Qwen/Qwen2.5-1.5B | Coder-1.5B-Instruct vs Math-1.5B-Instruct | 56.38 | 123.62 | -0.5536 |
| Qwen/Qwen2.5-1.5B | Coder-1.5B-Instruct vs R1-Distill-1.5B | 26.24 | 153.76 | -0.8970 |
| Qwen/Qwen2.5-1.5B | Instruct-1.5B vs Math-1.5B-Instruct | 68.50 | 111.50 | -0.3665 |
| Qwen/Qwen2.5-1.5B | Instruct-1.5B vs R1-Distill-1.5B | 19.88 | 160.12 | -0.9404 |
| Qwen/Qwen2.5-1.5B | Math-1.5B-Instruct vs R1-Distill-1.5B | 58.73 | 58.73 | 0.5191 |
| Qwen/Qwen2.5-1.5B-Instruct | Coder-1.5B-Instruct vs Math-1.5B-Instruct | 36.35 | 143.65 | -0.8054 |
| Qwen/Qwen2.5-1.5B-Instruct | Coder-1.5B-Instruct vs R1-Distill-1.5B | 31.07 | 148.93 | -0.8565 |
| Qwen/Qwen2.5-1.5B-Instruct | Math-1.5B-Instruct vs R1-Distill-1.5B | 45.93 | 45.93 | 0.6956 |
| Qwen/Qwen2.5-0.5B | Coder-0.5B-Instruct vs Instruct-0.5B | 66.47 | 66.47 | 0.3993 |

## 4. Regime A — Within-Backbone Multi-Skill Behavioral Composition via Unified Hyper-TANGENT

Evaluated on `n=64 per sub-benchmark (640 total held-out items across 10 open benchmarks)` (`0` specialist weights passed to `decode_layer` at decode time; standalone `BF16` `model.safetensors` reloaded with `0` PEFT imports):

| Backbone Origin | Method / Variant | Coding | Science & Math | General Knowledge | Knowledge Work / IF | AA-Mirror Composite | 95% CI Low | 95% CI High |
|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen2.5-1.5B-Instruct | Origin z=0 (Unedited) | 0.2083 | 0.0312 | 0.3906 | 0.2969 | 0.2318 | 0.2012 | 0.2630 |
| Qwen/Qwen2.5-1.5B-Instruct | Coder Specialist (1.5B) | 0.4062 | 0.0260 | 0.0781 | 0.3750 | 0.2214 | 0.1940 | 0.2481 |
| Qwen/Qwen2.5-1.5B-Instruct | Math Specialist (1.5B) | 0.1354 | 0.0156 | 0.0625 | 0.1406 | 0.0885 | 0.0677 | 0.1139 |
| Qwen/Qwen2.5-1.5B-Instruct | DeepSeek-R1-Distill Specialist (1.5B) | 0.0000 | 0.0000 | 0.0000 | 0.1250 | 0.0312 | 0.0176 | 0.0449 |
| Qwen/Qwen2.5-1.5B-Instruct | Hyper-TANGENT BF16 Standalone | 0.0625 | 0.0052 | 0.2500 | 0.2266 | 0.1361 | 0.1107 | 0.1615 |
| Qwen/Qwen2.5-1.5B-Instruct | Hyper-TANGENT INT8 Unmerged QLoRA | 0.0729 | 0.0052 | 0.2578 | 0.2031 | 0.1348 | 0.1081 | 0.1608 |
| Qwen/Qwen2.5-1.5B-Instruct | Hyper-TANGENT INT8 Fixed-Scale Merged | 0.0417 | 0.0104 | 0.2656 | 0.2812 | 0.1497 | 0.1224 | 0.1784 |
| Qwen/Qwen2.5-1.5B-Instruct | Ablation 1 (Raw-Factor MSE) | 0.2188 | 0.0208 | 0.3828 | 0.3516 | 0.2435 | 0.2116 | 0.2767 |
| Qwen/Qwen2.5-1.5B-Instruct | Ablation 2 (M2 Balanced-SVD MSE Only) | 0.0000 | 0.0052 | 0.0312 | 0.0703 | 0.0267 | 0.0143 | 0.0404 |
| Qwen/Qwen2.5-1.5B-Instruct | Ablation 3 (Single-Modality Decoder) | 0.0000 | 0.0000 | 0.0000 | 0.0234 | 0.0059 | 0.0000 | 0.0137 |
| Qwen/Qwen2.5-1.5B-Instruct | Task Arithmetic | 0.0000 | 0.0000 | 0.0000 | 0.0391 | 0.0098 | 0.0020 | 0.0176 |
| Qwen/Qwen2.5-1.5B-Instruct | TIES-Merging | 0.0000 | 0.0000 | 0.0000 | 0.0391 | 0.0098 | 0.0020 | 0.0195 |
| Qwen/Qwen2.5-1.5B-Instruct | DARE-TIES | 0.0000 | 0.0000 | 0.0000 | 0.0312 | 0.0078 | 0.0020 | 0.0156 |
| Qwen/Qwen2.5-1.5B-Instruct | Naive Factor Averaging | 0.0000 | 0.0000 | 0.0000 | 0.0391 | 0.0098 | 0.0020 | 0.0195 |
| Qwen/Qwen2.5-0.5B-Instruct | Origin z=0 (Unedited) | 0.1250 | 0.0052 | 0.0781 | 0.2266 | 0.1087 | 0.0866 | 0.1328 |
| Qwen/Qwen2.5-0.5B-Instruct | Coder Specialist (0.5B) | 0.1302 | 0.0052 | 0.0859 | 0.2734 | 0.1237 | 0.0996 | 0.1484 |
| Qwen/Qwen2.5-0.5B-Instruct | Hyper-TANGENT BF16 Standalone | 0.0000 | 0.0000 | 0.0000 | 0.0703 | 0.0176 | 0.0078 | 0.0293 |
| Qwen/Qwen2.5-0.5B-Instruct | Hyper-TANGENT INT8 Unmerged QLoRA | 0.0000 | 0.0000 | 0.0000 | 0.0703 | 0.0176 | 0.0078 | 0.0293 |
| Qwen/Qwen2.5-0.5B-Instruct | Hyper-TANGENT INT8 Fixed-Scale Merged | 0.0000 | 0.0000 | 0.0078 | 0.0625 | 0.0176 | 0.0078 | 0.0293 |
| Qwen/Qwen2.5-0.5B-Instruct | Ablation 1 (Raw-Factor MSE) | 0.1250 | 0.0156 | 0.0625 | 0.2656 | 0.1172 | 0.0938 | 0.1419 |
| Qwen/Qwen2.5-0.5B-Instruct | Ablation 2 (M2 Balanced-SVD MSE Only) | 0.0000 | 0.0000 | 0.0000 | 0.0312 | 0.0078 | 0.0020 | 0.0156 |
| Qwen/Qwen2.5-0.5B-Instruct | Ablation 3 (Single-Modality Decoder) | 0.0000 | 0.0000 | 0.0000 | 0.0625 | 0.0156 | 0.0059 | 0.0273 |

## 5. Regime B — Zero-Shot Unseen-Architecture Behavioral-Jacobian Transfer via Unified Hyper-TANGENT

Evaluated on `n=64 per sub-benchmark (640 total held-out items across 10 open benchmarks)` (`0` target-architecture specialist checkpoints exist or are touched; parameter-space merging is structurally `N/A`). Under the frozen primary `HyperTangentUnifiedDecoder` design, Wave-2 specialist supervision updates `arch_emb` rows `[2, 3, 5]` (`vit_deit`, `bert_encoder`, `qwen2_causal`), whereas `arch_emb` rows `4` (`llama_smollm_falcon_olmo_pythia`) and `6` (`qwen3_qknorm_causal`) receive **no specialist training** and remain at deterministic initialization during Regime-B zero-shot transfer:

| Unseen Target Arch | Method / Variant | Merge Applicability | Coding | Science & Math | General Knowledge | Knowledge Work / IF | AA-Mirror Composite |
|---|---|---|---|---|---|---|---|
| Qwen/Qwen3-1.7B | Origin z=0 (Unedited) | STRUCTURALLY_NA_ZERO_TARGET_ADAPTERS | 0.3542 | 0.0625 | 0.2891 | 0.5781 | 0.3210 |
| Qwen/Qwen3-1.7B | Hyper-TANGENT BF16 Standalone Zero-Shot | ZERO_SHOT_BEHAVIORAL_JACOBIAN_FRAME | 0.0000 | 0.0000 | 0.0000 | 0.0625 | 0.0156 |
| meta-llama/Llama-3.2-1B-Instruct | Origin z=0 (Unedited) | STRUCTURALLY_NA_ZERO_TARGET_ADAPTERS | 0.2396 | 0.0521 | 0.2500 | 0.3750 | 0.2292 |
| meta-llama/Llama-3.2-1B-Instruct | Hyper-TANGENT BF16 Standalone Zero-Shot | ZERO_SHOT_BEHAVIORAL_JACOBIAN_FRAME | 0.0000 | 0.0000 | 0.0000 | 0.0547 | 0.0137 |
| Qwen/Qwen3-0.6B | Origin z=0 (Unedited) | STRUCTURALLY_NA_ZERO_TARGET_ADAPTERS | 0.2969 | 0.1198 | 0.2734 | 0.4609 | 0.2878 |
| Qwen/Qwen3-0.6B | Hyper-TANGENT BF16 Standalone Zero-Shot | ZERO_SHOT_BEHAVIORAL_JACOBIAN_FRAME | 0.0000 | 0.0000 | 0.0000 | 0.0547 | 0.0137 |

## 6. Multi-Topology Vision 3-Domain + 15-Corruption Evaluation (`n=256 test images per domain (768 clean test images + 15 CIFAR-C corruptions)`)

| Vision Backbone | Method / Variant | V1 Fine-Grained | V2 Aerial Texture | V3 Clean | V3 Mean 15-C | 3-Domain Composite |
|---|---|---|---|---|---|---|
| google/vit-base-patch16-224 | Origin z=0 (Unedited) | 0.1445 | 1.0000 | 0.4336 | 0.3221 | 0.5075 |
| google/vit-base-patch16-224 | Hyper-TANGENT Joint Multi-Modal | 0.1445 | 1.0000 | 0.4414 | 0.3174 | 0.5080 |
| google/vit-base-patch16-224 | Ablation 3 (Single-Modality Control) | 0.1445 | 1.0000 | 0.4336 | 0.3221 | 0.5075 |
| google/vit-base-patch16-224 | Ablation 1 (Raw-Factor MSE) | 0.1445 | 1.0000 | 0.4414 | 0.3211 | 0.5086 |
| google/vit-base-patch16-224 | Ablation 2 (M2 Balanced-SVD MSE Only) | 0.1445 | 1.0000 | 0.4297 | 0.3083 | 0.5045 |
| google/vit-base-patch16-224 | Task Arithmetic | 0.1445 | 1.0000 | 0.4258 | 0.3115 | 0.5044 |
| google/vit-base-patch16-224 | TIES-Merging | 0.1445 | 1.0000 | 0.4258 | 0.2948 | 0.5016 |

## 7. Per-Shard & Isolated-Judge Empirical Runtime Telemetry

| Worker / Shard | Role | Elapsed (s) | Peak CUDA Alloc (B) | Peak CUDA Resv (B) | Peak Host RSS (KiB) | SVD Calls | SVD Elapsed (s) | Max Rank-r Residual | Mean Rank-r Residual |
|---|---|---|---|---|---|---|---|---|---|
| shard_0_wave1_l4 | atlas_199_nodes [ap-PExCR89JcqPQyfpuWnjn13, vol_mtime_est_2319s] | 2319.0000 | unknown_pre_timeout_ap-PExCR89JcqPQyfpuWnjn13 | unknown_pre_timeout_ap-PExCR89JcqPQyfpuWnjn13 | unknown_pre_timeout_ap-PExCR89JcqPQyfpuWnjn13 | not_applicable | not_applicable | not_applicable | not_applicable |
| shard_1_wave1_l4 | vision_bert_sub1b_fit_prep_only [ap-PExCR89JcqPQyfpuWnjn13, vol_mtime_est_402s] | 402.0000 | unknown_pre_timeout_ap-PExCR89JcqPQyfpuWnjn13 | unknown_pre_timeout_ap-PExCR89JcqPQyfpuWnjn13 | unknown_pre_timeout_ap-PExCR89JcqPQyfpuWnjn13 | not_applicable | not_applicable | not_applicable | not_applicable |
| shard_2_wave1_l4 | 1b_to_1_78b_fit_prep_only [ap-PExCR89JcqPQyfpuWnjn13, logged_3292.2s] | 3292.2000 | unknown_pre_timeout_ap-PExCR89JcqPQyfpuWnjn13 | unknown_pre_timeout_ap-PExCR89JcqPQyfpuWnjn13 | unknown_pre_timeout_ap-PExCR89JcqPQyfpuWnjn13 | not_applicable | not_applicable | not_applicable | not_applicable |
| shard_3_wave2_l4 | train_unified_hyper_tangent_and_seal_pre_eval_freeze [ap-PExCR89JcqPQyfpuWnjn13, vol_mtime_est_666s] | 666.0000 | unknown_pre_timeout_ap-PExCR89JcqPQyfpuWnjn13 | unknown_pre_timeout_ap-PExCR89JcqPQyfpuWnjn13 | unknown_pre_timeout_ap-PExCR89JcqPQyfpuWnjn13 | not_applicable | not_applicable | not_applicable | not_applicable |
| shard_4_wave3_l4_pass1_ap_PExCR89JcqPQyfpuWnjn13 | post_freeze_eval_vision_and_sub1b [pass1_2400s_timeout, 28/29_arms_cached, uncached_partial_unknown] | 2400.0000 | unknown_interrupted_at_2400s_timeout | unknown_interrupted_at_2400s_timeout | unknown_interrupted_at_2400s_timeout | not_applicable | not_applicable | not_applicable | not_applicable |
| shard_5_wave3_l4_pass1_ap_PExCR89JcqPQyfpuWnjn13 | post_freeze_eval_1b_1_78b_anchors [pass1_2400s_timeout, 11/15_arms_cached, uncached_partial_unknown] | 2400.0000 | unknown_interrupted_at_2400s_timeout | unknown_interrupted_at_2400s_timeout | unknown_interrupted_at_2400s_timeout | not_applicable | not_applicable | not_applicable | not_applicable |
| shard_6_wave3_l4_pass1_ap_PExCR89JcqPQyfpuWnjn13 | post_freeze_eval_1b_1_78b_arms [pass1_2400s_timeout, 9/12_arms_cached, uncached_partial_unknown] | 2400.0000 | unknown_interrupted_at_2400s_timeout | unknown_interrupted_at_2400s_timeout | unknown_interrupted_at_2400s_timeout | not_applicable | not_applicable | not_applicable | not_applicable |
| shard_4_wave3_l4 | post_freeze_eval_vision_and_sub1b_anchors_and_arms [ap-sUaM064XyMUFG2IhggN6Tf, pass2_continuation_measured] | 443.1959 | 4194132480 | 5247074304 | 9826296 | not_applicable | not_applicable | not_applicable | not_applicable |
| shard_5_wave3_l4 | post_freeze_eval_1b_1_78b_published_anchors [ap-sUaM064XyMUFG2IhggN6Tf, pass2_continuation_measured] | 1377.3500 | 4527728128 | 6285164544 | 14644688 | not_applicable | not_applicable | not_applicable | not_applicable |
| shard_6_wave3_l4 | post_freeze_eval_1b_1_78b_decoded_and_baseline_arms [ap-sUaM064XyMUFG2IhggN6Tf, pass2_continuation_measured] | 917.3913 | 3957342720 | 4972347392 | 16688484 | not_applicable | not_applicable | not_applicable | not_applicable |
| isolated_cpu_code_judge_0 | isolated_cpu_judge_shard4 | 196.6776 | unmeasured | unmeasured | 3305196 | not_applicable | not_applicable | not_applicable | not_applicable |
| isolated_cpu_code_judge_1 | isolated_cpu_judge_shards5_6_and_report_assembly | 439.7793 | unmeasured | unmeasured | 3927920 | not_applicable | not_applicable | not_applicable | not_applicable |
