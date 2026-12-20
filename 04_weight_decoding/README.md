# Weight decoding and surgical editing

Given a requested behavior `Y*` and starting weights `W_0`, a decoder emits one model or a sequence of usable prefixes `W_1,...,W_K`. A one-shot decoder writes the whole update at once. A surgical editor starts from the base model and constrains changes on protected inputs. A recurrent decoder can run each prefix before writing the next block.

[Fingerprinting](../02_behavioral_fingerprinting/human-media/README.md) supplies the readings. [Behavioral algebra](../03_behavioral_algebra/README.md) constructs the target. See the [package](weight-decoding/README.md), [proofs](B_theory/README.md) and [large studies](E_empirical_large_experiments/README.md).

## [weight-decoding 1.2.0](weight-decoding/CHANGELOG.md#120)

Promotes seven closed-loop circuit synthesis, rectangular gauge-auditing, cross-species compilation, discrete VQ resynthesis, and factorized hypernetwork modules:
[`orthogonal_gauge_recovery.py`](weight-decoding/src/weight_decoding/orthogonal_gauge_recovery.py),
[`progressive_block_boosting.py`](weight-decoding/src/weight_decoding/progressive_block_boosting.py),
[`disjoint_circuit_council.py`](weight-decoding/src/weight_decoding/disjoint_circuit_council.py),
[`nonlinear_silu_seams.py`](weight-decoding/src/weight_decoding/nonlinear_silu_seams.py),
[`fisher_rvq_circuit_coder.py`](weight-decoding/src/weight_decoding/fisher_rvq_circuit_coder.py),
[`ssm_to_transformer_compiler.py`](weight-decoding/src/weight_decoding/ssm_to_transformer_compiler.py), and
[`basisbank_hypernetwork.py`](weight-decoding/src/weight_decoding/basisbank_hypernetwork.py).
These empirical operators connect to the shared spectral bridge and continuous-selection hypotheses in [`01_foundations/B_theory/`](../01_foundations/B_theory/README.md) ([`Bridge.lean`](../01_foundations/B_theory/ClassicalGeometry/Bridge.lean), [`ContinuousSelection.lean`](../01_foundations/B_theory/ClassicalGeometry/ContinuousSelection.lean)), the finite-probe identifiability and observation-fiber counterexamples in [`02_behavioral_fingerprinting/B_theory/`](../02_behavioral_fingerprinting/B_theory/README.md), and the local gauge-section and greedy-step theorems in [`B_theory/`](B_theory/README.md).

- [Study 51](../tooling/prescale_readiness/EXPERIMENTS.md#study-51-can-algebraic-compilation-or-a-compressed-hypernetwork-build-a-standalone-language-model) ([overview](E_empirical_large_experiments/zero_gradient_circuit_synthesis_and_seams/README.md), [protocol](E_empirical_large_experiments/zero_gradient_circuit_synthesis_and_seams/PROTOCOL.md), [results](E_empirical_large_experiments/zero_gradient_circuit_synthesis_and_seams/RESULTS.md)) evaluated `15` reconstructed checkpoints (`7` compiled/synthesized `LlamaForCausalLM` paradigms across four categories and `8` controls) on single-use unmodified `lm_eval == 0.4.13` (`wikitext`, `arc_challenge` `N=1,172`, `arc_easy` `N=2,376`, `piqa` `N=1,838`, `hellaswag` `N=10,042`, plus `gsm8k` `N=1,319` with empirical `64`-item timing verification of the `> 180s` non-EOS ceiling across all `9` excluded models), a strictly unseen `60`-document disjoint WikiText-2 sensitivity split (disclosing that `11` Stage-1 development passages occur in `2/62` upstream WikiText-2 test articles, *Du Fu* and *Kiss You (One Direction song)*, `2.85%` of bytes), a position-balanced `128`-pair (`N=256`) twin-swapped exchangeable bigram induction suite (`<= 50.00%` `B`-only positional ceiling, replacing the disclosed legacy confounded suite where `B nearest body-word index 24` scored `247/256 = 96.48%` without reading `A`), `N=64` unseen-topic non-degenerate generation, full layer-by-layer rectangular Stiefel Procrustes (`s_rect`, `3,068` verified Stiefel identities to `< 1e-6`) and transported-operator (`OV` and `MLP`) audits against both scrambled and oracle-unscrambled donors, and a physical `93,690,688`-byte (`6.0505` bits/param) `FRVQP001` bitstream decode round-trip (`pack_frvqp001_archive` / `unpack_frvqp001_archive`). All `10/10` strict initial (`dea2dae0`) primary contrasts (`0.2675` to `0.9240` on `60`-doc unseen WikiText) and `2/2` amended exploratory superiority contrasts (`0.3519` for `ssm_to_transformer_zero_sgd` vs `arch_matched_random_init`; `0.9372` for `r_v = 64` `16.25x`-compressed `basisbank_hypernetwork` vs `basisbank_matched_random_init_180s`) had `62`-doc and `60`-doc paired WikiText-2 byte-perplexity bootstrap 95% intervals strictly `< 1.0` (while `ssm_to_transformer_zero_sgd` remained `2.6557x` `[2.5741, 2.7509]` above its `Mamba-370M` teacher, and `ssm_to_transformer_functional_kl_240s` `0.7519x` applies strictly to equal `~240s` polishing wall-clock plus `132.4s` compile preprocessing rather than isolated initialization causality). Zero-gradient `nonlinear_silu_seams` reached `223/256` (`87.11%`, `0/256` `B`-foil capture, `109/128` both-twins correct, strict-primary Holm `p = 9.05e-66`) on unconfounded exchangeable bigram induction, and `0`-gradient `ssm_to_transformer_zero_sgd` reached `19/64` (`29.69%`, strict-primary Holm `p = 2.10e-4`) non-degenerate continuations; however, `0/40` strict-primary multiple-choice contrasts survived Holm correction (`alpha = 0.05`) over paired random/scrambled controls, Stage-1 LODO fixed-checkpoint circuit knockout confirmed 3-donor utilization while `2/3` `progressive_block_booster` 2-donor recompilations (`341.78 -> 324.31, 331.03`) and `Drop-02` `nonlinear_silu_seams` 2-donor recompilation (`3,280.61 -> 2,959.68`, worsening 3-donor teacher KL `1.7033 -> 1.7761`) improved diagnostic perplexity, all candidates remained far below pretrained `SmolLM2-135M` and `Mamba-130M/370M` teachers, and all evaluated compiled models scored `0/1,319` strict-match `gsm8k`.

## [weight-decoding 1.1.0](weight-decoding/CHANGELOG.md#110)

- [Study 48](../tooling/prescale_readiness/EXPERIMENTS.md#study-48-does-faster-routing-lower-decode-cost) measured faster product-key routing at 65,536 experts. The full sparse stack missed both decode cost targets on L4, L40S and A100.
- [Study 49](../tooling/prescale_readiness/EXPERIMENTS.md#study-49-does-response-prediction-cross-modalities) found that direct OBS-SVD retrieval best predicted responses within a chart. None of seven methods beat the mean on held-out cross-modal bridges.
- [Study 50](../tooling/prescale_readiness/EXPERIMENTS.md#study-50-can-a-fingerprint-produce-a-fluent-model) stopped at development. Four projected teachers retained over 97% of activation energy, yet all failed the perplexity test before mixing. Confirmation remains closed.

## [weight-decoding 1.0.0](weight-decoding/src/weight_decoding/omnimodal_donor_bridge.py)

[Study 47](../tooling/prescale_readiness/EXPERIMENTS.md#study-47-do-eligible-donors-improve-the-receiver)
tested 17 arms at Qwen2.5-Instruct 3B, 7B and 32B with vLLM 0.10.1.1
and 11 unmodified upstream suites. Of 48 fit donors, two Mistral-7B-v0.3
checkpoints from one lineage qualified across ten suites. The compiler
fit their responses on 256 probes. The [protocol](E_empirical_large_experiments/flagship_pareto_breaker_open_weight_suite/PROTOCOL.md)
defines 511 clean items (375 fresh) and 575 including auxiliary MBPP+
(439 fresh). Fresh excludes Study 45 confirmation items.

All 36 Stock sanity checks passed. Across 2,176 natural-stop rollouts
(17 x 128), all five Track C arms passed retention. These native
`Qwen2MoeForCausalLM` edits kept 50% of layers dense (`mlp_only_layers`)
with Null-Sink routing. At 32B, C PEER scored 64.97% vs 64.77% clean
full and 73.07% vs 72.80% clean fresh with PPL 13.806 vs 13.807. At 7B,
the C shrinkage ablation scored 61.64% vs 61.25% clean full with PPL
17.538 vs 17.549. It tied Stock on fresh items.

## [weight-decoding 1.0.0rc4](weight-decoding/src/weight_decoding/circuit_of_experts.py)

### How much of the receiver should change?

[Study 43](D_reproduced_medium_experiments/atomic_micro_expert_factorization_and_zero_sgd_routers/HELDOUT_NOTES.md) tested a routed dictionary at every layer.
Across 26 finalists and 340 paired items, the selected PEER circuit beat
`mergekit-moe` by 41.12 percentage points and the static sum by 41.64 points.
It still trailed 1.5B stock, 47.37% vs 50.75% across suites (p = 0.0146).
The later retention witness reproduced all EOS and repetition rates and
18 of 26 perplexities exactly. It is separate from the original receipt.

[Study 44](D_reproduced_medium_experiments/superposition_moe_placement_and_coherent_expert_circuits/PROTOCOL.md) held expert storage fixed and varied placement,
routing and compute. At 3B, High reached 65.15% vs 60.16% for all-layer
routing. Inverse and random masks reached 64.81% to 65.15%. Preserving
dense layers has stronger support than the proposed ranking rule. Momentum
improved on Live by 0.832 points, mostly under all-layer placement. Myopic
led at 64.92%. Null sinks skipped real experts on 78.8% to 81.8% of selection
tokens. Physical speedup remains unmeasured. The 1.5B development IFEval
floor miss and language detector sensitivity limit interpretation.

[Study 45](E_empirical_large_experiments/flagship_architecture_shootout_dense_nonuniform_circuit_moe/heldout/scores.json) evaluated 28 checkpoints on 942 items.
Seven merge controls collapsed. The 3B non-uniform dense B1 and 7B PEER C+
stayed close to stock. Their suite-mean gains of 0.825 and 1.053 points
(p = 0.245 and 0.451) establish no superiority after selection. C+ used
74.7% more parameter storage and a different LightEval backend. See the
[paired results and evidence limits](../tooling/prescale_readiness/EXPERIMENTS.md#study-45-do-the-best-edits-beat-stock).

The package examples vary [sweep budget](weight-decoding/configs/adaptive_sweep_controller.json),
[alignment and static addition](weight-decoding/configs/atomic_micro_expert_factorizer.json),
[gate and fan-out](weight-decoding/configs/zero_sgd_routers.json) and
[layer placement and momentum](weight-decoding/configs/circuit_of_experts.json).
They use synthetic test panels. The [offline replay](../tooling/prescale_readiness/EXPERIMENTS.md#replaying-the-circuit-studies)
checks the frozen studies without running a model.

## [weight-decoding 1.0.0rc3](weight-decoding/src/weight_decoding/gauss_seidel_multisweep_contract.py)

Add sequential block updates, [fused candidate selection](weight-decoding/src/weight_decoding/fused_gauss_seidel_obs_compiler.py), [frozen-vocabulary compilation](weight-decoding/src/weight_decoding/unmodified_harness_track_a_compiler.py) and [compensated block growth](weight-decoding/src/weight_decoding/superposition_custom_blueprint_compiler.py).

The [fused compiler](E_empirical_large_experiments/fused_gauss_seidel_obs_compiler_ablation_1b_3b/results/heldout.json) passed retention at 1.5B and 3B. All 36 real-weight arms completed evaluation. None of the 170 paired 99% lower confidence bounds for benchmark gain exceeded zero.

The [frozen-vocabulary comparison](E_empirical_large_experiments/pareto_pilot_track_a_frozen_vocab_3b_8b_unmodified_harness/results/stage2/measurements.json) evaluated 26 checkpoints at 3B and 7B on 293 questions across ten suites. All 10 MUAT variants kept 64/64 natural `<EOS>` stops and reduced perplexity relative to stock. Only three 7B variants passed calibration and held-out retention together. None of 14 upstream `mergekit-yaml` baselines passed held-out retention. Static compilation produced 0/214 positive paired 99% lower bounds.

Across 14 checkpoints on the same panel, the [2.013B blueprint](E_empirical_large_experiments/pareto_pilot_track_b_superposition_custom_blueprint_unmodified_harness/results/stage2/measurements.json) passed both retention checks for Compiled and Global convex. Both kept 64/64 natural stops with lower perplexity than 1.5B stock. All seven merge baselines stopped naturally on 0/64. Compiled showed no benchmark gain (p = 1.0 on each paired suite).

See the [51-study catalog](../tooling/prescale_readiness/EXPERIMENTS.md#atlas-and-compiler-results) for the scoring rules and limits.

## [weight-decoding 1.0.0rc1](weight-decoding/src/weight_decoding/guarded_decoder.py)

Guard S0, S1, S2 and four sequential S1 sweeps with `||Delta_z|| <= eps_zero` before generation. Default to exact zero and four sweeps. Polish and calibrate in the QR frame before inverse transport. See the [ablation settings](weight-decoding/configs/guarded_decoder.json).

[Wire decoding](D_reproduced_medium_experiments/wire_conditioned_equivariant_search_decoder/results/heldout_report.md) identified 16/16 per panel, but paired superiority and S2 each passed 0/4. Four sweeps minimized KL across all panels. Teacher forcing beat one sweep. Orthogonal twin drift does not bound general transforms. [Meta-KL](D_reproduced_medium_experiments/functional_meta_kl_cross_species_compiler/results/heldout_report.md) passed 0/3 despite unique assignments. The [streaming edit](D_reproduced_medium_experiments/second_order_obs_streaming_tree_compiler/results/heldout_receipt.json) gained 1.316 percentage points on the unweighted ARC mean. Retention vetoed the edit.

[Tree transport](D_reproduced_medium_experiments/behavioral_flow_matching_and_tree_transport/results/heldout_audit_supplement.md) passed 0/5 held-out joint gates. Only attention compilation beat both controls on agreement (242/256 versus 229 and 230), with a paired lower bound of -12 against the open tree. Every closed tree exceeded the retention limit and failed strict assignment identity. We keep four causal S1 sweeps, polish in canonical Iwasawa-QR coordinates before inverse transport and bypass decoding at `Delta_z == 0`. The separately authorized recovery preserved the original abort record.

## Confirmed mechanisms, falsified hypotheses and exact boundary conditions

| Confirmed mechanism | Falsified hypothesis | Exact boundary conditions |
|---|---|---|
| [Study 51](E_empirical_large_experiments/zero_gradient_circuit_synthesis_and_seams/RESULTS.md) cut unseen `60`-document disjoint WikiText-2 `byte_perplexity` across `10/10` strict-primary contrasts (`0.2675x - 0.9240x`) and `2/2` amended superiority contrasts (`0.3519x`, `0.9372x`; matching `62`-doc full split after disclosing `2/62` Stage-1 document overlap), reached `223/256` (`87.11%`, `0/256` `B`-foil capture, Holm `p = 9.05e-66`) on unconfounded twin-swapped exchangeable bigram induction (`<= 50.00%` `B`-only ceiling) via closed-form `Cholesky + ALS` `SiLU` seams, decoded `fisher_rvq_6bit_resynthesis` from a `93,690,688`-byte (`6.0505` bits/param) `FRVQP001` archive (`0.0601` pre-calibration `2D` rel $L_2$; `0.7894x` combined VQ + closed-loop calibration ratio), and improved unseen `60`-doc byte PPL under equal `180s`/`~240s` polishing wall-clock with `16.25x`-compressed `BasisBank` (`0.9372x`) and `Mamba -> Llama` compilation (`0.9240x` at `0` SGD, `0.7519x` under `~240s` polish + `132.4s` compile). | Linear orthogonal Procrustes depth seams (`0.0365` final cosine), 1-gram copy heads (`547k` PPL stopword spike), position-imbalanced induction prompts (`B nearest index 24` = `96.48%` ignoring `A`), or byte-perplexity reductions alone would establish universal 3-over-2 donor recompilation dominance or downstream zero-shot reasoning / math competence. | `0/40` strict-primary downstream `ARC` / `PIQA` / `HellaSwag` accuracy gains over paired random-init or scrambled-average controls survived `61`-test Holm correction (`alpha = 0.05`); `0/1,319` strict-match `gsm8k` (`9` excluded models verified `295.4s - 1,566.7s > 180s` projected); `2/3` booster 2-donor recompilations and `Drop-02` seam 2-donor recompilation lowered diagnostic PPL while fixed-checkpoint knockout confirmed 3-donor circuit dependence; multi-donor compilers retain `0.9005 - 0.9128` `[:576]` semantic-subspace `s_rect`. |
| [Study 47](E_empirical_large_experiments/flagship_pareto_breaker_open_weight_suite/heldout.json.gz) retained 5/5 Track C edits through 32B. | Retention would establish a capability gain. | 0/8 primary comparisons confirmed improvement. Every Holm p = 1.000. The 32B PEER advantage was one answer on each clean panel. |
| 3B B1 (HyperCloning) gained 2.35 pp on clean full (51.86% vs 49.51%, one-sided p = 0.0519). | The wider model would stay within the prose budget. | PPL rose 1.167% against a 0.5% cap. |
| 3B TIES retained prose quality. | The other three external controls would also retain it. | Both `mergekit-moe` controls and 7B TIES failed retention and scored 10.18% to 13.11% clean full. Method and donor provenance differ. |
| [Superposition widening](E_empirical_large_experiments/trust_region_repacking_and_superposition_net2wider_1b_3b/results/heldout_receipt.json) gained 2.09 and 4.17 percentage points on ARC-Challenge and ARC-Easy using displayed rates. | Accuracy gains alone would justify the edit. | Both widening and trust-region repacking failed retention. The reported ARC-Easy p = 0.0042 concerns accuracy alone. |
| [Pinned generation](D_reproduced_medium_experiments/procrustes_gauge_pinning_and_teacher_scaling_law/results/heldout_report.md) beat the polished prior in KL (1.0801 vs 4.0348). | Alignment would beat raw weight regression at 512 teachers. | Mode B KL 1.0562 vs Unpinned 1.0224. Mode A and Prior matched 64/64 with 21 vs 2 strict row wins. |
| [Probe observability](D_reproduced_medium_experiments/any_architecture_probe_observability_decoder/results/heldout_report.md) preserved FP64 readout within 1.279e-13. | Conditioning would identify donors beyond a polished shape prior. | 0/4 gates passed. Pooled and Mean returned identical assignments. |

Version 0.9.0 includes [repacking](weight-decoding/src/weight_decoding/repacking.py), [procrustes](weight-decoding/src/weight_decoding/procrustes.py), [observability](weight-decoding/src/weight_decoding/observability.py) and the [shape decoder](weight-decoding/src/weight_decoding/shape_decoder.py). Compare [repacking ablations](weight-decoding/configs/repacking.json) and [gauge transport ablations](weight-decoding/configs/gauge_transport.json).

### What does a shared coordinate frame buy?

**0/4 frozen gates passed** in the [probe observability test](D_reproduced_medium_experiments/any_architecture_probe_observability_decoder/results/heldout_report.md). The 32 users and 32 foreign donors faced shared prompts with recurring rules. Transfer covered one unseen synthetic Transformer structure (7 layers, width 144, feed-forward width 400, 6 query heads, 3 KV heads, vocabulary 576). This gives no universal architecture guarantee.

1. **Precision.** FP32 execution met the broader 1e-6 goal in 0/64 models, the original 1e-5 limit in 45/64 and the revised 5e-5 limit in 64/64 (maximum 4.196e-5). All 64 models met both frozen FP64 thresholds for execution (`< 1e-12`, maximum 1.279e-13) and round-trip inverse error (`< 1e-12`, maximum 1.117e-13). Gate 1 failed because only 61/64 met the separate 2e-6 storage limit for FP32-rounded weights executed in FP64 (maximum 3.860604e-6).
2. **Scarce output.** Pooled KL was 1.004892 versus 0.723357 native. None of four paired upper bounds cleared zero. The raw control also changes the matching loss.
3. **Unseen output.** Pooled and the Mean shape prior produced the same complete permutation, including every error (20/32 each, paired p = 1.0). Strict row wins were 4 versus 3. Unique assignment gaps were 0.002092 versus 0.001255 total KL. Every transfer arm used true-target readout polish, so the matches cannot be attributed to fingerprint conditioning. The frozen fixed-point null permutes across rules. The descriptive within-rule tail was 18,048/110,075,314,176 (p = 1.640e-7). Paired correctness tests assume exchangeability despite one-to-one coupling. Pooled rollouts passed 0/32 times. Fifteen distinct sequences from one prefix and a printability/diversity screen establish no fluency.
4. **Editing.** Alignment improved donor KL from 1.873678 to 1.838370 and accuracy from 32.62% to 33.89% against the unedited user. Upper bounds failed for donor KL versus raw editing (+0.007006), original-rule NLL retention (+8.268% against 2%) and prose versus replacement (+0.560275). Zero edits bypass computation. For nonzero edits, damped ridge polish after restoring native coordinates admits 0.0464 gauge drift. The package applies optional polish in canonical coordinates before undoing the frame.

**Exploratory evidence.** Matched versus shuffled conditioning improved scarce KL before polish (upper bound -0.040101), but the advantage disappeared after polish (+0.003651). Neither unseen intervention cleared zero (+0.125237 before and +0.031003 after). Refinement changes compute, capacity and objectives together. The frozen bounds use 10,000 paired draws at one-sided alpha 0.0025.

The [35 public Lean theorems on gauge and block geometry](B_theory) use exact arithmetic. For the [probe section](B_theory/WeightDecoding/ProbeSection.lean), supply a positive-diagonal QR of the **square**, covariant probe cross-matrix. A one-dimensional identity embedding, unit probe and unit observation give cross-matrix 1 at depth zero, so the hypotheses have an instance. This establishes neither rank for a particular panel nor numerical stability. The global orthogonal frame leaves the readout unchanged. Rounding and tying the readout to the embedding require separate checks.

## What the generator sees

Let $z^\star$ be the requested responses on $P$, copied from one subject or composed from several. Run the first $k$ blocks on the panel. The discrepancy $\Delta y^{(k)}=z^\star-y_k(P)$ records what the receiver still misses. Its hidden states on fixed anchors $P_{\mathrm{anchor}}\subseteq P$ record how it produced those answers. The generator uses both the written weights and this behavioral feedback.

$$
W_{k+1}=\mathcal R_\phi(z^\star,\Delta y^{(k)},W_{1:k},h_k(P_{\mathrm{anchor}})),
\qquad h_{k+1}(x)=h_k(x)+F_{W_{k+1}}(h_k(x)).
$$

During training, supervise every prefix $k=1,\ldots,K$ against reference responses on fresh unlabeled inputs $x\in X_{\mathrm{fit}}\setminus P$. Keep these responses out of the generator's conditioning inputs. At deployment the chosen prefix runs on new inputs without the subjects or generator. A smaller panel discrepancy can coexist with larger errors on unseen inputs.

[The Behavioral Fingerprint, Sections 2 and 3](../05_papers/paper1_muat/main.pdf) separates observation, representation and continuous weight selection. For compact metric task families with continuous observations into a metric space and continuous targets in a real normed behavior space, the finite mixture criterion characterizes when a family of continuous receivers can reach the observation error as an infimum. It requires continuous weight choices to arbitrary uniform accuracy over every finite mixture simplex. Training a finite sequence of blocks supplies no such guarantee.

## Seven controls for a refinement claim

1. **Keep inputs separate.** Split probes $P$, fit queries $X_{\mathrm{fit}}$, validation and test queries $X_{\mathrm{test}}$ by identity and content. Freeze selection, stopping and scoring on validation. Score once on $X_{\mathrm{test}}\setminus P$.
2. **Match parameter counts at every depth.** For each $K$, compare with a one-shot parallel generator that writes all $K$ blocks from the same target. Match trainable parameters, receiver size, prefix losses and training budget. Remove weight history and behavioral feedback separately.
3. **Match search compute.** Compare candidate block beam search of width $B$ and depth $K$ with deeper greedy decoding at width one and $K'=BK$ for equal-cost proposals. Count actual FLOPs, including scoring and replay, and adjust the greedy budget if costs differ.
4. **Gate subject competence.** Set a minimum task score on independent screening data before admitting a subject. Report exclusions by family and task. Copying a weak subject faithfully can still yield poor task performance.
5. **Check whose behavior survived.** Report within-model row-standardized profile $R^2$ alongside raw error. Standardize each model's profile across items and flag constant rows. Swap fingerprints between competent siblings trained on the same task. On items where they disagree, measure whether predictions follow the supplied sibling.
6. **Test the standalone Super-Subject.** Run the synthesized receiver alone against the best validation-selected single model, a compatible same-backbone merge and a logit ensemble on aligned outcomes. The ensemble serves as a practical upper benchmark because it can consult every contributor. It gives no mathematical upper bound. Report per-task regressions and inference cost.
7. **Control for confidence.** For cross-scale secant extrapolation, tune temperature scaling of the larger model on the same validation data. Report ranking changes and calibration alongside task scores. Sharpening alone preserves the ordering.

## Where to start

Follow the [editable install instructions](../AGENTS.md) and import `weight_decoding` in experiments.

| Location | Question |
| --- | --- |
| [Related work](A_related_works/README.md) | Which results transfer to this feedback rule? |
| `B_theory/` | Under which assumptions does a residual step reduce error? |
| `weight-decoding/` | How are blocks generated and prefixes evaluated? |
| `C_controlled_small_experiments/` | Can one isolated mechanism explain a gain or failure? |
| `D_reproduced_medium_experiments/` | Does one substitution improve a reproduced baseline at fixed budget? |
| `E_empirical_large_experiments/` | Do effects persist across held-out subjects, families and scales? |
| [Human guide](human-media/README.md) and [figure guide](human-media/visualizations/README.md) | How should a reader interpret a prefix curve or a failed transfer? |

## Controlled small experiments

Each study scored a frozen choice once. The [earlier small-scale results](../docs/muat_small_scale_evidence_report.md) motivate these controls.

| Study | Held-out result | Scope |
| --- | --- | --- |
| [Planted resolution tree](C_controlled_small_experiments/planted_resolution_tree/) | Dual interaction -0.003334 MSE, paired 95% CI [-0.005840, -0.001019] | 32 teachers, one fit seed, unequal enabled capacities |
| [Query pools](C_controlled_small_experiments/query_pool_decoupling/) | Disjoint minus reuse +0.009295 nats, interval [-0.003424, 0.022270] | Eight overlapping CIFAR-100 tasks, no clear gain at 256 probes |
| [Specialists and depth](../03_behavioral_algebra/C_controlled_small_experiments/specialist_pareto_and_secant/) | Dual regressed on 16 of 16 domain-cohort pairs. Raw gamma 2 KL was 0.851343 versus 0.183378 for unchanged 4L | Four cohorts and four depth seeds. Orbit evidence uses probes only |

From the repository root, run `python -m tooling.prescale_readiness replay --verify` to check the saved records and recompute contrasts without weights. Keep the original start receipts with the results.

## Further controlled comparisons

[Weight decoding 0.8.0](weight-decoding/CHANGELOG.md) adds graph-conditioned generation, readout refinement and dense or routed expansion. The [adapter](C_controlled_small_experiments/adapter_reconstruction.py) and [preservation](C_controlled_small_experiments/preserved_subspace.py) checks isolate numerical identities.

- [Schedule and layout](C_controlled_small_experiments/schedule_and_chunking_matrix/) found that three cyclic sweeps beat one greedy pass by 0.0200320 MSE. Joint ridge did better still. [Co-scaling](C_controlled_small_experiments/coscaling_and_symmetry_stress_matrix/results/heldout.md) favored the validation allocation over two equal-cost controls on average. Raw weights won the combined gauge comparison.
- [LoRA synthesis](C_controlled_small_experiments/transformer_lora_synthesis/) missed its primary comparison. [Abstention](C_controlled_small_experiments/transformer_lora_hillclimb%5Fv2/) limited losses. [Longer probes](C_controlled_small_experiments/transformer_lora_conic_multitoken_v3/) gained on one domain. [Secant refinement](C_controlled_small_experiments/transformer_lora_secant_kl_v4/) improved probe KL with mixed answer losses. At [410M](C_controlled_small_experiments/transformer_lora_scale_gate_410m_v5/) both locked methods scored 5/256 exact.
- [Multi-block edits](C_controlled_small_experiments/multiblock_editing_and_merging/) caused large perplexity increases. [Damping and prefix averaging](C_controlled_small_experiments/multiblock_collateral_hillclimb%5Fv2/) reduced collateral damage. [Subject routing](C_controlled_small_experiments/causal_subject_routing_v3/) gave no clear paraphrase gain. [Verb substitutions](C_controlled_small_experiments/relation_frame_paraphrase_v4/) lost flips. [Larger checkpoints](C_controlled_small_experiments/scale_gate_paraphrase_v5/) still scored 0/32 on both paraphrases together.

## Reproduced systems

[SANE](D_reproduced_medium_experiments/sane/) found different ranking effects on CIFAR-10 and CIFAR-100. [Text-to-LoRA](D_reproduced_medium_experiments/text_to_lora/) reproduced a 20-point OpenBookQA gain, but five reconstruction methods failed the transfer gate. [AlphaEdit](D_reproduced_medium_experiments/alphaedit/muat/) and its [sequential extension](E_empirical_large_experiments/sequential_edits.py) test covariance refresh. In [recurrent parameter generation](D_reproduced_medium_experiments/recurrent_parameter_generation/results/heldout.md), the behavioral diffusion objective increased KL on all eight tasks. One-step ridge performed best across three regimes.

## Larger studies

- [Scratch decoding](E_empirical_large_experiments/from_scratch_bakeoff/) struggled on a new residual layout. The [follow-up](E_empirical_large_experiments/from_scratch_hillclimb%5Fv2/) reached 36.54% on new classes in familiar layouts. The [72M forecast](E_empirical_large_experiments/zero_base_probe_scaling_law/results/heldout.md) explained pooled variation but missed within-channel trends.
- [Dense fine-tunes](E_empirical_large_experiments/llm_weight_decoding/) failed the synthesis gate. [Cross-architecture decoding](E_empirical_large_experiments/yoneda_decode/) reached 56.8375% on ten-way vision tasks. [Grafting](E_empirical_large_experiments/yoneda_graft/) retrieved familiar concepts after calibration with little evidence of transfer to unseen words.
On the same 128 ARC-Challenge items, stock scored 36. [Multilayer GSVD](E_empirical_large_experiments/coupled_multilayer_gsvd_decoding/results/heldout.json) scored 38, [routed growth](E_empirical_large_experiments/routed_block_growth_and_subspace_beam/results/heldout.json) 37, [recurrent transfer](E_empirical_large_experiments/cross_paradigm_ssm_transformer_and_recursion/results/heldout.json) 36 and the [compact bridge](E_empirical_large_experiments/orthogonal_1b_8b_bridge_gate/results/heldout.json) 35. All four paired 95% intervals included zero. The shared questions make these comparisons dependent.

## When does generation help?

- [Analytic readout polish](C_controlled_small_experiments/hypernet_prior_plus_analytic_readout_polish/results/heldout_report.md) reduced error on 32/32 teachers. Gradient replay reached lower error at higher modeled FLOPs. [Clean generation](C_controlled_small_experiments/nonlinear_superposition_vs_linear_nullspace/results/heldout_report.md) beat linear editing at M/d >= 2 and lost at M/d = 1. Fresh background drift increased at high load.
- The [chunked generator](D_reproduced_medium_experiments/unstarved_chunked_hypernetwork_bakeoff/results/heldout_report.md) matched 16/16 specializations from familiar bases. In [dense synthesis](E_empirical_large_experiments/clean_slate_dense_transformer_synthesis/results/heldout_receipt.json), conditioned and prior trunks both scored 0/256 on GSM8K versus 4/256 for stock. See [O4J](../CONCEPTS.md#o4j-assignment-and-polish-controls).
- [Controlled widening](C_controlled_small_experiments/shared_dense_growth_vs_compartmentalized_experts/results/heldout_report.md) gained two answers over repacking, with a descriptive interval spanning zero. On [held-out ARC](E_empirical_large_experiments/elastic_dense_expansion_and_repacking_1b_8b/results/heldout_receipt.json), repacking improved Challenge from 62/144 to 66/144 (+2.77 percentage points using displayed rates) and passed retention. Easy fell from 171/288 to 170/288. Widening failed retention.
