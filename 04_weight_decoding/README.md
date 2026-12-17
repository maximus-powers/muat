# Weight decoding and surgical editing

Given a requested behavior `Y*` and starting weights `W_0`, a decoder emits one model or a sequence of usable prefixes `W_1,...,W_K`. A one-shot decoder writes the whole update at once. A surgical editor starts from the base model and constrains changes on protected inputs. A recurrent decoder can run each prefix before writing the next block.

[Fingerprinting](../02_behavioral_fingerprinting/human-media/README.md) supplies the readings. [Behavioral algebra](../03_behavioral_algebra/README.md) constructs the target. See the [package](weight-decoding/README.md), [proofs](B_theory/README.md) and [large studies](E_empirical_large_experiments/README.md).

## [weight-decoding 1.0.0rc2](weight-decoding/src/weight_decoding/gauss_seidel_multisweep_contract.py)

Add sequential block updates, [fused candidate selection](weight-decoding/src/weight_decoding/fused_gauss_seidel_obs_compiler.py), [frozen-vocabulary compilation](weight-decoding/src/weight_decoding/unmodified_harness_track_a_compiler.py) and [compensated block growth](weight-decoding/src/weight_decoding/superposition_custom_blueprint_compiler.py).

At 1.7B the [fused edit](E_empirical_large_experiments/fused_gauss_seidel_obs_compiler_ablation_1b_3b/results/heldout_report.md) tied Base at 13/128 on the immediate next-token digit. Prose perplexity fell to 0.99372x Base. Repetition fell 2.35 pp with natural stopping but rose 2.87 pp under forced generation. The joint gate failed.

The [frozen-vocabulary pilot](E_empirical_large_experiments/pareto_pilot_track_a_frozen_vocab_3b_8b_unmodified_harness/results/heldout_report.md) stopped before a claim after negative open validation. The [growth pilot](E_empirical_large_experiments/pareto_pilot_track_b_superposition_custom_blueprint_unmodified_harness/results/heldout_report.md) stopped after its claim when four pairs shared character 8-grams. No GPU worker started. Neither pilot has a held-out score.

See the [41-study catalog](../tooling/prescale_readiness/EXPERIMENTS.md#atlas-and-compiler-results) for the evaluation rules and the status of each run.

## [weight-decoding 1.0.0rc1](weight-decoding/src/weight_decoding/guarded_decoder.py)

Guard S0, S1, S2 and four sequential S1 sweeps with `||Delta_z|| <= eps_zero` before generation. Default to exact zero and four sweeps. Polish and calibrate in the QR frame before inverse transport. See the [ablation settings](weight-decoding/configs/guarded_decoder.json).

[Wire decoding](D_reproduced_medium_experiments/wire_conditioned_equivariant_search_decoder/results/heldout_report.md) identified 16/16 per panel, but paired superiority and S2 each passed 0/4. Four sweeps minimized KL across all panels. Teacher forcing beat one sweep. Orthogonal twin drift does not bound general transforms. [Meta-KL](D_reproduced_medium_experiments/functional_meta_kl_cross_species_compiler/results/heldout_report.md) passed 0/3 despite unique assignments. [Streaming edits](D_reproduced_medium_experiments/second_order_obs_streaming_tree_compiler/results/heldout_report.md) passed 0/17 joint gates with 8/17 retention passes.

[Tree transport](D_reproduced_medium_experiments/behavioral_flow_matching_and_tree_transport/results/heldout_audit_supplement.md) passed 0/5 held-out joint gates. Only attention compilation beat both controls on agreement (242/256 versus 229 and 230), with a paired lower bound of -12 against the open tree. Every closed tree exceeded the retention limit and failed strict assignment identity. We keep four causal S1 sweeps, polish in canonical Iwasawa-QR coordinates before inverse transport and bypass decoding at `Delta_z == 0`. The separately authorized recovery preserved the original abort record.

## Confirmed mechanisms, falsified hypotheses and exact boundary conditions

| Confirmed mechanism | Falsified hypothesis | Exact boundary conditions |
|---|---|---|
| [Symmetry-broken widening](E_empirical_large_experiments/trust_region_repacking_and_superposition_net2wider_1b_3b/results/heldout_report.md) preserved the initial probe and gained +13.02 pp in choice accuracy. | Better choices would suffice for safe generation. | 0/3 contrasts passed. Forced problem repetition rose 48.33% to 60.17% while prose fell 15.42% to 11.66%. |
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
- [Multilayer GSVD](E_empirical_large_experiments/coupled_multilayer_gsvd_decoding/results/heldout.md) gained 17.1875 points on reused questions. [Routed blocks](E_empirical_large_experiments/routed_block_growth_and_subspace_beam/results/heldout.md) gained 4.296875 points on SmolLM2-360M while both arms remained below 25%. [Mamba transfer](E_empirical_large_experiments/cross_paradigm_ssm_transformer_and_recursion/results/heldout.md) missed both tests. One joint solve achieved lower KL than three active updates.

In [Study 6](E_empirical_large_experiments/routed_block_growth_and_subspace_beam/results/heldout.md), primary contrast A compared the same nominal rank (64) on SmolLM2-360M. The routed edit used 132,496 floats and the merged head used 122,888. The separate exact storage-matched rank-69 GSVD control used 132,496 floats on SmolLM2 and 123,664 on Qwen2.5-0.5B, matching each router. Only the SmolLM2 gain retained a positive lower bound after matching.

### Five-domain bridge

**0 / 3 confirmatory gates passed** on [375 fresh items](E_empirical_large_experiments/orthogonal_1b_8b_bridge_gate/results/heldout_report.md). Each of five domains contributed two reserved families. The paired bootstrap resampled whole families within domains and reselected the strongest comparator on each draw. With seed 513071, 10,000 draws covered 243 multiplicity patterns. Each tail used 0.025/3.

- **A. Routing.** The Super-Subject scored 48.80% against 46.93% for Qwen2.5-Coder-7B-Instruct (+7 answers, +1.87 pp, adjusted interval [-1.93, +3.78] pp). Math improved from 32.00% to 37.33% and clinical from 26.67% to 30.67%. Python (44.00%), SQL (81.33%) and logic (50.67%) tied. The direction agrees with [earlier routing](../03_behavioral_algebra/E_empirical_large_experiments/label_free_lcb_and_post_emergence_flow/results/heldout.md) (+6.40 pp) and [7B validation](E_empirical_large_experiments/orthogonal_1b_8b_bridge_gate/results/validation.md) (+3.47 pp). With just 10 families the interval spans zero. Only inference was label-free. Training the router used 450 labeled screen and probe items, followed by validation selection.
- **B. Standalone receiver.** Merged SmolLM2-1.7B-Instruct scored 22.93% vs 28.80% for TinyLlama-1.1B (-5.87 pp, adjusted [-13.79, -1.89] pp). It gained one answer over unchanged SmolLM2 (22.67%, +0.26 pp using displayed rates). Calibration and general PPL ratios of 0.9995x and 1.0056x satisfied the 1.01x feasibility cap. General prose affected step selection. Technical PPL of 1.0013x was descriptive. These rank-32 linear MLP edits on a fixed cross-tokenizer backbone failed to reproduce the routed target on new families.
- **C. Scale forecast.** Against `Qwen/Qwen2.5-7B` at `d149729398750b98c0af14eb82c78cfe92750796`, best-control minus forecast KL was -0.035187 nats (adjusted [-0.065322, -0.004647]). Stage 1 fixed damping at 0.0 and enabled 0/8 clusters. This tested abstention. The forecast equaled temperature-scaled 3B, which trailed unchanged 3B. Descriptive NLL gain was -0.053146 nats.

Attempt 1 aborted at Sandbox `Volume.commit()` with 0 held-out items loaded and 0 base-7B cache entries. Attempt 2 ran in a mounted [`@app.function`](E_empirical_large_experiments/bridge_stage2_function_runner/). The [recovery receipt](E_empirical_large_experiments/orthogonal_1b_8b_bridge_gate/results/heldout_recovery_receipt.json) links both attempts to the outputs. The [catalog](../tooling/prescale_readiness/EXPERIMENTS.md) describes the required offline checks.

## When does generation help?

- [Analytic readout polish](C_controlled_small_experiments/hypernet_prior_plus_analytic_readout_polish/results/heldout_report.md) reduced error on 32/32 teachers. Gradient replay reached lower error at higher modeled FLOPs. [Clean generation](C_controlled_small_experiments/nonlinear_superposition_vs_linear_nullspace/results/heldout_report.md) beat linear editing at M/d >= 2 and lost at M/d = 1. Fresh background drift increased at high load.
- The [chunked generator](D_reproduced_medium_experiments/unstarved_chunked_hypernetwork_bakeoff/results/heldout_report.md) matched 16/16 specializations from familiar bases. The [dense synthesis study](E_empirical_large_experiments/clean_slate_dense_transformer_synthesis/results/heldout_report.md) matched 2/5. Only the small binary KL gain passed. Removing trunk modulation with true polish improved KL from 0.306489 to 0.232428. Free-form completions collapsed to two token IDs. See [O4J](../CONCEPTS.md#o4j-assignment-and-polish-controls).
- [Controlled widening](C_controlled_small_experiments/shared_dense_growth_vs_compartmentalized_experts/results/heldout_report.md) gained two answers over repacking, with a descriptive interval spanning zero. [Larger receivers](E_empirical_large_experiments/elastic_dense_expansion_and_repacking_1b_8b/results/heldout_report.md) passed 0/5 comparisons. Repacking led at 319/1200 but exceeded the general PPL cap (1.0571203 vs 1.01). Handoff got 266/600 final answers and 238/600 complete chains. See [O4K](../CONCEPTS.md#o4k-matched-families-and-two-hop-scoring) and the [recovery receipt](E_empirical_large_experiments/elastic_expansion_stage2_recovery_runner/results/heldout_recovery_receipt.json).
