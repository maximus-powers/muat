# Behavioral algebra

A fingerprint records a subject's responses on a panel. What should one receiver do when two subjects disagree? Behavioral algebra takes aligned readings `Y^N` and constructs a target `Y*`. It can transfer a contrast, choose a specialist for each task or extend a trajectory across scales.

Start with the [worked example](human-media/README.md), [prior work](A_related_works/README.md) and [conditional bounds](B_theory/README.md). The [Python package](behavioral-algebra/README.md) builds targets without loading a decoder. [Weight decoding](../04_weight_decoding/README.md) tests how closely executable weights can realize them.

## [behavioral-algebra 0.7.0](behavioral-algebra/src/behavioral_algebra/vertex_champion_and_mink_gate.py)

Select one donor per prompt cluster on out-of-fold scores, screen paired Min-K% canaries and project edits onto receiver directions.

On the [open atlas](../02_behavioral_fingerprinting/E_empirical_large_experiments/wild_hub_10k_atlas_and_isotropic_rosetta/results/heldout_report.md), the screen caught 398/398 planted exposures and flagged 4/398 clean controls. These controls cannot establish pretraining membership. In the [frozen-vocabulary pilot](../04_weight_decoding/E_empirical_large_experiments/pareto_pilot_track_a_frozen_vocab_3b_8b_unmodified_harness/results/heldout_report.md), the champion plus projected contrast trailed stock at 3B (50/80 vs 51/80) and 7B (55/80 vs 57/80). Confirmation stayed permanently sealed before any claim.

See the [41-study catalog](../tooling/prescale_readiness/EXPERIMENTS.md#atlas-and-compiler-results) for the evaluation rules and the status of each run.

## [behavioral-algebra 0.6.0](behavioral-algebra/src/behavioral_algebra/exposure.py)

Install `behavioral-algebra[exposure]` for Shi et al. Min-K% with a renamed twin as the primary quarantine rule. Keep order and residual alerts separate. See the [ablation settings](behavioral-algebra/configs/exposure.json).

[Planted exposure](E_empirical_large_experiments/wild_hub_1k_stratified_ingestion_and_decontamination/results/heldout_report.md) was detected on 237/237 donors with no false alarms. The union failed with 12/237 false alarms. Actual membership is unknown. Routing plateaued at 44/128 versus 55/128 for the best screened single. [Readout transfer](E_empirical_large_experiments/frontier_scale_deltas_and_cot_trajectory_cones/results/heldout_stage2/summary.json) passed 2/24 comparisons, both on planted errors at 3B. No paired or final-answer comparison passed.

## Confirmed mechanisms, falsified hypotheses and exact boundary conditions

| Confirmed mechanism | Falsified hypothesis | Exact boundary conditions |
|---|---|---|
| [Family-wise routing](D_reproduced_medium_experiments/non_diluting_pareto_consensus_under_wild_pollution/results/heldout_report.md) passed 3/3 tests. | The gain required interior mixtures. | All 12 routes used vertices. At 90% pollution the strongest donor tied at 487/720. Specialist routing gained 259/720. Labeled fit precedes prompt-only inference. |
| Centered search followed by raw reranking retrieved 9,927/10,000 IDs. | Median latency describes slow queries. | One synthetic graph, 160,000 rows, 2.567 ms median and 68.73 ms p99. Ranks 10 and 11 tied on identical vectors in 43/1,000 queries. |

Version 0.5.0 provides [pareto](behavioral-algebra/src/behavioral_algebra/pareto.py), [atlas](behavioral-algebra/src/behavioral_algebra/atlas.py) and [consensus ablations](behavioral-algebra/configs/consensus.json). A behavioral clone group is an empirical grouping on a fixed panel.

The [35 public Lean theorems on gauge and block geometry](../04_weight_decoding/B_theory) use exact arithmetic. For the [probe section](../04_weight_decoding/B_theory/WeightDecoding/ProbeSection.lean), supply a positive-diagonal QR of the **square**, covariant probe cross-matrix. A one-dimensional identity embedding, unit probe and unit observation give cross-matrix 1 at depth zero, so the hypotheses have an instance. This establishes neither rank for a particular panel nor numerical stability. The global orthogonal frame leaves the readout unchanged. Rounding and tying the readout to the embedding require separate checks.

## Evidence

- In the [controlled study](C_controlled_small_experiments/specialist_pareto_and_secant/results/heldout.md), the eight-block dual receiver regressed on all 16 home-domain comparisons.
- The [reproductions](D_reproduced_medium_experiments/README.md) distinguish a weight merge from an ensemble that calls several models.
- In the [language model study](E_empirical_large_experiments/cross_family_llm_synthesis/results/heldout.md), none of the three primary comparisons cleared its adjusted decision rule. A useful target and an accurate receiver require separate evidence.

## Routing and extrapolation

[Behavioral algebra 0.4.0](behavioral-algebra/CHANGELOG.md) adds cross-seed consensus, trajectory denoising and two-hop routing. The [cross-family comparison](E_empirical_large_experiments/cross_family_llm_synthesis/) includes Linear and TIES reproductions. Their same-backbone weight merges and the routed target have different inference costs.

The [prompt-only router](E_empirical_large_experiments/label_free_lcb_and_post_emergence_flow/results/heldout.md) solved 213/250 against 197/250 for the strongest single specialist. It used labels during development. Python and SQL reused 41/50 and 40/50 problems from the earlier study. The 7B forecast lost to unchanged 3B by 0.000802814 nats of forward KL.

In the [blinded orbit study](E_empirical_large_experiments/compact_anchor_and_verifier_purification/results/heldout.md), neither compact transport nor precision pooling cleared its bound. Verifier-guided self-training gained one correct answer in 256 with a lower bound of zero. This single small receiver provides no evidence for a general self-improvement rule.

## Where does a forecast travel?

On [24 known SmolLM2 trajectories](E_empirical_large_experiments/generalist_manifold_denoising_and_fusion/results/heldout_report.md), forecasting reduced KL by 0.0719 nats against the stronger control. Consensus gained 95 answers overall, 86 on singles. Handoff missed its composite bound.

The Transformer-trained predictor failed to improve on unchanged midpoints or raw single seeds on these 36 Mamba trajectories. In a separate [mixed-bank comparison](E_empirical_large_experiments/cross_architecture_manifold_transfer/results/heldout_report.md), consensus beat 71/90 donors but trailed the reselected maximum by 17 answers. The fixed-winner interval crossed zero. [O3L](../CONCEPTS.md#o3l-trajectory-transfer) separates the two questions.

See the [experiment catalog](../tooling/prescale_readiness/EXPERIMENTS.md) for intervals, checkpoint identities and replay limits.
