# Behavioral algebra

A fingerprint records a subject's responses on a panel. What should one receiver do when two subjects disagree? Behavioral algebra takes aligned readings `Y^N` and constructs a target `Y*`. It can transfer a contrast, choose a specialist for each task or extend a trajectory across scales.

Start with the [worked example](human-media/README.md), [prior work](A_related_works/README.md) and [conditional bounds](B_theory/README.md). The [Python package](behavioral-algebra/README.md) builds targets without loading a decoder. [Weight decoding](../04_weight_decoding/README.md) tests how closely executable weights can realize them.

## [behavioral-algebra 0.8.0](behavioral-algebra/src/behavioral_algebra/base_family_headroom.py)

### Which receiver can absorb the target?

Hold the requested edit fixed. [Study 45](../04_weight_decoding/E_empirical_large_experiments/flagship_architecture_shootout_dense_nonuniform_circuit_moe/ANALYSIS_PLAN.md) asked for
one extra logit on the first answer token while protecting a separate set of
keys. The [headroom diagnostic](behavioral-algebra/configs/base_family_headroom.json)
measures available directions and activation concentration. Selection uses
the observed reduction in error per billion parameters among receivers that
pass the prose, repetition and stopping checks.

At 128 tokens no stock family stopped naturally. The exploratory
[512-token repeat](../04_weight_decoding/E_empirical_large_experiments/flagship_architecture_shootout_dense_nonuniform_circuit_moe/RESULTS.md) separated three possible answers.
Llama had the lowest residual (0.5104) but failed all three checks. Mistral
had the most spectral headroom (0.999812) but increased repetition. Only
Qwen2 passed, with clean gain 0.09595 per billion parameters. One eligible
family cannot validate a ranking rule.

A related test asks where to apply the edit. In [Study 44](../tooling/prescale_readiness/EXPERIMENTS.md#study-44-which-layers-need-experts),
the high-load mask gained 4.991 percentage points over all-layer routing at
3B. Reversing the ranking cost just 0.029 points. Keeping dense layers helped,
while evidence that the ranking identified uniquely useful layers was weak.

## [behavioral-algebra 0.7.1](behavioral-algebra/src/behavioral_algebra/vertex_champion_and_mink_gate.py)

Select one donor per prompt cluster on out-of-fold scores, screen paired Min-K% canaries and project edits onto receiver directions.

The [10,000-entry atlas](../02_behavioral_fingerprinting/E_empirical_large_experiments/wild_hub_10k_atlas_and_isotropic_rosetta/heldout/heldout_summary.json) yielded 559 fingerprint-bearing reserved donors. Min-K% caught 559/559 planted exposures and allowed 6,516/7,267 donor-benchmark pairs (89.67%). Neither metric identifies actual training membership.

In the [3B and 7B comparison](../04_weight_decoding/E_empirical_large_experiments/pareto_pilot_track_a_frozen_vocab_3b_8b_unmodified_harness/results/stage2/measurements.json), only the 7B champion, global convex mixture and R1-only variant passed both retention checks. No static edit established a benchmark gain on the 293-item panel. See the [45-study catalog](../tooling/prescale_readiness/EXPERIMENTS.md#atlas-and-compiler-results).

## [behavioral-algebra 0.6.0](behavioral-algebra/src/behavioral_algebra/exposure.py)

Install `behavioral-algebra[exposure]` for Shi et al. Min-K% with a renamed twin as the primary quarantine rule. Keep order and residual alerts separate. See the [ablation settings](behavioral-algebra/configs/exposure.json).

On the [1,000-entry panel](E_empirical_large_experiments/wild_hub_1k_stratified_ingestion_and_decontamination/results/heldout.json), Min-K% caught 172/172 planted exposures (100% recall) with 0/172 false alarms. The union of screens flagged three clean controls. In [trajectory transfer](E_empirical_large_experiments/frontier_scale_deltas_and_cot_trajectory_cones/results/heldout.json), the 1.5B cone scored 25/32 versus 24/32 on GSM8K-CoT. The 3B cone scored 26/32 versus 25/32. Min-K% quarantined both MATH-500 cone results.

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
- In [cross-family synthesis](E_empirical_large_experiments/cross_family_llm_synthesis/results/heldout.json), the edit reached 38/128 ARC-Challenge answers versus 36/128 for stock (p = 0.625). The paired interval included zero.

## Routing and extrapolation

[Behavioral algebra 0.4.0](behavioral-algebra/CHANGELOG.md) adds cross-seed consensus, trajectory denoising and two-hop routing. A router can consult several specialists at inference. A compiled receiver must answer on its own.

The [routing edit](E_empirical_large_experiments/label_free_lcb_and_post_emergence_flow/results/heldout.json) and [compact anchor subtraction](E_empirical_large_experiments/compact_anchor_and_verifier_purification/results/heldout.json) each tied stock at 36/128 on ARC-Challenge. Neither paired interval rules out a loss or a gain.

## Where does a forecast travel?

On [256 reserved GSM8K problems](E_empirical_large_experiments/generalist_manifold_denoising_and_fusion/results/heldout_receipt.json), linear and spherical merges each scored 1/256 strict matches. The fraction specialist also scored 1/256, the Python specialist 2/256 and stock 6/256. Neither merge improved on the stronger donor.

The Transformer-trained predictor failed to improve on unchanged midpoints or raw single seeds on these 36 Mamba trajectories. In a separate [mixed-bank comparison](E_empirical_large_experiments/cross_architecture_manifold_transfer/results/heldout_report.md), consensus beat 71/90 donors but trailed the reselected maximum by 17 answers. The fixed-winner interval crossed zero. [O3L](../CONCEPTS.md#o3l-trajectory-transfer) separates the two questions.

See the [experiment catalog](../tooling/prescale_readiness/EXPERIMENTS.md) for intervals, checkpoint identities and replay limits.
