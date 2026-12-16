# Behavioral algebra

A fingerprint records a subject's responses on a panel. What should one receiver do when two subjects disagree? Behavioral algebra takes aligned readings `Y^N` and constructs a target `Y*`. It can transfer a contrast, choose a specialist for each task or extend a trajectory across scales.

Start with the [worked example](human-media/README.md), [prior work](A_related_works/README.md) and [conditional bounds](B_theory/README.md). The [Python package](behavioral-algebra/README.md) builds targets without loading a decoder. [Weight decoding](../04_weight_decoding/README.md) tests how closely executable weights can realize them.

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
