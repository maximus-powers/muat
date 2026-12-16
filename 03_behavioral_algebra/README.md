# Behavioral algebra

A fingerprint records a subject's responses on a panel. What should one receiver do when two subjects disagree? Behavioral algebra takes aligned readings `Y^N` and constructs a target `Y*`. It can transfer a contrast, choose a specialist for each task or extend a trajectory across scales.

Start with the [worked example](human-media/README.md), [prior work](A_related_works/README.md) and [conditional bounds](B_theory/README.md). The [Python package](behavioral-algebra/README.md) builds targets without loading a decoder. [Weight decoding](../04_weight_decoding/README.md) tests how closely executable weights can realize them.

## Evidence

- In the [controlled study](C_controlled_small_experiments/specialist_pareto_and_secant/results/heldout.md), the eight-block dual receiver regressed on all 16 home-domain comparisons.
- The [reproductions](D_reproduced_medium_experiments/README.md) distinguish a weight merge from an ensemble that calls several models.
- In the [language model study](E_empirical_large_experiments/cross_family_llm_synthesis/results/heldout.md), none of the three primary comparisons cleared its adjusted decision rule. A useful target and an accurate receiver require separate evidence.
