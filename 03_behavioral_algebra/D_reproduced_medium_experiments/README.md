# Comparing a target with a weight merge

The [cross-family study](../E_empirical_large_experiments/cross_family_llm_synthesis/) evaluates same-backbone Linear and TIES merges on the same choices as the routed behavioral target. Compare their [per-task scores](../E_empirical_large_experiments/cross_family_llm_synthesis/results/heldout.json) with the individual contributors and the exported receiver. A routed prediction can require several model calls.

[AlphaEdit](../../04_weight_decoding/D_reproduced_medium_experiments/alphaedit/) constrains a write to preserve other responses. [Recurrent parameter generation](../../04_weight_decoding/D_reproduced_medium_experiments/recurrent_parameter_generation/) compares how a decoder writes the requested behavior into weights.
