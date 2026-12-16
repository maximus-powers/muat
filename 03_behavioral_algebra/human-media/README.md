# Which answer should the receiver copy?

A coding model and a math model may split the same answer into different tokens. Give both the same prompt and a short list of possible answers. Score each answer using the same span boundaries and rule. Each coordinate now refers to an outcome that both models can score.

---

## Transfer a contrast

Measure how a specialist changes its base model's preference for each answer. Add that difference in centered log probabilities to another model's profile and normalize. This analogy transfers a direction between tokenizers. Its interpretation depends on the shared outcomes. Reverse the direction and shuffle the pairings to check what the alignment contributes.

---

## Combine specialties

A Pareto super-subject would preserve each specialist's strength. Use validation data to choose a specialist in each task subspace only when it beats the baseline and chance by the required margins. Otherwise keep the fallback. Test each task separately.

In the [192-item comparison](../E_empirical_large_experiments/cross_family_llm_synthesis/results/heldout.md), Linear and TIES merges scored 38.5% and 20.3%. The routed target scored 85.4%, four answers behind the best single specialist. That target still needs a receiver.

---

## Project a change across scales

The difference between neighboring profiles on a log-size grid gives a local direction. Compare consecutive directions on validation data. When the path bends, shorten the extrapolation. This curvature clamp limits the proposed step. Compare it with sharpening the last profile by temperature scaling, which preserves the ranking.

[Reading the comparisons](visualizations/README.md) · [What the bounds require](../B_theory/README.md)
