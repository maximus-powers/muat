# Decoder rank and search

![Decoder rank and search](fig9_zoo1_c_suite_decoder_rank_twins_and_search.png)

The archived figure and its [generation script](modal_render_c_suite_figures.py) come from the same milestone study. The script records input data and rendering settings.

### CIFAR-10 warm-start accuracy

![CIFAR-10 warm-start accuracy](sane.png)

[Reported measurements](../../D_reproduced_medium_experiments/sane/README.md) · [Regenerate with Python](sane.py)

### OpenBookQA accuracy (%)

![OpenBookQA accuracy (%)](text_to_lora.png)

[Reported measurements](../../D_reproduced_medium_experiments/text_to_lora/README.md) · [Regenerate with Python](text_to_lora.py)

### Capability error on five held-out checkpoints

![Capability error on five held-out checkpoints](llm_weight_decoding.png)

[Reported measurements](../../E_empirical_large_experiments/llm_weight_decoding/README.md) · [Regenerate with Python](llm_weight_decoding.py)

### Classifier calibration and adapter recovery

![Classifiers beat zero weights on the reused residual panel. At 410M, OwnProbe refinement produced exact answers on only one pair.](overnight_decoding_progression.png)

On CIFAR-100, probe ridge alone beat zero weights. The paired comparison
leaves the effect of skip augmentation unresolved. On Pythia-70M, the
finite operator bound fell on both panels. At cap 1, refining the six-step
adapter weights against probe KL raised disjoint answer loss and lowered
compositional byte NLL to 2.6677, below Base at 2.8152. Two of four pairs
improved over linear. S1+S5 supplied 93.3% of the net improvement.
Compositional token accuracy reached 36.38%, with 0% exact answers.

On Pythia-410M, validation-selected Top4Refined beat Base on byte NLL
for all four pairs. The locked and selected OwnProbe refinements scored
5/256 and 2/256 exact answers, respectively, all on S0+S4. Both teacher
and receiver grew. Exact completion across pairs remains on HOLD.

[CIFAR-100 results](../../E_empirical_large_experiments/from_scratch_hillclimb_v2/README.md) · [Adapter results](../../C_controlled_small_experiments/transformer_lora_conic_multitoken_v3/README.md) · [Probe KL refinement](../../C_controlled_small_experiments/transformer_lora_secant_kl_v4/README.md) · [Scale comparison](../../C_controlled_small_experiments/transformer_lora_scale_gate_410m_v5/README.md) · [SVG](overnight_decoding_progression.svg) · [Regenerate from committed JSON with Python](plot_overnight_decoding_progression.py)

---

## Reading the refinement figures

These are specifications for the [behavioral refinement studies](../../README.md). Each figure should name the subjects, input split, metric, budget and uncertainty estimate. Keep the plotting script beside its SVG or PNG and link the underlying results. The examples below describe how to interpret a comparison before any scores are available.

## Does feedback help beyond the panel?

Plot error against prefix depth for the sequential receiver and the parameter-matched parallel control. Put probe error and disjoint test error on separate axes with the same scale. Mark the depth chosen on validation. A widening gap between the panels can expose overfitting. For a compression claim, show the fidelity threshold, missed thresholds and sensitivity to input perturbations.

## Was search worth the extra work?

Plot test error against cumulative FLOPs, including rejected candidate blocks and scoring. Mark the deeper greedy run at the same cost. Show disagreement-driven probe selection separately against random probes at equal subject query counts. Extra queries change the information available to the generator.

## Whose preferences survived?

Pair each competent subject with its receiver and with the receiver after a sibling swap. Keep the same item order in every row. Show raw scores, within-model standardized profile $R^2$ and agreement on sibling disagreements. Label constant profiles and empty disagreement sets as undefined.

## Can one receiver retain several specialties?

For each task, show the standalone Super-Subject, the best validation-selected single subject, a same-backbone merge and an aligned logit ensemble. Mark the competence floor and report inference costs. For scale extrapolation, show the larger subject, its temperature-scaled predictions and the curvature-clamped secant. Separate changes in ranking from changes in confidence.

[How the blocks work](../README.md) · [Mathematical context](../../A_related_works/README.md)

---

## Behavior after surgical edits

![Behavior after surgical edits](fig5_zoo1_exp1_surgical_editing.png)

The archived figure and its [generation script](modal_zoo1_guarded_oneshot_runner.py) come from the same milestone study. The script records input data and rendering settings.

### Target preference after 1,000 edits

![Target preference after 1,000 edits](alphaedit.png)

[Reported measurements](../../D_reproduced_medium_experiments/alphaedit/muat/README.md) · [Regenerate with Python](alphaedit.py)

### Collateral effects and attribution at 32 edits

![At 32 edits, larger checkpoints gained flips only on the second wording.](overnight_editing_progression.png)

Strict leave-one-edit-out (LOEO) credits a newly correct prompt only
when omitting that edit and refitting removes the hit. EarlyMidRoute (4C)
reached 29/32 on both models. It flipped 8/64 paraphrases on Pythia
and 15/64 on SmolLM2. On the same subjects, replacing five
post-subject verbs together (4D) reduced flips to 5/64 and 11/64.
The paired 95% interval included zero for Pythia and lay below zero for
SmolLM2. These substitutions failed to improve transfer. The study reused
the split, and some evaluation names were visible before fitting.

The selected 360M route flipped 26/64 prompts. At 410M, two writes
flipped 24/64 and four writes flipped 30/64. Every flip came on the
second template, `For {subject}, the designated color is`. All ten routes
scored 0/32 on both wordings together. Two-wording transfer remains on HOLD.

[Sequential writes](../../C_controlled_small_experiments/multiblock_editing_and_merging/README.md) · [Bounded writes](../../C_controlled_small_experiments/multiblock_collateral_hillclimb_v2/README.md) · [Routing](../../C_controlled_small_experiments/causal_subject_routing_v3/README.md) · [Verb substitutions](../../C_controlled_small_experiments/relation_frame_paraphrase_v4/README.md) · [Scale comparison](../../C_controlled_small_experiments/scale_gate_paraphrase_v5/README.md) · [SVG](overnight_editing_progression.svg) · [Regenerate from committed JSON with Python](plot_overnight_editing_progression.py)
