# Behavior after surgical edits

![Behavior after surgical edits](fig5_zoo1_exp1_surgical_editing.png)

The archived figure and its [generation script](modal_zoo1_guarded_oneshot_runner.py) come from the same milestone study. The script records input data and rendering settings.

### Target preference after 1,000 edits

![Target preference after 1,000 edits](alphaedit.png)

[Reported measurements](../../D_reproduced_medium_experiments/alphaedit/muat/README.md) · [Regenerate with Python](alphaedit.py)

### Collateral effects and attribution at 32 edits

![Anchor perplexity returned near Base on both models. Strict attribution reached 29 of 32, while paraphrase flips remained rare.](overnight_editing_progression.png)

Strict leave-one-edit-out (LOEO) credits a newly correct prompt only
when omitting that edit and refitting removes the hit. EarlyMidRoute (4C)
reached 29/32 on both models. It flipped 8/64 paraphrases on Pythia
and 15/64 on SmolLM2. On the same subjects, replacing five
post-subject verbs together (4D) reduced flips to 5/64 and 11/64.
The paired 95% interval included zero for Pythia and lay below zero for
SmolLM2. These substitutions failed to improve transfer. The study reused
the split, and some evaluation names were visible before fitting.

[Sequential writes](../../C_controlled_small_experiments/multiblock_editing_and_merging/README.md) · [Bounded writes](../../C_controlled_small_experiments/multiblock_collateral_hillclimb_v2/README.md) · [Routing](../../C_controlled_small_experiments/causal_subject_routing_v3/README.md) · [Verb substitutions](../../C_controlled_small_experiments/relation_frame_paraphrase_v4/README.md) · [SVG](overnight_editing_progression.svg) · [Regenerate from committed JSON with Python](plot_overnight_editing_progression.py)
