# Observation protocols and pre-tuning

![Observation protocols and pre-tuning](fig2_observation_ladder_and_pretuning.png)

The archived figure and its [generation script](modal_m4_benchmarks_and_figures.py) come from the same milestone study. The script records input data and rendering settings.

### Class membership across architectures

![Class membership across architectures](probex.png)

[Reported measurements](../../D_reproduced_medium_experiments/probex/README.md) · [Regenerate with Python](probex.py)

### Which behavior transfers across families?

![Raw ridge predicts choice contrasts, and the open channel predicts text loss levels. No reserved arm improves on mean four-choice accuracy.](overnight_fingerprinting_progression.png)

B1 previously covered all 16 families. This paired comparison uses 12 for
development and four for the reserved evaluation. The left panel shows
the development score of each frozen arm. Selection can favor the winning
2B arm there. The right panel holds each fit fixed. All four reserved
families contributed open text, with 35 eligible rows from 19 parents
in the full cohort and 19 rows in the deduplicated cohort.

T3 uses contrasts on 256 choice items. Text items are 32 individual byte
losses. Centering the eight domain losses removes the overall level, and
the combined arm then fails to beat the training mean in either cohort.

[All channels and metrics](../../E_empirical_large_experiments/probe_multichannel_joint_v2/README.md) · [SVG](overnight_fingerprinting_progression.svg) · [Regenerate from committed JSON](plot_overnight_fingerprinting_progression.py)
