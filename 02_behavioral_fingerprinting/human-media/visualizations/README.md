# Observation protocols and pre-tuning

![Observation protocols and pre-tuning](fig2_observation_ladder_and_pretuning.png)

The archived figure and its [generation script](modal_m4_benchmarks_and_figures.py) come from the same milestone study. The script records input data and rendering settings.

### Class membership across architectures

![Class membership across architectures](probex.png)

[Reported measurements](../../D_reproduced_medium_experiments/probex/README.md) · [Regenerate with Python](probex.py)

### Which behavior transfers across families?

![The pre-registered 2B combined ridge scored below zero on relative text loss. The exploratory 2C normalized ridge scored 0.9273 full and 0.8602 deduplicated on the same reserved families.](overnight_fingerprinting_progression.png)

B1 previously covered all 16 families. This paired comparison uses 12 for
development and four for the reserved evaluation. The left panel shows
the development score of each frozen arm. Selection can favor the winning
2B arm there. The right panel holds each fit fixed. All four reserved
families contributed open text, with 35 eligible rows from 19 parents
in the full cohort and 19 rows in the deduplicated cohort.

Raw ridge led on T3 contrasts across 256 choice items. The 2B open ridge
predicted both the uncentered loss level across eight domains and the 32
individual text losses. The separately selected combined ridge missed the
relative profile. Both predictor and penalty changed between domain fits.

The bars compare relative byte-NLL on identical rows. Pre-registered 2B
combined ridge scored -0.9938 full and -3.0464 parent-deduplicated.
The development-selected 2C `ScaleNormalizedNLLOnly-OpenRidge` scored
0.9273 and 0.8602. Raw NLL ridge scored higher after deduplication (0.8870).
The 2C design followed the 2B results, so this exploratory post-lockbox
diagnostic provides no independent cohort confirmation.

[2B results](../../E_empirical_large_experiments/probe_multichannel_joint_v2/README.md) · [All nine 2C arms](../../E_empirical_large_experiments/probe_relative_normalization_v3/README.md) · [SVG](overnight_fingerprinting_progression.svg) · [Regenerate from committed JSON](plot_overnight_fingerprinting_progression.py)
