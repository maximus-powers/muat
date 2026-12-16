# Exploratory Panel-Reuse Scope

The 256 items in this evaluation come from `cross_family_llm_synthesis`.
The current split repacks 192 previously scored test items and 64 prior
validation items. The splits are disjoint within this study. Both contrasts,
their adjusted p-values and their intervals provide paired exploratory
evidence on a reused panel. The `orthogonal_1b_8b_bridge_gate/` study is
reserved for independent confirmation on fresh items.

## A. Native decoding versus the original cyclic baseline

On SmolLM2-360M, the native configuration answered 177 of 256 questions
correctly, compared with 133 for the cyclic baseline. The gain was **17.1875
percentage points** (95% interval 12.109375 to 22.265625, adjusted p = 0.00002).

The frozen validation KL rule selected `small_3_65536_256` among eligible
native configurations. It answered [125 of 192 validation questions](validation.md)
correctly. The comparison covers complete configurations. Changes to the
observations, solver, sites and capacity prevent attributing the gain to
any one component. The native and cyclic anchor perplexity ratios were
1.0081115894086587 and 1.0081969529047432, respectively. Both passed the
1.01 limit.

## B. Anchor-keyed routing versus unmodified receivers

| Receiver | Gated correct | Base correct | Change in correct answers |
| --- | ---: | ---: | ---: |
| SmolLM2-360M | 139/256 | 134/256 | +5 |
| Qwen2.5-0.5B | 206/256 | 209/256 | -3 |

Averaging paired accuracy differences equally across receivers gave **+0.390625
percentage points** (95% interval -1.3671875 to +2.1484375, adjusted
p = 0.82846). The changes went in opposite directions, and the interval
includes zero. Both gated receivers had a perplexity ratio of 1.0000 to
their respective bases on the 64 calibration anchors. This satisfies the
1.005 limit. The router uses these anchors as abstention keys, so the result
does not establish preservation on unseen text.

## Paired inference

The [saved results](heldout.json) use the frozen scorer's one-sided
sign-flip tests on 208 clusters. Each set of four factual variants shares
a sign. The scorer used 99,999 draws, an add-one correction and a Bonferroni
adjustment for two contrasts. The supplemental 95% intervals are marginal
percentile intervals from 100,000 paired bootstrap draws. Each draw resamples
whole clusters within domains and preserves both receivers' outcomes
together. The [pre-evaluation record](panel_reuse_scope.json) specifies
the resampling method. All estimates use the saved pairs.
