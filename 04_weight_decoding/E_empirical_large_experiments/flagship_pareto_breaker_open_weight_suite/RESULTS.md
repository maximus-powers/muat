# Development measurements

Selection has 128 items and calibration has 120. Percentages are suite
macros with equal weights and half weight per AIME year. The 10-suite
panel excludes MBPP+. The last three columns pool both sets of 64 prose
passages. Repetition is the mean percentage of duplicate four-grams after
removing one terminal EOS. PPL weights each teacher-forced token equally.

| Size | Arm | 10 select | 10 cal | 11 select | 11 cal | MBPP select | MBPP cal | EOS | Repeat | PPL |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3B | Stock | 42.71 | 39.35 | 45.65 | 43.34 | 75.00 | 83.33 | 100.00 | 0.415 | 18.5031 |
| 3B | MoE* | 10.00 | 9.88 | 9.09 | 8.98 | 0.00 | 0.00 | 25.78 | 0.405 | 89.3697 |
| 3B | TIES* | 40.93 | 40.71 | 43.27 | 43.83 | 66.67 | 75.00 | 100.00 | 0.405 | 18.5339 |
| 3B | A | 46.05 | 36.96 | 48.68 | 40.42 | 75.00 | 75.00 | 99.22 | 1.153 | 18.4862 |
| 3B | B1 | 41.88 | 42.22 | 44.89 | 45.20 | 75.00 | 75.00 | 99.22 | 0.515 | 18.7450 |
| 3B | C PEER | 45.81 | 41.31 | 47.71 | 44.37 | 66.67 | 75.00 | 99.22 | 1.186 | 18.5052 |
| 3B | C shrinkage | 44.26 | 40.60 | 46.30 | 43.72 | 66.67 | 75.00 | 100.00 | 0.470 | 18.4995 |
| 7B | Stock | 49.93 | 46.60 | 52.97 | 48.42 | 83.33 | 66.67 | 99.22 | 0.585 | 16.8392 |
| 7B | MoE* | 5.83 | 6.67 | 5.30 | 6.06 | 0.00 | 0.00 | 1.56 | 5.758 | 277505.2524 |
| 7B | TIES* | 5.83 | 12.38 | 6.82 | 12.01 | 16.67 | 8.33 | 32.81 | 35.161 | 281.0281 |
| 7B | A | 49.93 | 47.57 | 53.72 | 49.30 | 91.67 | 66.67 | 99.22 | 0.555 | 17.1153 |
| 7B | B1 | 48.38 | 48.96 | 52.32 | 50.57 | 91.67 | 66.67 | 97.66 | 0.605 | 17.0075 |
| 7B | C PEER | 49.81 | 47.29 | 53.61 | 48.29 | 91.67 | 58.33 | 100.00 | 0.599 | 16.8408 |
| 7B | C shrinkage | 47.55 | 45.62 | 51.56 | 46.78 | 91.67 | 58.33 | 98.44 | 0.750 | 16.8478 |
| 32B | Stock | 55.86 | 59.22 | 59.11 | 60.65 | 91.67 | 75.00 | 100.00 | 0.258 | 12.9797 |
| 32B | MoE* | 8.33 | 8.33 | 7.58 | 7.58 | 0.00 | 0.00 | 0.00 | 98.365 | 17601.5759 |
| 32B | TIES* | 18.81 | 27.68 | 23.16 | 30.47 | 66.67 | 58.33 | 0.78 | 21.078 | 39.5241 |
| 32B | A | 55.86 | 60.88 | 59.11 | 62.17 | 91.67 | 75.00 | 100.00 | 0.261 | 12.9823 |
| 32B | C PEER | 53.77 | 55.47 | 57.22 | 57.24 | 91.67 | 75.00 | 100.00 | 0.214 | 12.9772 |

## What the development scores support

3B A improved the clean macro on selection by 3.33 points and lost 2.39
points on calibration. B1 reversed direction and raised prose perplexity.
3B C PEER led the other router on both question splits, while its pooled
repetition rose from 0.415% for Stock to 1.186%. Shrinkage stayed within
the registered retention tolerances. At 7B, A tied Stock on selection
and gained 0.97 points on calibration. B1 gained 2.36 points on
calibration but lost natural stops. At 32B, A tied on selection and
gained 1.67 points on calibration. C PEER trailed on both.

TIES* and MoE* are Unscreened External-Hub Same-Shape Reference Controls.
Several collapsed, including both at 32B. These scores cannot establish
a general disadvantage of mergekit. The comparison changes both donor
provenance and method. The 17-arm confirmation roster retains the small
controls, including the low-EOS 7B MoE*. See [resource accounting](comparison.md).

## Stability and exclusions

The original stock and control receipts omitted raw generated IDs. Whole
split recaptures matched all 1,152 original completion hashes, recorded
counts, stop flags and teacher-forced log probabilities. The first 32B
Stock selection recapture reproduced the text but changed pooled PPL by
+0.00059070. The second matched. Two 32B MoE* calibration recaptures
agreed with each other but differed from all 64 original texts. The third
matched. Original measurements stay fixed. [Capture identities](token_identity.json)
include alternate attempts. GPU regeneration can vary even when CPU
replay from one saved witness agrees within 5.56e-17.

The counters cover 19 x 128 = 2,432 development passages. The separate
[smoke receipts](selection_smoke.json) use the first two selection rows
per native panel and two selection passages. They add no observations.
An initial LightEval adapter required literal question text in the detail
record. The final run accepts the pinned native index when the text is
absent and rejects out-of-range or duplicate assignments.

There are zero held-out scores at this freeze and no demonstrated
held-out Pareto gain. The trials address one donor lineage and selected
subsets of public benchmarks. They establish no theorem.
