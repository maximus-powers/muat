# Seed C validation evaluation

The 72 family clusters contain 576 binary tasks. Each draw keeps all eight observations together. Negative differences favor the generator. Upper bounds use one-sided Bonferroni control across four conjunctive gates.

| Gate | Pass | Estimate | Adjusted upper bounds |
| --- | --- | --- | --- |
| Assignment | False | KL 0.325861, max PPL ratio 1.003649 | mean 0.000387, shuffle 0.000035 |
| Scaling | False | R squared -4.842460 | active minus random 0.001448 |
| Comparators | False | accuracy 0.487847 | linear 0.154514, editor 0.000000 |
| Zoo | False | strongest 0.585069 | max minus generated 0.199653 |

Exact assignment accuracy is 0.6 with permutation p = 0.09166666666666666. The validation scaling fit uses the same development observations as its diagnostic. Only a separately authorized confirmation can assess out-of-sample forecasting.

## Neural trunk and foreign teacher controls

Forward KL uses identical binary continuations. The exploratory intervals resample whole families.

| Arm | Mean KL |
| --- | --- |
| foreign_polished | 0.18269137 |
| foreign_pure | 0.18267102 |
| full | 0.32586064 |
| mean_polished | 0.18277914 |
| mean_pure | 0.18271961 |
| mean_true_polish | 0.18261817 |
| prior_true | 0.23070812 |
| pure | 0.32664621 |
| pure_mean | 0.32684665 |
| pure_shuffle | 0.32652020 |
| shuffled_true | 0.32602176 |

| Paired difference | Mean | 95% lower | 95% upper |
| --- | --- | --- | --- |
| foreign_polished_minus_mean_polished | -0.00008777 | -0.00425314 | 0.00420646 |
| foreign_polished_minus_mean_true_polish | 0.00007320 | -0.00049323 | 0.00063814 |
| foreign_pure_minus_mean_pure | -0.00004858 | -0.00034688 | 0.00024119 |
| full_minus_prior_true | 0.09515253 | 0.08626950 | 0.10348350 |
| full_minus_shuffled_true | -0.00016111 | -0.00039205 | 0.00007742 |
| pure_minus_pure_mean | -0.00020044 | -0.00048133 | 0.00008265 |
| pure_minus_pure_shuffle | 0.00012601 | 0.00001250 | 0.00023470 |

## Greedy continuation

Every model produces 24 tokens per prefix. Distinct trigrams measure repetition only. NLL uses the real continuation text.

| Model | Solved of 24 | Prose NLL | Distinct trigrams |
| --- | --- | --- | --- |
| A0 | 0 | 14.38200 | 0.9432 |
| A1 | 0 | 14.78051 | 0.9773 |
| A2 | 0 | 14.73074 | 0.9034 |
| A3 | 0 | 15.15761 | 0.8580 |
| A4 | 0 | 14.42810 | 0.9602 |
| B0 | 0 | 16.37816 | 0.8011 |
| B1 | 0 | 16.54236 | 0.7557 |
| B2 | 0 | 16.27596 | 0.7557 |
| B3 | 0 | 16.47756 | 0.6534 |
| B4 | 0 | 16.57627 | 0.7386 |
| C0 | 0 | 11.55096 | 0.9261 |
| C1 | 0 | 11.66511 | 0.8864 |
| C2 | 0 | 11.66773 | 0.9034 |
| C3 | 0 | 11.72165 | 0.9375 |
| C4 | 0 | 11.96279 | 0.9148 |
| full | 0 | 9.72676 | 0.1136 |
| prior | 0 | 9.88174 | 0.0455 |
| pure | 0 | 9.72674 | 0.1250 |
