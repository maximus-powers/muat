# Held-out evaluation

The 72 family clusters contain 576 binary tasks. Each draw keeps all eight observations together. Negative differences favor the generator. Upper bounds use one-sided Bonferroni control across four conjunctive gates.

| Gate | Pass | Estimate | Adjusted upper bounds |
| --- | --- | --- | --- |
| Assignment | True | KL 0.306489, max PPL ratio 1.003579 | mean -0.000514, shuffle -0.000375 |
| Scaling | False | R squared -42.440062 | active minus random -0.000333 |
| Comparators | False | accuracy 0.461806 | linear 0.164931, editor 0.000000 |
| Zoo | False | strongest 0.590278 | max minus generated 0.222222 |

Exact assignment accuracy is 0.4 with permutation p = 0.25833333333333336. The validation scaling fit uses the same development observations as its diagnostic. Only a separately authorized confirmation can assess out-of-sample forecasting.

## Neural trunk and foreign teacher controls

Forward KL uses identical binary continuations. The exploratory intervals resample whole families.

| Arm | Mean KL |
| --- | --- |
| foreign_polished | 0.17305814 |
| foreign_pure | 0.17044850 |
| full | 0.30648949 |
| mean_polished | 0.17052185 |
| mean_pure | 0.17024068 |
| mean_true_polish | 0.17330092 |
| prior_true | 0.23242817 |
| pure | 0.30708475 |
| pure_mean | 0.30767469 |
| pure_shuffle | 0.30744897 |
| shuffled_true | 0.30676324 |

| Paired difference | Mean | 95% lower | 95% upper |
| --- | --- | --- | --- |
| foreign_polished_minus_mean_polished | 0.00253629 | -0.00125080 | 0.00627577 |
| foreign_polished_minus_mean_true_polish | -0.00024278 | -0.00084514 | 0.00034254 |
| foreign_pure_minus_mean_pure | 0.00020783 | -0.00009405 | 0.00050985 |
| full_minus_prior_true | 0.07406131 | 0.06281918 | 0.08533528 |
| full_minus_shuffled_true | -0.00027375 | -0.00048655 | -0.00006643 |
| pure_minus_pure_mean | -0.00058994 | -0.00085608 | -0.00030626 |
| pure_minus_pure_shuffle | -0.00036422 | -0.00052312 | -0.00021227 |

## Greedy continuation

Every model produces 24 tokens per prefix. Distinct trigrams measure repetition only. NLL uses the real continuation text.

| Model | Solved of 24 | Prose NLL | Distinct trigrams |
| --- | --- | --- | --- |
| A0 | 0 | 14.59219 | 0.9659 |
| A1 | 0 | 14.77276 | 0.8977 |
| A2 | 0 | 14.72497 | 0.8807 |
| A3 | 0 | 14.72593 | 0.9375 |
| A4 | 0 | 14.40858 | 0.9602 |
| B0 | 0 | 15.91724 | 0.6818 |
| B1 | 0 | 15.98664 | 0.6818 |
| B2 | 0 | 16.27401 | 0.6989 |
| B3 | 0 | 16.07754 | 0.8352 |
| B4 | 0 | 15.74633 | 0.8636 |
| C0 | 0 | 11.79190 | 0.7386 |
| C1 | 0 | 11.84963 | 0.8523 |
| C2 | 0 | 11.65310 | 0.8011 |
| C3 | 0 | 11.79792 | 0.7670 |
| C4 | 0 | 11.80182 | 0.8466 |
| D0 | 0 | 12.61140 | 0.9659 |
| D1 | 0 | 12.75014 | 0.9886 |
| D2 | 0 | 13.27977 | 0.9716 |
| D3 | 0 | 13.06378 | 0.9489 |
| D4 | 0 | 12.85742 | 0.9716 |
| full | 0 | 10.03356 | 0.1364 |
| prior | 0 | 10.20577 | 0.0455 |
| pure | 0 | 10.03215 | 0.1250 |
