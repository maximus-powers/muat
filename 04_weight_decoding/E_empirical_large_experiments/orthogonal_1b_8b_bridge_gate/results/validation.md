# Five-domain bridge validation

Development only. Screen has 30 items per domain and validation has 75. Each split contains only two families per domain. Accuracy is a percentage. Counts follow A, B, C, D. The letter-only reference is in [the earlier audit](open_split_competence_audit.md).

## Screen

| Model | Prior | Python | SQL | Math | Clinical | Logic | All | Counts |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Qwen2.5-0.5B | 1.0 | 40.00 | 23.33 | 26.67 | 53.33 | 23.33 | 33.33 | 26 / 42 / 47 / 35 |
| Qwen2.5-Math-1.5B | 1.0 | 40.00 | 13.33 | 30.00 | 76.67 | 26.67 | 37.33 | 50 / 34 / 38 / 28 |
| SmolLM2-1.7B-Instruct | 0.5 | 36.67 | 36.67 | 43.33 | 56.67 | 23.33 | 39.33 | 60 / 32 / 32 / 26 |
| Qwen2.5-Coder-3B | 0.0 | 33.33 | 40.00 | 30.00 | 20.00 | 20.00 | 28.67 | 45 / 40 / 34 / 31 |
| TinyLlama-1.1B-intermediate-step-1431k-3T | 0.5 | 23.33 | 23.33 | 23.33 | 40.00 | 26.67 | 27.33 | 52 / 32 / 32 / 34 |
| Qwen2.5-1.5B | 0.0 | 70.00 | 26.67 | 43.33 | 0.00 | 10.00 | 30.00 | 41 / 23 / 34 / 52 |
| Qwen2.5-3B | 0.0 | 53.33 | 56.67 | 30.00 | 10.00 | 13.33 | 32.67 | 51 / 30 / 40 / 29 |
| mamba-1.4b-hf | 0.5 | 23.33 | 36.67 | 40.00 | 43.33 | 40.00 | 36.67 | 72 / 27 / 24 / 27 |
| Qwen2.5-Coder-7B-Instruct | 0.0 | 76.67 | 70.00 | 30.00 | 13.33 | 26.67 | 43.33 | 41 / 35 / 34 / 40 |
| Qwen2.5-Math-7B-Instruct | 0.5 | 66.67 | 43.33 | 26.67 | 46.67 | 26.67 | 42.00 | 39 / 23 / 42 / 46 |
| Mistral-7B-Instruct-v0.3 | 0.0 | 56.67 | 30.00 | 23.33 | 40.00 | 36.67 | 37.33 | 40 / 50 / 44 / 16 |

## Validation

| Model | Prior | Python | SQL | Math | Clinical | Logic | All | Counts |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Qwen2.5-0.5B | 1.0 | 0.00 | 8.00 | 10.67 | 37.33 | 24.00 | 16.00 | 80 / 71 / 95 / 129 |
| Qwen2.5-Math-1.5B | 1.0 | 0.00 | 17.33 | 33.33 | 41.33 | 38.67 | 26.13 | 88 / 75 / 113 / 99 |
| SmolLM2-1.7B-Instruct | 0.5 | 13.33 | 8.00 | 29.33 | 46.67 | 32.00 | 25.87 | 97 / 81 / 99 / 98 |
| Qwen2.5-Coder-3B | 0.0 | 40.00 | 36.00 | 37.33 | 29.33 | 32.00 | 34.93 | 81 / 107 / 74 / 113 |
| TinyLlama-1.1B-intermediate-step-1431k-3T | 0.5 | 0.00 | 24.00 | 9.33 | 42.67 | 32.00 | 21.60 | 115 / 67 / 79 / 114 |
| Qwen2.5-1.5B | 0.0 | 50.67 | 58.67 | 40.00 | 45.33 | 36.00 | 46.13 | 101 / 48 / 63 / 163 |
| Qwen2.5-3B | 0.0 | 46.67 | 52.00 | 28.00 | 48.00 | 24.00 | 39.73 | 81 / 74 / 112 / 108 |
| mamba-1.4b-hf | 0.5 | 1.33 | 40.00 | 17.33 | 37.33 | 25.33 | 24.27 | 152 / 74 / 76 / 73 |
| Qwen2.5-Coder-7B-Instruct | 0.0 | 74.67 | 85.33 | 64.00 | 28.00 | 38.67 | 58.13 | 81 / 108 / 82 / 104 |
| Qwen2.5-Math-7B-Instruct | 0.5 | 21.33 | 54.67 | 42.67 | 33.33 | 50.67 | 40.53 | 84 / 64 / 99 / 128 |
| Mistral-7B-Instruct-v0.3 | 0.0 | 26.67 | 72.00 | 26.67 | 21.33 | 38.67 | 37.07 | 113 / 98 / 113 / 51 |
| label_free_super_subject |  | 74.67 | 85.33 | 64.00 | 45.33 | 38.67 | 61.60 | 76 / 112 / 86 / 101 |
| uniform |  | 28.00 | 46.67 | 33.33 | 48.00 | 38.67 | 38.93 | 107 / 67 / 87 / 114 |
| oracle_tag |  | 74.67 | 85.33 | 40.00 | 41.33 | 50.67 | 58.40 | 94 / 92 / 89 / 100 |
| shuffled_clusters |  | 66.67 | 77.33 | 58.67 | 28.00 | 40.00 | 54.13 | 75 / 106 / 88 / 106 |
| merged |  | 13.33 | 5.33 | 30.67 | 46.67 | 33.33 | 25.87 | 93 / 81 / 97 / 104 |
| cyclic |  | 14.67 | 8.00 | 29.33 | 46.67 | 30.67 | 25.87 | 96 / 77 / 100 / 102 |
| shuffled |  | 14.67 | 6.67 | 26.67 | 46.67 | 32.00 | 25.33 | 96 / 79 / 102 / 98 |
| random |  | 14.67 | 9.33 | 29.33 | 48.00 | 30.67 | 26.40 | 94 / 80 / 99 / 102 |
| Linear |  | 13.33 | 6.67 | 30.67 | 46.67 | 32.00 | 25.87 | 97 / 82 / 98 / 98 |
| TIES |  | 14.67 | 5.33 | 30.67 | 48.00 | 30.67 | 25.87 | 96 / 79 / 100 / 100 |

No single option took a majority overall for any model on either split. Residual position imbalance remains. Coder 7B led Python and SQL on both splits. It also led validation math. Math 7B led validation logic, while 3B base led clinical. Specialist names do not reliably identify winners.

Of 1,125 open items, 814 have unequal option byte counts. Shortest-choice accuracy with uniform ties is 24.72% on screen, 23.47% on probe and 27.67% on validation. Full-content scores use individual byte counts.

## A. Routing

The selected 16-cluster precision pool with z = 1.96 scored 231/375 against Coder 7B at 218/375 (+3.47 percentage points). Validation selected this rule, so this difference is descriptive.

## B. Native receiver

The initial calibration-only pass failed the general cap at all four ranks. See [all rejected candidates](calibration_only.json). General passages are excluded from regression but used to accept step sizes in the constrained pass. These ratios measure feasibility, not independent transfer. Technical prose is descriptive only.

| Edit | Scale | Accuracy | Calibration | General | Technical |
|---|---:|---:|---:|---:|---:|
| 32 | 0.125000 | 25.87 | 0.999540 | 1.005569 | 1.001252 |
| 64 | 0.125000 | 25.33 | 1.001277 | 1.009409 | 1.000949 |
| 128 | 0.062500 | 25.60 | 1.000888 | 1.009377 | 0.996776 |
| 256 | 0.015625 | 24.80 | 1.000079 | 1.003892 | 0.998598 |
| cyclic | 1.000000 | 25.87 | 1.000724 | 1.009550 | 1.008798 |
| shuffled | 0.125000 | 25.33 | 0.997605 | 1.003713 | 1.000769 |
| random | 0.500000 | 26.40 | 0.994745 | 1.005078 | 0.996566 |
| Linear | 0.125000 | 25.87 | 0.998290 | 1.006948 | 1.001705 |
| TIES | 0.031250 | 25.87 | 1.000210 | 1.007599 | 0.999718 |

Rank 32 tied unchanged SmolLM2 at 97/375, below Qwen 1.5B at 173/375. The random subspace reached 99/375. The merged checkpoint did not beat the required comparator.

## C. Open 3B forecast

Forward KL is from unchanged 3B to the forecast. NLL uses correct content choices. Both use nats per item.

| Predictor | KL | NLL |
|---|---:|---:|
| flow | 0.009893021 | 1.318869571 |
| temperature | 0.009893021 | 1.318869571 |
| unchanged | 0.003484304 | 1.341106012 |

The open calibration chose zero damping. The frozen three-rung gate also admitted zero clusters. Therefore the forecast equals temperature-scaled 3B and cannot strictly beat both controls. The endpoint remains sealed.
