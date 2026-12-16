# Development validation

192 items in 48 orbits. Accuracy, four correct and agreement are percentages. NLL uses natural logs. The best single row takes each metric separately. The full precision tables and native audit are in the adjacent JSON files.

| Contrast | Gain | Lower bound |
| --- | ---: | ---: |
| A | -0.001302 | -0.026042 |
| B | -0.014763 | -0.102492 |
| B_accuracy_secondary | +0.000000 | -0.182292 |
| C | +0.000000 | +0.000000 |

A and C measure accuracy differences. B measures the reduction in NLL. The secondary comparison measures the difference in accuracy. Bounds use 10,000 paired orbit draws at one-sided alpha 0.025/3. These results are descriptive.

## Individual models and pooling

| Method | Accuracy | NLL | Four correct | Agreement | PPL | PPL ratio | Step | CLR RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 35.42 | 1.36621 | 31.25 | 85.42 |  |  |  |  |
| best_single_model | 33.33 | 1.37641 | 33.33 | 100.00 |  |  |  |  |
| coder | 29.17 | 1.37641 | 20.83 | 83.33 |  |  |  |  |
| compact | 31.25 | 1.49699 | 29.17 | 91.67 |  |  |  |  |
| hard_lcb_winner_take_all | 28.65 | 1.43289 | 25.00 | 93.75 |  |  |  |  |
| instruct | 29.17 | 1.45295 | 18.75 | 58.33 |  |  |  |  |
| math | 33.33 | 1.40787 | 33.33 | 100.00 |  |  |  |  |
| precision_weighted_log_odds_pool | 33.33 | 1.39118 | 33.33 | 97.92 |  |  |  |  |
| tiny | 33.33 | 1.48517 | 33.33 | 100.00 |  |  |  |  |
| uniform_log_opinion_pool | 33.33 | 1.38821 | 33.33 | 97.92 |  |  |  |  |
| small | 33.33 | 1.47870 | 33.33 | 95.83 | 32.689999 | 1.000000 |  |  |

## Compiled targets

| Method | Accuracy | NLL | Four correct | Agreement | PPL | PPL ratio | Step | CLR RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| target_small_coder_compact_anchor_transport | 33.85 | 1.44810 | 33.33 | 89.58 |  |  |  |  |
| target_small_coder_negated_transport | 31.77 | 1.57837 | 27.08 | 79.17 |  |  |  |  |
| target_small_coder_raw_donor_copy | 29.17 | 1.37641 | 20.83 | 83.33 |  |  |  |  |
| target_small_coder_same_scale_base_transport | 33.33 | 1.48555 | 33.33 | 97.92 |  |  |  |  |
| target_small_coder_shuffled_delta | 28.65 | 1.53733 | 20.83 | 54.17 |  |  |  |  |
| target_small_math_compact_anchor_transport | 33.33 | 1.48032 | 31.25 | 93.75 |  |  |  |  |
| target_small_math_negated_transport | 31.25 | 1.51805 | 25.00 | 77.08 |  |  |  |  |
| target_small_math_raw_donor_copy | 33.33 | 1.40787 | 33.33 | 100.00 |  |  |  |  |
| target_small_math_same_scale_base_transport | 33.33 | 1.52781 | 33.33 | 100.00 |  |  |  |  |
| target_small_math_shuffled_delta | 29.17 | 1.55801 | 20.83 | 68.75 |  |  |  |  |
| target_tiny_coder_compact_anchor_transport | 32.29 | 1.44952 | 29.17 | 91.67 |  |  |  |  |
| target_tiny_coder_negated_transport | 33.33 | 1.57533 | 33.33 | 100.00 |  |  |  |  |
| target_tiny_coder_raw_donor_copy | 29.17 | 1.37641 | 20.83 | 83.33 |  |  |  |  |
| target_tiny_coder_same_scale_base_transport | 33.33 | 1.50055 | 33.33 | 97.92 |  |  |  |  |
| target_tiny_coder_shuffled_delta | 34.38 | 1.52656 | 25.00 | 70.83 |  |  |  |  |
| target_tiny_math_compact_anchor_transport | 33.33 | 1.48819 | 29.17 | 85.42 |  |  |  |  |
| target_tiny_math_negated_transport | 32.29 | 1.52138 | 31.25 | 97.92 |  |  |  |  |
| target_tiny_math_raw_donor_copy | 33.33 | 1.40787 | 33.33 | 100.00 |  |  |  |  |
| target_tiny_math_same_scale_base_transport | 33.33 | 1.54550 | 33.33 | 97.92 |  |  |  |  |
| target_tiny_math_shuffled_delta | 32.29 | 1.54900 | 27.08 | 79.17 |  |  |  |  |

## Standalone readouts

| Method | Accuracy | NLL | Four correct | Agreement | PPL | PPL ratio | Step | CLR RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| merged_small_coder_compact_anchor_transport | 33.33 | 1.46249 | 33.33 | 95.83 | 32.599159 | 0.997221 | 0.250000 | 0.70241 |
| merged_small_coder_negated_transport | 33.33 | 1.48656 | 33.33 | 95.83 | 32.986637 | 1.009074 | 0.125000 | 0.81674 |
| merged_small_coder_raw_donor_copy | 33.33 | 1.43854 | 33.33 | 97.92 | 32.785862 | 1.002932 | 0.250000 | 1.17247 |
| merged_small_coder_same_scale_base_transport | 33.33 | 1.47570 | 33.33 | 95.83 | 32.565525 | 0.996192 | 0.500000 | 0.39347 |
| merged_small_coder_shuffled_delta | 33.33 | 1.47101 | 33.33 | 93.75 | 32.672123 | 0.999453 | 0.250000 | 0.76733 |
| merged_small_math_compact_anchor_transport | 33.33 | 1.47384 | 33.33 | 97.92 | 32.833218 | 1.004381 | 0.500000 | 0.56069 |
| merged_small_math_negated_transport | 33.33 | 1.47532 | 33.33 | 95.83 | 32.958416 | 1.008211 | 0.062500 | 1.03682 |
| merged_small_math_raw_donor_copy | 33.33 | 1.46204 | 33.33 | 97.92 | 32.728161 | 1.001167 | 0.250000 | 1.43012 |
| merged_small_math_same_scale_base_transport | 33.33 | 1.50119 | 33.33 | 97.92 | 32.613667 | 0.997665 | 0.500000 | 0.56560 |
| merged_small_math_shuffled_delta | 33.33 | 1.48443 | 33.33 | 93.75 | 32.952736 | 1.008037 | 0.250000 | 0.89336 |
| purified_coder | 33.33 | 1.47142 | 33.33 | 95.83 | 32.804447 | 1.003501 | 0.125000 |  |
| purified_math | 33.33 | 1.47663 | 33.33 | 95.83 | 32.782867 | 1.002841 | 0.125000 |  |
| self_orbit | 33.33 | 1.48360 | 33.33 | 95.83 | 32.978428 | 1.008823 | 0.125000 |  |
| self_orbit_verifier | 33.33 | 1.50200 | 33.33 | 97.92 | 32.994213 | 1.009306 | 0.125000 |  |
| self_verifier | 34.90 | 1.53165 | 33.33 | 91.67 | 32.753265 | 1.001935 | 0.250000 |  |
| small | 33.33 | 1.47870 | 33.33 | 95.83 | 32.689999 | 1.000000 |  |  |
