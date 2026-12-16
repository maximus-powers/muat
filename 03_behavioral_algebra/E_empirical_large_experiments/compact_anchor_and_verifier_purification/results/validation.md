# Development validation

192 items in 48 orbits. Accuracy, four correct and agreement are percentages. Choice NLL uses the four-way softmax. Byte NLL uses the native full vocabulary and the correct continuation. Both use natural logs. H is prediction entropy in bits. Counts follow answer order 0 through 3. The best single row takes each metric separately. The full precision tables and native audit are in the adjacent JSON files.

| Contrast | Gain | Lower bound |
| --- | ---: | ---: |
| A | +0.022135 | -0.052083 |
| B | -0.014551 | -0.032643 |
| B_accuracy_secondary | -0.098958 | -0.244792 |
| C | +0.000000 | +0.000000 |

A and C measure accuracy differences. B measures the reduction in NLL. The secondary comparison measures the difference in accuracy. Bounds use 10,000 paired orbit draws at one-sided alpha 0.025/3. These results are descriptive.

## Individual models and pooling

| Method | Accuracy | Choice NLL | Byte NLL | Counts | H | Four correct | Agreement | PPL | PPL ratio | Step | CLR RMSE |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 33.33 | 1.36989 | 0.68735 | 0/70/48/74 | 1.5609 | 16.67 | 50.00 |  |  |  |  |
| best_single_model | 40.10 | 1.36261 |  |  |  | 31.25 | 77.08 |  |  |  |  |
| coder | 25.00 | 1.38311 | 0.66620 | 34/98/15/45 | 1.7154 | 22.92 | 72.92 |  |  |  |  |
| compact | 29.69 | 1.38061 | 0.68675 | 47/83/37/25 | 1.8608 | 14.58 | 54.17 |  |  |  |  |
| hard_lcb_winner_take_all | 32.29 | 1.37747 |  | 34/90/26/42 | 1.8249 | 25.00 | 77.08 |  |  |  |  |
| instruct | 28.65 | 1.38144 | 0.64749 | 21/96/19/56 | 1.6979 | 18.75 | 62.50 |  |  |  |  |
| math | 40.10 | 1.36261 | 0.62917 | 6/77/49/60 | 1.7121 | 31.25 | 77.08 |  |  |  |  |
| precision_weighted_log_odds_pool | 30.21 | 1.37716 |  | 16/106/18/52 | 1.6025 | 27.08 | 79.17 |  |  |  |  |
| tiny | 27.60 | 1.38469 | 0.73432 | 14/96/12/70 | 1.5562 | 14.58 | 56.25 |  |  |  |  |
| uniform_log_opinion_pool | 30.21 | 1.37722 |  | 16/106/18/52 | 1.6025 | 27.08 | 79.17 |  |  |  |  |
| small | 31.25 | 1.37858 | 0.74158 | 39/106/35/12 | 1.6379 | 27.08 | 70.83 | 32.671631 | 1.000000 |  |  |

## Compiled targets

| Method | Accuracy | Choice NLL | Byte NLL | Counts | H | Four correct | Agreement | PPL | PPL ratio | Step | CLR RMSE |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| target_small_coder_compact_anchor_transport | 23.44 | 1.38015 |  | 25/103/43/21 | 1.6976 | 8.33 | 50.00 |  |  |  |  |
| target_small_coder_negated_transport | 35.94 | 1.37767 |  | 53/86/36/17 | 1.7941 | 22.92 | 50.00 |  |  |  |  |
| target_small_coder_pure_scale_delta_transport | 35.94 | 1.37354 |  | 9/94/57/32 | 1.6624 | 18.75 | 58.33 |  |  |  |  |
| target_small_coder_raw_donor_copy | 25.00 | 1.38311 |  | 34/98/15/45 | 1.7154 | 22.92 | 72.92 |  |  |  |  |
| target_small_coder_same_scale_base_transport | 24.48 | 1.38556 |  | 75/105/6/6 | 1.3184 | 18.75 | 72.92 |  |  |  |  |
| target_small_coder_shuffled_delta | 28.65 | 1.38155 |  | 29/115/27/21 | 1.6020 | 10.42 | 39.58 |  |  |  |  |
| target_small_math_compact_anchor_transport | 35.94 | 1.36984 |  | 13/98/55/26 | 1.6655 | 29.17 | 75.00 |  |  |  |  |
| target_small_math_negated_transport | 26.04 | 1.38839 |  | 59/109/10/14 | 1.4843 | 16.67 | 52.08 |  |  |  |  |
| target_small_math_pure_scale_delta_transport | 35.94 | 1.37354 |  | 9/94/57/32 | 1.6624 | 18.75 | 58.33 |  |  |  |  |
| target_small_math_raw_donor_copy | 40.10 | 1.36261 |  | 6/77/49/60 | 1.7121 | 31.25 | 77.08 |  |  |  |  |
| target_small_math_same_scale_base_transport | 34.90 | 1.37506 |  | 51/99/37/5 | 1.5956 | 27.08 | 75.00 |  |  |  |  |
| target_small_math_shuffled_delta | 29.69 | 1.37985 |  | 13/97/53/29 | 1.6852 | 14.58 | 35.42 |  |  |  |  |
| target_tiny_coder_compact_anchor_transport | 29.17 | 1.38591 |  | 2/120/9/61 | 1.2249 | 12.50 | 47.92 |  |  |  |  |
| target_tiny_coder_negated_transport | 33.85 | 1.38413 |  | 25/69/33/65 | 1.8792 | 20.83 | 47.92 |  |  |  |  |
| target_tiny_coder_pure_scale_delta_transport | 31.25 | 1.37912 |  | 0/101/8/83 | 1.2016 | 16.67 | 47.92 |  |  |  |  |
| target_tiny_coder_raw_donor_copy | 25.00 | 1.38311 |  | 34/98/15/45 | 1.7154 | 22.92 | 72.92 |  |  |  |  |
| target_tiny_coder_same_scale_base_transport | 26.04 | 1.39185 |  | 20/108/13/51 | 1.5778 | 8.33 | 41.67 |  |  |  |  |
| target_tiny_coder_shuffled_delta | 26.56 | 1.38759 |  | 5/102/12/73 | 1.4023 | 6.25 | 33.33 |  |  |  |  |
| target_tiny_math_compact_anchor_transport | 34.90 | 1.37535 |  | 2/96/27/67 | 1.4966 | 16.67 | 45.83 |  |  |  |  |
| target_tiny_math_negated_transport | 21.35 | 1.39509 |  | 30/83/30/49 | 1.8628 | 4.17 | 45.83 |  |  |  |  |
| target_tiny_math_pure_scale_delta_transport | 31.25 | 1.37912 |  | 0/101/8/83 | 1.2016 | 16.67 | 47.92 |  |  |  |  |
| target_tiny_math_raw_donor_copy | 40.10 | 1.36261 |  | 6/77/49/60 | 1.7121 | 31.25 | 77.08 |  |  |  |  |
| target_tiny_math_same_scale_base_transport | 29.17 | 1.38111 |  | 23/93/24/52 | 1.7587 | 18.75 | 56.25 |  |  |  |  |
| target_tiny_math_shuffled_delta | 23.96 | 1.38594 |  | 6/86/26/74 | 1.5960 | 4.17 | 29.17 |  |  |  |  |

## Standalone readouts

| Method | Accuracy | Choice NLL | Byte NLL | Counts | H | Four correct | Agreement | PPL | PPL ratio | Step | CLR RMSE |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| matched_lora_rft | 31.25 | 1.37862 | 0.74038 | 39/106/35/12 | 1.6379 | 27.08 | 70.83 | 32.629696 | 0.998716 | 1.000000 |  |
| merged_small_coder_compact_anchor_transport | 31.25 | 1.37857 | 0.74344 | 39/106/35/12 | 1.6379 | 27.08 | 70.83 | 32.849277 | 1.005437 | 1.000000 | 0.65499 |
| merged_small_coder_negated_transport | 31.25 | 1.37860 | 0.73965 | 39/106/35/12 | 1.6379 | 27.08 | 70.83 | 32.536430 | 0.995862 | 1.000000 | 0.65507 |
| merged_small_coder_pure_scale_delta_transport | 31.25 | 1.37850 | 0.74251 | 39/106/35/12 | 1.6379 | 27.08 | 70.83 | 32.814445 | 1.004371 | 1.000000 | 0.63330 |
| merged_small_coder_raw_donor_copy | 31.25 | 1.37854 | 0.73772 | 39/106/35/12 | 1.6379 | 27.08 | 70.83 | 32.936619 | 1.008111 | 1.000000 | 1.28493 |
| merged_small_coder_same_scale_base_transport | 31.25 | 1.37866 | 0.74154 | 39/106/35/12 | 1.6379 | 27.08 | 70.83 | 32.676376 | 1.000145 | 1.000000 | 0.56016 |
| merged_small_coder_shuffled_delta | 31.25 | 1.37855 | 0.74152 | 39/106/35/12 | 1.6379 | 27.08 | 70.83 | 32.448364 | 0.993166 | 1.000000 | 0.74789 |
| merged_small_math_compact_anchor_transport | 31.25 | 1.37859 | 0.74088 | 39/106/35/12 | 1.6379 | 27.08 | 70.83 | 32.825111 | 1.004698 | 1.000000 | 0.87652 |
| merged_small_math_negated_transport | 31.25 | 1.37857 | 0.74259 | 39/106/35/12 | 1.6379 | 27.08 | 70.83 | 32.576729 | 0.997095 | 1.000000 | 0.87647 |
| merged_small_math_pure_scale_delta_transport | 31.25 | 1.37850 | 0.74251 | 39/106/35/12 | 1.6379 | 27.08 | 70.83 | 32.814445 | 1.004371 | 1.000000 | 0.63330 |
| merged_small_math_raw_donor_copy | 31.25 | 1.37854 | 0.73495 | 39/106/35/12 | 1.6379 | 27.08 | 70.83 | 32.773930 | 1.003131 | 1.000000 | 1.56642 |
| merged_small_math_same_scale_base_transport | 31.25 | 1.37860 | 0.74067 | 39/106/35/12 | 1.6379 | 27.08 | 70.83 | 32.523369 | 0.995462 | 1.000000 | 0.87983 |
| merged_small_math_shuffled_delta | 31.25 | 1.37855 | 0.74128 | 39/106/35/12 | 1.6379 | 27.08 | 70.83 | 32.651993 | 0.999399 | 1.000000 | 0.97170 |
| orbit_and_verifier_clamped_compile | 31.25 | 1.37868 | 0.74496 | 38/107/35/12 | 1.6303 | 27.08 | 70.83 | 32.827339 | 1.004766 | 0.500000 |  |
| purified_coder | 31.25 | 1.37852 | 0.74470 | 39/106/35/12 | 1.6379 | 27.08 | 70.83 | 32.980473 | 1.009453 | 0.500000 |  |
| purified_math | 31.25 | 1.37847 | 0.74517 | 39/106/35/12 | 1.6379 | 27.08 | 70.83 | 32.930515 | 1.007924 | 0.500000 |  |
| self_verifier | 31.25 | 1.37845 | 0.74111 | 34/105/40/13 | 1.6529 | 16.67 | 45.83 | 32.356270 | 0.990348 | 1.000000 |  |
| small | 31.25 | 1.37858 | 0.74158 | 39/106/35/12 | 1.6379 | 27.08 | 70.83 | 32.671631 | 1.000000 |  |  |
| unfiltered_self_distillation | 31.25 | 1.37867 | 0.74442 | 39/106/35/12 | 1.6379 | 27.08 | 70.83 | 32.836185 | 1.005037 | 0.500000 |  |
