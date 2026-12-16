# Validation on new inputs

All numbers below use validation subjects. Both test panels remain sealed after binding. The primary test is still pending.

## Fixed-read parallel width in regime A

The three sweeps minus the first gave -0.0199967 MSE with a paired stratified 95% interval [-0.0224918, -0.0174385]. The single-circuit mean was -0.0331841 and the four-specialist mean was -0.0068092.

| Schedule or control | Mean target MSE |
| --- | ---: |
| best_of_three_orders | 0.2152231 |
| closed_loop_greedy_ar | 0.2183258 |
| cyclic_backfitting | 0.1983291 |
| joint_ridge | 0.1891561 |

## Secondary and exploratory results

Equal-weight cyclic minus greedy across the four structured layouts was -0.0414567 in A and -0.0730686 in B.

### Validation selection

Outcome is `selected`. 23 feasible pairs were nondominated. The ranking uses both regimes.

1. `cyclic_backfitting` with `spectral_rank_atoms`, relative MSE 0.22197, mean B drift 0.001414.
2. `joint_residual_flow` with `spectral_rank_atoms`, relative MSE 0.23421, mean B drift 0.008778.
3. `one_shot_parallel` with `spectral_rank_atoms`, relative MSE 0.23705, mean B drift 0.012651.

### Same storage budget

Times are median milliseconds for CPU synthesis and microseconds per 512 inputs for L4 graph replay. The last time uses the merged matrix where possible. A has no collateral endpoint. Starred rows are on the within-regime frontier before feasibility filtering.

| Regime | Schedule | Layout | MSE | Drift | Synthesis ms | MFLOPs | Graph us | Merged us |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A* | one_shot_parallel | flat_raster_slices | 0.248580 | n/a | 0.930 | 1.786 | 14.91 | 14.91 |
| A | one_shot_parallel | sequential_depth_blocks | 0.300410 | n/a | 2.977 | 3.809 | 116.32 | 116.32 |
| A* | one_shot_parallel | parallel_width_atoms | 0.189156 | n/a | 1.116 | 0.977 | 16.74 | 16.74 |
| A* | one_shot_parallel | spectral_rank_atoms | 0.157936 | n/a | 1.422 | 2.383 | 15.65 | 5.95 |
| A | one_shot_parallel | anchor_subspace_experts | 0.224907 | n/a | 6.828 | 4.481 | 32.51 | 32.51 |
| A* | open_loop_ar | flat_raster_slices | 0.250515 | n/a | 0.998 | 1.789 | 14.89 | 14.89 |
| A* | open_loop_ar | sequential_depth_blocks | 0.300886 | n/a | 2.995 | 3.811 | 116.32 | 116.32 |
| A* | open_loop_ar | parallel_width_atoms | 0.194670 | n/a | 1.051 | 0.980 | 16.74 | 16.74 |
| A* | open_loop_ar | spectral_rank_atoms | 0.166571 | n/a | 1.532 | 2.386 | 15.65 | 6.03 |
| A | open_loop_ar | anchor_subspace_experts | 0.225334 | n/a | 6.721 | 4.484 | 32.51 | 32.51 |
| A* | closed_loop_greedy_ar | flat_raster_slices | 0.228635 | n/a | 6.253 | 22.052 | 14.90 | 14.90 |
| A | closed_loop_greedy_ar | sequential_depth_blocks | 0.276040 | n/a | 24.482 | 47.020 | 116.32 | 116.32 |
| A | closed_loop_greedy_ar | parallel_width_atoms | 0.218326 | n/a | 5.861 | 12.371 | 16.74 | 16.74 |
| A* | closed_loop_greedy_ar | spectral_rank_atoms | 0.169767 | n/a | 8.498 | 16.155 | 15.65 | 5.95 |
| A | closed_loop_greedy_ar | anchor_subspace_experts | 0.233463 | n/a | 22.070 | 24.845 | 32.53 | 32.53 |
| A* | candidate_beam | flat_raster_slices | 0.223728 | n/a | 46.426 | 165.213 | 14.88 | 14.88 |
| A | candidate_beam | sequential_depth_blocks | 0.270729 | n/a | 183.520 | 352.793 | 116.30 | 116.30 |
| A | candidate_beam | parallel_width_atoms | 0.211608 | n/a | 43.295 | 92.605 | 16.74 | 16.74 |
| A* | candidate_beam | spectral_rank_atoms | 0.165846 | n/a | 63.166 | 120.984 | 15.65 | 5.95 |
| A | candidate_beam | anchor_subspace_experts | 0.232486 | n/a | 135.017 | 178.716 | 32.54 | 32.54 |
| A* | cyclic_backfitting | flat_raster_slices | 0.171973 | n/a | 17.941 | 66.049 | 14.91 | 14.91 |
| A | cyclic_backfitting | sequential_depth_blocks | 0.178630 | n/a | 72.522 | 141.050 | 116.32 | 116.32 |
| A | cyclic_backfitting | parallel_width_atoms | 0.198329 | n/a | 16.648 | 37.006 | 16.74 | 16.74 |
| A* | cyclic_backfitting | spectral_rank_atoms | 0.156378 | n/a | 24.526 | 48.357 | 15.65 | 5.95 |
| A | cyclic_backfitting | anchor_subspace_experts | 0.198432 | n/a | 55.911 | 72.137 | 32.51 | 32.51 |
| A* | joint_residual_flow | flat_raster_slices | 0.161646 | n/a | 6.336 | 22.052 | 14.88 | 14.88 |
| A* | joint_residual_flow | sequential_depth_blocks | 0.174765 | n/a | 27.494 | 50.467 | 116.32 | 116.32 |
| A | joint_residual_flow | parallel_width_atoms | 0.189156 | n/a | 6.928 | 15.580 | 16.74 | 16.74 |
| A* | joint_residual_flow | spectral_rank_atoms | 0.160614 | n/a | 10.606 | 26.729 | 15.66 | 5.95 |
| A | joint_residual_flow | anchor_subspace_experts | 0.197921 | n/a | 24.630 | 38.386 | 32.53 | 32.53 |
| A* | subspace_fusion | flat_raster_slices | 0.308608 | n/a | 8.797 | 15.285 | 14.91 | 14.91 |
| A | subspace_fusion | sequential_depth_blocks | 0.331257 | n/a | 28.407 | 36.188 | 116.29 | 116.29 |
| A | subspace_fusion | parallel_width_atoms | 0.287346 | n/a | 8.417 | 14.037 | 16.74 | 16.74 |
| A* | subspace_fusion | spectral_rank_atoms | 0.270647 | n/a | 10.832 | 14.368 | 15.65 | 5.95 |
| A | subspace_fusion | anchor_subspace_experts | 0.263023 | n/a | 24.309 | 20.916 | 32.51 | 32.51 |
| B* | one_shot_parallel | flat_raster_slices | 0.188437 | 0.019276 | 1.105 | 6.167 | 27.10 | 27.10 |
| B | one_shot_parallel | sequential_depth_blocks | 0.284976 | 0.019802 | 3.576 | 10.261 | 128.48 | 128.48 |
| B* | one_shot_parallel | parallel_width_atoms | 0.097725 | 0.013549 | 1.307 | 4.535 | 29.06 | 29.06 |
| B* | one_shot_parallel | spectral_rank_atoms | 0.024203 | 0.012651 | 1.770 | 7.323 | 28.06 | 18.40 |
| B* | one_shot_parallel | anchor_subspace_experts | 0.143929 | 0.003867 | 7.362 | 10.375 | 45.17 | 45.17 |
| B | open_loop_ar | flat_raster_slices | 0.190430 | 0.019937 | 1.149 | 6.170 | 27.12 | 27.12 |
| B | open_loop_ar | sequential_depth_blocks | 0.284558 | 0.020451 | 3.431 | 10.264 | 128.48 | 128.48 |
| B* | open_loop_ar | parallel_width_atoms | 0.102471 | 0.016498 | 1.232 | 4.537 | 29.06 | 29.06 |
| B* | open_loop_ar | spectral_rank_atoms | 0.029411 | 0.014829 | 1.800 | 7.326 | 28.03 | 18.40 |
| B* | open_loop_ar | anchor_subspace_experts | 0.143767 | 0.004164 | 7.273 | 10.377 | 45.18 | 45.18 |
| B* | closed_loop_greedy_ar | flat_raster_slices | 0.160690 | 0.015948 | 9.377 | 89.184 | 27.10 | 27.10 |
| B | closed_loop_greedy_ar | sequential_depth_blocks | 0.271721 | 0.016608 | 30.556 | 139.183 | 128.48 | 128.48 |
| B | closed_loop_greedy_ar | parallel_width_atoms | 0.150561 | 0.018688 | 8.921 | 69.865 | 29.06 | 29.06 |
| B* | closed_loop_greedy_ar | spectral_rank_atoms | 0.055846 | 0.007248 | 11.809 | 77.427 | 28.06 | 18.40 |
| B | closed_loop_greedy_ar | anchor_subspace_experts | 0.155304 | 0.006509 | 28.691 | 93.662 | 45.18 | 45.18 |
| B* | candidate_beam | flat_raster_slices | 0.152711 | 0.014838 | 69.441 | 651.446 | 27.10 | 27.10 |
| B | candidate_beam | sequential_depth_blocks | 0.270726 | 0.015580 | 229.167 | 1026.764 | 128.48 | 128.48 |
| B* | candidate_beam | parallel_width_atoms | 0.143828 | 0.018196 | 65.429 | 506.555 | 29.06 | 29.06 |
| B* | candidate_beam | spectral_rank_atoms | 0.047220 | 0.007076 | 87.922 | 563.273 | 28.03 | 18.37 |
| B | candidate_beam | anchor_subspace_experts | 0.154346 | 0.006209 | 185.984 | 677.590 | 45.18 | 45.18 |
| B* | cyclic_backfitting | flat_raster_slices | 0.052136 | 0.005913 | 27.125 | 262.135 | 27.12 | 27.12 |
| B | cyclic_backfitting | sequential_depth_blocks | 0.125682 | 0.013330 | 91.120 | 412.231 | 128.51 | 128.51 |
| B* | cyclic_backfitting | parallel_width_atoms | 0.119541 | 0.014527 | 25.691 | 204.178 | 29.09 | 29.09 |
| B* | cyclic_backfitting | spectral_rank_atoms | 0.013498 | 0.001414 | 34.531 | 226.865 | 28.06 | 18.40 |
| B* | cyclic_backfitting | anchor_subspace_experts | 0.082437 | 0.001713 | 76.008 | 273.279 | 45.18 | 45.18 |
| B* | joint_residual_flow | flat_raster_slices | 0.035364 | 0.003106 | 9.534 | 89.184 | 27.14 | 27.14 |
| B | joint_residual_flow | sequential_depth_blocks | 0.116964 | 0.010081 | 33.980 | 146.071 | 128.51 | 128.51 |
| B | joint_residual_flow | parallel_width_atoms | 0.097725 | 0.013549 | 10.373 | 76.127 | 29.06 | 29.06 |
| B* | joint_residual_flow | spectral_rank_atoms | 0.018940 | 0.008778 | 14.746 | 98.237 | 28.05 | 18.40 |
| B* | joint_residual_flow | anchor_subspace_experts | 0.072228 | 0.004516 | 32.511 | 120.407 | 45.17 | 45.17 |
| B* | subspace_fusion | flat_raster_slices | 0.263164 | 0.011884 | 12.718 | 93.045 | 27.10 | 27.10 |
| B* | subspace_fusion | sequential_depth_blocks | 0.328649 | 0.009461 | 36.138 | 146.409 | 128.48 | 128.48 |
| B* | subspace_fusion | parallel_width_atoms | 0.244408 | 0.014813 | 12.326 | 82.159 | 29.06 | 29.06 |
| B* | subspace_fusion | spectral_rank_atoms | 0.203698 | 0.007625 | 14.934 | 86.206 | 28.05 | 18.40 |
| B* | subspace_fusion | anchor_subspace_experts | 0.199067 | 0.010675 | 32.662 | 102.105 | 45.15 | 45.15 |

### Separate cost and solver checks

The 60-proposal control cycles over the same eight blocks. It matches beam proposal count. Three orders match cyclic solve count. Actual arithmetic and wall times can differ.

| Regime | Control | Layout | MSE | Proposals | Solves | ms | MFLOPs |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| A | greedy_sixty_proposals | sequential_depth_blocks | 0.170330 | 60 | 60 | 179.797 | 352.620 |
| A | greedy_sixty_proposals | parallel_width_atoms | 0.188361 | 60 | 60 | 40.608 | 92.433 |
| A | best_of_three_orders | parallel_width_atoms | 0.215223 | 24 | 24 | 16.816 | 37.006 |
| A | joint_ridge | parallel_width_atoms | 0.189156 | 1 | 1 | 0.971 | 0.977 |
| A | greedy_sixty_proposals | spectral_rank_atoms | 0.159419 | 60 | 120 | 60.657 | 120.812 |
| A | greedy_sixty_proposals | anchor_subspace_experts | 0.196277 | 60 | 120 | 132.887 | 178.543 |
| A | greedy_sixty_proposals | flat_raster_slices | 0.159907 | 60 | 60 | 43.753 | 165.040 |
| B | greedy_sixty_proposals | sequential_depth_blocks | 0.035026 | 60 | 60 | 226.602 | 1026.591 |
| B | greedy_sixty_proposals | parallel_width_atoms | 0.100851 | 60 | 60 | 62.989 | 506.382 |
| B | greedy_sixty_proposals | spectral_rank_atoms | 0.012845 | 60 | 120 | 85.508 | 563.100 |
| B | greedy_sixty_proposals | anchor_subspace_experts | 0.059827 | 60 | 120 | 182.210 | 677.418 |
| B | greedy_sixty_proposals | flat_raster_slices | 0.021835 | 60 | 60 | 66.667 | 651.274 |

Per-subject outcomes, controls, all four home regrets and operation counts are in [validation rows](validation.jsonl). The [cell table](compatibility_matrix.json) includes reduction reasons and sizes. The [manifest](dev_freeze_manifest.json) fixes the analysis, source hashes and split commitments.
