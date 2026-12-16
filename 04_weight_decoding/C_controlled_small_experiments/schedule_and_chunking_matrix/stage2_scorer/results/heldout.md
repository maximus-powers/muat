# Held-out schedule comparison

Freeze `3b8fdae7045fedd0047c080855cf888772bfa4439ba8e770406f02fe21ecb18c`. Binding `a884466eb63d45b33381eef1f9105f837013d613b2a16b49a0659966247eb2af`.

## Fixed-read parallel width in regime A

Three sweeps minus greedy gave -0.0200320 target MSE across 16 subjects. The paired stratified 95% interval was [-0.0222693, -0.0178800].

- closed_loop_greedy_ar gave 0.2206919 mean target MSE.
- cyclic_backfitting gave 0.2006599 mean target MSE.
- joint_ridge gave 0.1929850 mean target MSE.
- best_of_three_orders gave 0.2215022 mean target MSE.

## Secondary comparison

The equal mean across structured layouts was -0.0429335 in A.
The equal mean across structured layouts was -0.0712240 in B.

## Validation choices in frozen order

- cyclic_backfitting with spectral_rank_atoms gave target MSE 0.1589817 in A and 0.0143746 in B.
- joint_residual_flow with spectral_rank_atoms gave target MSE 0.1642396 in A and 0.0197723 in B.
- one_shot_parallel with spectral_rank_atoms gave target MSE 0.1612942 in A and 0.0245921 in B.

## Matrix and cost controls

The gap subtracts probe MSE from target MSE. Graph times cover 512 queries. Only B has a collateral constraint. The [subject records](heldout_summary.json) include swaps, permutations, screening and home regrets.

| Regime | Schedule | Layout | Target MSE | Gap | Synthesis ms | MFLOPs | Graph us | Merged us | Drift | Pass rate |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | one_shot_parallel | flat_raster_slices | 0.2630227 | +0.0268596 | 1.092 | 1.786 | 14.83 | 14.83 | n/a | n/a |
| A | one_shot_parallel | sequential_depth_blocks | 0.3045269 | +0.0224160 | 2.746 | 3.809 | 116.18 | 116.18 | n/a | n/a |
| A | one_shot_parallel | parallel_width_atoms | 0.1929850 | +0.0400713 | 0.906 | 0.977 | 16.70 | 16.70 | n/a | n/a |
| A | one_shot_parallel | spectral_rank_atoms | 0.1612942 | +0.0381787 | 1.318 | 2.383 | 15.55 | 5.90 | n/a | n/a |
| A | one_shot_parallel | anchor_subspace_experts | 0.2394636 | +0.0530727 | 6.476 | 4.481 | 32.48 | 32.48 | n/a | n/a |
| A | open_loop_ar | flat_raster_slices | 0.2648055 | +0.0267086 | 0.993 | 1.789 | 14.82 | 14.82 | n/a | n/a |
| A | open_loop_ar | sequential_depth_blocks | 0.3050820 | +0.0221788 | 2.908 | 3.811 | 116.13 | 116.13 | n/a | n/a |
| A | open_loop_ar | parallel_width_atoms | 0.1979499 | +0.0396235 | 1.056 | 0.980 | 16.70 | 16.70 | n/a | n/a |
| A | open_loop_ar | spectral_rank_atoms | 0.1697352 | +0.0382579 | 1.498 | 2.386 | 15.55 | 5.92 | n/a | n/a |
| A | open_loop_ar | anchor_subspace_experts | 0.2401708 | +0.0528501 | 6.637 | 4.484 | 32.46 | 32.46 | n/a | n/a |
| A | closed_loop_greedy_ar | flat_raster_slices | 0.2416409 | +0.0264525 | 6.188 | 22.052 | 14.82 | 14.82 | n/a | n/a |
| A | closed_loop_greedy_ar | sequential_depth_blocks | 0.2805923 | +0.0245424 | 24.178 | 47.020 | 116.16 | 116.16 | n/a | n/a |
| A | closed_loop_greedy_ar | parallel_width_atoms | 0.2206919 | +0.0258006 | 5.848 | 12.371 | 16.70 | 16.70 | n/a | n/a |
| A | closed_loop_greedy_ar | spectral_rank_atoms | 0.1689615 | +0.0253682 | 8.308 | 16.155 | 15.58 | 5.92 | n/a | n/a |
| A | closed_loop_greedy_ar | anchor_subspace_experts | 0.2469749 | +0.0495138 | 21.498 | 24.845 | 32.50 | 32.50 | n/a | n/a |
| A | candidate_beam | flat_raster_slices | 0.2356793 | +0.0263931 | 45.764 | 165.213 | 14.82 | 14.82 | n/a | n/a |
| A | candidate_beam | sequential_depth_blocks | 0.2728627 | +0.0227795 | 181.246 | 352.793 | 116.21 | 116.21 | n/a | n/a |
| A | candidate_beam | parallel_width_atoms | 0.2156365 | +0.0258723 | 43.015 | 92.605 | 16.70 | 16.70 | n/a | n/a |
| A | candidate_beam | spectral_rank_atoms | 0.1669082 | +0.0259863 | 62.315 | 120.984 | 15.55 | 5.92 | n/a | n/a |
| A | candidate_beam | anchor_subspace_experts | 0.2462370 | +0.0513073 | 132.605 | 178.716 | 32.50 | 32.50 | n/a | n/a |
| A | cyclic_backfitting | flat_raster_slices | 0.1733823 | +0.0258034 | 17.739 | 66.049 | 14.85 | 14.85 | n/a | n/a |
| A | cyclic_backfitting | sequential_depth_blocks | 0.1783652 | +0.0316333 | 71.896 | 141.050 | 116.11 | 116.11 | n/a | n/a |
| A | cyclic_backfitting | parallel_width_atoms | 0.2006599 | +0.0281658 | 16.739 | 37.006 | 16.70 | 16.70 | n/a | n/a |
| A | cyclic_backfitting | spectral_rank_atoms | 0.1589817 | +0.0330205 | 24.125 | 48.357 | 15.55 | 5.92 | n/a | n/a |
| A | cyclic_backfitting | anchor_subspace_experts | 0.2074797 | +0.0684868 | 54.919 | 72.137 | 32.50 | 32.50 | n/a | n/a |
| A | joint_residual_flow | flat_raster_slices | 0.1623991 | +0.0306549 | 6.250 | 22.052 | 14.85 | 14.85 | n/a | n/a |
| A | joint_residual_flow | sequential_depth_blocks | 0.1733407 | +0.0295304 | 27.015 | 50.467 | 116.32 | 116.32 | n/a | n/a |
| A | joint_residual_flow | parallel_width_atoms | 0.1929850 | +0.0400713 | 6.866 | 15.580 | 16.70 | 16.70 | n/a | n/a |
| A | joint_residual_flow | spectral_rank_atoms | 0.1642396 | +0.0427253 | 10.336 | 26.729 | 15.55 | 5.92 | n/a | n/a |
| A | joint_residual_flow | anchor_subspace_experts | 0.2050310 | +0.0949699 | 24.087 | 38.386 | 32.50 | 32.50 | n/a | n/a |
| A | subspace_fusion | flat_raster_slices | 0.3180396 | +0.0204478 | 8.544 | 15.285 | 14.82 | 14.82 | n/a | n/a |
| A | subspace_fusion | sequential_depth_blocks | 0.3436909 | +0.0171154 | 27.929 | 36.188 | 116.22 | 116.22 | n/a | n/a |
| A | subspace_fusion | parallel_width_atoms | 0.2990312 | +0.0191764 | 8.295 | 14.037 | 16.70 | 16.70 | n/a | n/a |
| A | subspace_fusion | spectral_rank_atoms | 0.2835171 | +0.0174783 | 10.464 | 14.368 | 15.55 | 5.92 | n/a | n/a |
| A | subspace_fusion | anchor_subspace_experts | 0.2807857 | +0.0661268 | 23.667 | 20.916 | 32.50 | 32.50 | n/a | n/a |
| B | one_shot_parallel | flat_raster_slices | 0.1830020 | +0.0116643 | 1.351 | 6.167 | 27.01 | 27.01 | 0.019868 | 100.0% |
| B | one_shot_parallel | sequential_depth_blocks | 0.2865962 | +0.0040688 | 3.281 | 10.261 | 128.45 | 128.45 | 0.018547 | 100.0% |
| B | one_shot_parallel | parallel_width_atoms | 0.0966702 | +0.0091605 | 1.095 | 4.535 | 29.06 | 29.06 | 0.013126 | 100.0% |
| B | one_shot_parallel | spectral_rank_atoms | 0.0245921 | +0.0035341 | 1.602 | 7.323 | 28.03 | 18.37 | 0.011155 | 100.0% |
| B | one_shot_parallel | anchor_subspace_experts | 0.1467665 | +0.0208276 | 7.162 | 10.375 | 45.12 | 45.12 | 0.003711 | 100.0% |
| B | open_loop_ar | flat_raster_slices | 0.1851039 | +0.0117316 | 1.161 | 6.170 | 27.01 | 27.01 | 0.020164 | 100.0% |
| B | open_loop_ar | sequential_depth_blocks | 0.2862268 | +0.0041038 | 3.439 | 10.264 | 128.45 | 128.45 | 0.019163 | 100.0% |
| B | open_loop_ar | parallel_width_atoms | 0.1004445 | +0.0097619 | 1.250 | 4.537 | 29.09 | 29.09 | 0.015927 | 100.0% |
| B | open_loop_ar | spectral_rank_atoms | 0.0297219 | +0.0037110 | 1.769 | 7.326 | 28.03 | 18.37 | 0.013044 | 100.0% |
| B | open_loop_ar | anchor_subspace_experts | 0.1470898 | +0.0204365 | 7.302 | 10.377 | 45.12 | 45.12 | 0.004175 | 100.0% |
| B | closed_loop_greedy_ar | flat_raster_slices | 0.1558800 | +0.0120959 | 9.383 | 89.184 | 27.01 | 27.01 | 0.015721 | 100.0% |
| B | closed_loop_greedy_ar | sequential_depth_blocks | 0.2727851 | +0.0033297 | 30.439 | 139.183 | 128.45 | 128.45 | 0.015704 | 100.0% |
| B | closed_loop_greedy_ar | parallel_width_atoms | 0.1422143 | +0.0109432 | 8.985 | 69.865 | 29.09 | 29.09 | 0.019350 | 100.0% |
| B | closed_loop_greedy_ar | spectral_rank_atoms | 0.0558249 | +0.0055643 | 11.752 | 77.427 | 28.00 | 18.37 | 0.007339 | 100.0% |
| B | closed_loop_greedy_ar | anchor_subspace_experts | 0.1546804 | +0.0177605 | 28.605 | 93.662 | 45.12 | 45.12 | 0.006125 | 100.0% |
| B | candidate_beam | flat_raster_slices | 0.1483798 | +0.0120997 | 69.278 | 651.446 | 27.01 | 27.01 | 0.014866 | 100.0% |
| B | candidate_beam | sequential_depth_blocks | 0.2719831 | +0.0029934 | 226.664 | 1026.764 | 128.45 | 128.45 | 0.014472 | 100.0% |
| B | candidate_beam | parallel_width_atoms | 0.1399414 | +0.0116209 | 65.366 | 506.555 | 29.09 | 29.09 | 0.017626 | 100.0% |
| B | candidate_beam | spectral_rank_atoms | 0.0487861 | +0.0052765 | 87.232 | 563.273 | 28.03 | 18.37 | 0.006974 | 100.0% |
| B | candidate_beam | anchor_subspace_experts | 0.1539706 | +0.0178793 | 184.289 | 677.590 | 45.12 | 45.12 | 0.005741 | 100.0% |
| B | cyclic_backfitting | flat_raster_slices | 0.0541851 | +0.0072403 | 27.246 | 262.135 | 27.01 | 27.01 | 0.005529 | 100.0% |
| B | cyclic_backfitting | sequential_depth_blocks | 0.1258091 | +0.0074516 | 90.131 | 412.231 | 128.43 | 128.43 | 0.012916 | 100.0% |
| B | cyclic_backfitting | parallel_width_atoms | 0.1154596 | +0.0109431 | 25.816 | 204.178 | 29.06 | 29.06 | 0.014467 | 100.0% |
| B | cyclic_backfitting | spectral_rank_atoms | 0.0143746 | +0.0023456 | 34.263 | 226.865 | 28.03 | 18.37 | 0.001486 | 100.0% |
| B | cyclic_backfitting | anchor_subspace_experts | 0.0849653 | +0.0173727 | 75.875 | 273.279 | 45.12 | 45.12 | 0.001656 | 100.0% |
| B | joint_residual_flow | flat_raster_slices | 0.0392758 | +0.0059047 | 9.513 | 89.184 | 27.01 | 27.01 | 0.003143 | 100.0% |
| B | joint_residual_flow | sequential_depth_blocks | 0.1130409 | +0.0067049 | 33.682 | 146.071 | 128.45 | 128.45 | 0.009517 | 100.0% |
| B | joint_residual_flow | parallel_width_atoms | 0.0966702 | +0.0091605 | 10.461 | 76.127 | 29.09 | 29.09 | 0.013126 | 100.0% |
| B | joint_residual_flow | spectral_rank_atoms | 0.0197723 | +0.0026863 | 14.590 | 98.237 | 28.02 | 18.37 | 0.008463 | 100.0% |
| B | joint_residual_flow | anchor_subspace_experts | 0.0751339 | +0.0178942 | 32.440 | 120.407 | 45.12 | 45.12 | 0.004102 | 100.0% |
| B | subspace_fusion | flat_raster_slices | 0.2649655 | +0.0079170 | 12.546 | 93.045 | 27.04 | 27.04 | 0.010807 | 100.0% |
| B | subspace_fusion | sequential_depth_blocks | 0.3265030 | +0.0006538 | 35.425 | 146.409 | 128.45 | 128.45 | 0.008241 | 100.0% |
| B | subspace_fusion | parallel_width_atoms | 0.2364643 | +0.0110923 | 12.219 | 82.159 | 29.07 | 29.07 | 0.015843 | 100.0% |
| B | subspace_fusion | spectral_rank_atoms | 0.1923450 | +0.0122703 | 14.674 | 86.206 | 28.03 | 18.37 | 0.008478 | 100.0% |
| B | subspace_fusion | anchor_subspace_experts | 0.1985223 | +0.0380821 | 32.364 | 102.105 | 45.12 | 45.12 | 0.010329 | 100.0% |
| A | greedy_sixty_proposals | flat_raster_slices | 0.1611474 | +0.0353052 | 43.543 | 165.040 | 14.85 | 14.85 | n/a | n/a |
| A | greedy_sixty_proposals | sequential_depth_blocks | 0.1714475 | +0.0549880 | 178.435 | 352.620 | 116.21 | 116.21 | n/a | n/a |
| A | greedy_sixty_proposals | parallel_width_atoms | 0.1918793 | +0.0348314 | 40.590 | 92.433 | 16.69 | 16.69 | n/a | n/a |
| A | greedy_sixty_proposals | spectral_rank_atoms | 0.1631443 | +0.0405340 | 59.884 | 120.812 | 15.57 | 5.92 | n/a | n/a |
| A | greedy_sixty_proposals | anchor_subspace_experts | 0.2035724 | +0.0946129 | 129.872 | 178.543 | 32.50 | 32.50 | n/a | n/a |
| A | joint_ridge | parallel_width_atoms | 0.1929850 | +0.0400713 | 0.895 | 0.977 | 16.70 | 16.70 | n/a | n/a |
| A | best_of_three_orders | parallel_width_atoms | 0.2215022 | +0.0257567 | 16.532 | 37.006 | 16.70 | 16.70 | n/a | n/a |
| B | greedy_sixty_proposals | flat_raster_slices | 0.0229043 | +0.0052193 | 67.142 | 651.274 | 27.01 | 27.01 | 0.002148 | 100.0% |
| B | greedy_sixty_proposals | sequential_depth_blocks | 0.0346571 | +0.0063080 | 225.088 | 1026.591 | 128.45 | 128.45 | 0.005220 | 100.0% |
| B | greedy_sixty_proposals | parallel_width_atoms | 0.0996916 | +0.0094633 | 63.624 | 506.382 | 29.07 | 29.07 | 0.013253 | 100.0% |
| B | greedy_sixty_proposals | spectral_rank_atoms | 0.0131342 | +0.0021365 | 85.437 | 563.100 | 28.03 | 18.37 | 0.001138 | 100.0% |
| B | greedy_sixty_proposals | anchor_subspace_experts | 0.0602738 | +0.0195247 | 182.889 | 677.418 | 45.12 | 45.12 | 0.001568 | 100.0% |
