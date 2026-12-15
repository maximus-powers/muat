# Paired multichannel follow-up

## Reserved-family results

The [single evaluation](joint_results.json) used the [start receipt](joint_unseal_start_receipt.json)
and [claim](joint_score_claim.json). B1 had already evaluated all 16 families.
The four reserved families therefore provide a paired follow-up on the original panel.

| Split | Cohort | B1 rows | B1 families | B1 parents | Eligible open rows | Open families | Open parents |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Development | Full | 163 | 12 | 122 | 149 | 11 | 111 |
| Development | Parent-deduplicated | 100 | 12 | 100 | 92 | 11 | 92 |
| Reserved | Full | 37 | 4 | 20 | 35 | 4 | 19 |
| Reserved | Parent-deduplicated | 20 | 4 | 20 | 19 | 4 | 19 |

Reserved indices 30 and 31 had empty encodings and failed UTF-8 round trips.
Only index 30 belonged to the deduplicated subset. All B1 outcomes stayed
eligible. The open targets use the same 32 texts across eight domains.

* **Four-choice accuracy.** Every reserved T1 pooled R² was negative.
  The noisy accuracy profiles gave no improvement over the development mean.
  Relative domain loss (T2) also showed little consistent improvement.
* **Choice contrasts.** Col 0 and frozen 2A used the same raw ridge fit for
  T3 and reached pooled R² of 0.8660 and 0.8626 on the full and deduplicated
  cohorts. Selected 2B fell to -0.6133 and 0.0117.

### Reserved results by target and frozen readout

Raw four-choice ridge led on T3 (0.8660 / 0.8626). Open-only ridge predicted
uncentered domain byte-NLL (0.9981 / 0.9939) and individual text byte-NLL
(0.9937 / 0.9871). The separately selected combined ridge underperformed
the development mean on relative profiles (-0.9938 / -3.0464). Both the
predictor and penalty changed between the domain fits, so this comparison
does not isolate centering.

Row-centering the uncentered `open/ridge` predictions projects the errors
onto the relative profile and cannot increase squared error. The committed
aggregate RMSEs alone therefore give lower bounds of 0.8075 full and 0.3761
deduplicated for that predictor's reserved relative R². These bounds are an
algebraic check. The projected predictor was absent from the measured
2B arms and was evaluated in the [subsequent post-lockbox diagnostic](../probe_relative_normalization_v3/README.md).

### Development and reserved comparisons

Each cell gives **development / reserved**. Development uses family-held-out
predictions for the indicated arm. The star marks the 2B choice frozen for
that target. The scorer evaluated only Col 0, frozen 2A, the starred arm
and MaskOnly-AvailabilityControl. A blank second measurement marked
`n/a` means the scorer never evaluated that arm on reserved families.
An undefined statistic would appear as `null` with its reason. All reported
slice metrics were defined. The 32 open items are byte losses. Only the
256 B1 items have three choice contrasts each.

R² uses a training mean per development fold and the fixed development
mean on reserved rows. Macro R² gives equal weight to families. MAE, RMSE
and mean row cosine use pooled rows. Rep. R² and p use one representative
per parent and 1,000 target permutations within size terciles. Development
refits on representatives. Reserved tests condition on fixed development
fits and test the target-permutation null within each arm. They do not test
pairwise differences between arms. A small p can coexist with negative R².

### Full cohort

#### T1 · B1 four-choice accuracy

| Arm | Pooled R² | Macro R² | Rep. R² | Rep. p | MAE | RMSE | Cosine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Col 0 `raw/ridge` | -0.0623 / -0.0646 | -0.8102 / -0.1396 | -0.0841 / -0.0815 | 0.7303 / 0.8661 | 0.0175 / 0.0292 | 0.0316 / 0.0480 | 0.9931 / 0.9894 |
| 2A `blind/rbf` | -0.0011 / -0.0048 | 0.0188 / -0.0067 | -0.0016 / -0.0041 | 0.5285 / 0.7043 | 0.0159 / 0.0268 | 0.0307 / 0.0466 | 0.9936 / 0.9907 |
| 2B `open/ridge` | -17.6617 / n/a | -6.7558 / n/a | -87.2214 / n/a | 0.1738 / n/a | 0.0279 / n/a | 0.1325 / n/a | 0.9825 / n/a |
| 2B `internal/ridge` | -0.2110 / n/a | -6.1174 / n/a | -0.2308 / n/a | 0.9281 / n/a | 0.0210 / n/a | 0.0338 / n/a | 0.9922 / n/a |
| 2B `greedy/ridge` | -0.0739 / n/a | -4.1518 / n/a | -0.0436 / n/a | 0.0649 / n/a | 0.0185 / n/a | 0.0318 / n/a | 0.9931 / n/a |
| 2B `replay/ridge` | -0.0966 / n/a | -1.0237 / n/a | -0.1029 / n/a | 0.3596 / n/a | 0.0192 / n/a | 0.0321 / n/a | 0.9930 / n/a |
| 2B ★ `fixed/ridge` | -0.0573 / -0.0642 | -3.1185 / -0.0645 | -0.0678 / -0.0615 | 0.1988 / 0.0889 | 0.0185 / 0.0296 | 0.0315 / 0.0480 | 0.9932 / 0.9899 |
| 2B `trajectory/ridge` | -0.1192 / n/a | -3.1073 / n/a | -0.0812 / n/a | 0.0480 / n/a | 0.0199 / n/a | 0.0325 / n/a | 0.9928 / n/a |
| 2B `control/ridge` | -0.1324 / n/a | -4.2638 / n/a | -0.1387 / n/a | 0.3267 / n/a | 0.0202 / n/a | 0.0326 / n/a | 0.9927 / n/a |
| 2B `combined/ridge` | -6.9585 / n/a | -9.0843 / n/a | -5.4291 / n/a | 0.3746 / n/a | 0.0276 / n/a | 0.0865 / n/a | 0.9800 / n/a |
| `MaskOnly-AvailabilityControl` | 0.0007 / -0.0027 | -0.0365 / -0.0074 | -0.0006 / -0.0041 | 0.3357 / 1.0000 | 0.0158 / 0.0267 | 0.0307 / 0.0466 | 0.9936 / 0.9907 |

#### T2 · B1 relative domain NLL

| Arm | Pooled R² | Macro R² | Rep. R² | Rep. p | MAE | RMSE | Cosine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Col 0 `raw/ridge` | -0.1888 / -0.2339 | -0.1139 / -0.6080 | -0.1537 / -0.1051 | 0.9760 / 0.7413 | 0.1663 / 0.2168 | 0.2607 / 0.3205 | 0.1016 / -0.0841 |
| 2A `raw/cosine` | 0.0011 / 0.0043 | -0.0618 / -0.0015 | -0.1499 / 0.0053 | 0.9990 / 0.3576 | 0.1467 / 0.1860 | 0.2390 / 0.2879 | 0.0123 / -0.1687 |
| 2B `open/ridge` | -252.6011 / n/a | -67.1217 / n/a | -720.7198 / n/a | 0.8911 / n/a | 0.4708 / n/a | 3.8080 / n/a | 0.0550 / n/a |
| 2B `internal/ridge` | -0.1306 / n/a | -0.4503 / n/a | -0.1465 / n/a | 0.4026 / n/a | 0.1624 / n/a | 0.2543 / n/a | 0.1456 / n/a |
| 2B `greedy/ridge` | -0.0569 / n/a | -1.1001 / n/a | -0.0875 / n/a | 0.5994 / n/a | 0.1593 / n/a | 0.2458 / n/a | 0.0934 / n/a |
| 2B `replay/ridge` | -0.0481 / n/a | 0.0000 / n/a | -0.1023 / n/a | 0.4296 / n/a | 0.1530 / n/a | 0.2448 / n/a | 0.1271 / n/a |
| 2B ★ `fixed/ridge` | 0.0082 / -0.0270 | -0.0399 / -0.0459 | -0.0728 / -0.0223 | 0.3437 / 0.2577 | 0.1481 / 0.1906 | 0.2381 / 0.2924 | 0.1828 / 0.0263 |
| 2B `trajectory/ridge` | -0.0265 / n/a | -0.6621 / n/a | -0.1211 / n/a | 0.3956 / n/a | 0.1510 / n/a | 0.2423 / n/a | 0.1305 / n/a |
| 2B `control/ridge` | -0.0090 / n/a | -0.0432 / n/a | -0.1380 / n/a | 0.3946 / n/a | 0.1493 / n/a | 0.2402 / n/a | 0.1911 / n/a |
| 2B `combined/ridge` | -18.5345 / n/a | -5.6458 / n/a | -21.6629 / n/a | 0.8012 / n/a | 0.2437 / n/a | 1.0569 / n/a | 0.1517 / n/a |
| `MaskOnly-AvailabilityControl` | 0.0119 / -0.0051 | -0.0175 / -0.0087 | 0.0068 / -0.0067 | 0.0300 / 0.8801 | 0.1467 / 0.1858 | 0.2377 / 0.2893 | 0.0433 / -0.1267 |

#### T3 · B1 contrasts on 256 items

| Arm | Pooled R² | Macro R² | Rep. R² | Rep. p | MAE | RMSE | Cosine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Col 0 `raw/ridge` | 0.8665 / 0.8660 | 0.8024 / 0.8141 | 0.8821 / 0.8638 | 0.0010 / 0.0010 | 0.2257 / 0.3272 | 0.3616 / 0.5249 | 0.9021 / 0.8680 |
| 2A `raw/ridge` | 0.8665 / 0.8660 | 0.8024 / 0.8141 | 0.8821 / 0.8638 | 0.0010 / 0.0010 | 0.2257 / 0.3272 | 0.3616 / 0.5249 | 0.9021 / 0.8680 |
| 2B `open/ridge` | -390.6667 / n/a | -77.5164 / n/a | -824.1127 / n/a | 0.9650 / n/a | 2.7239 / n/a | 19.5844 / n/a | 0.6150 / n/a |
| 2B ★ `internal/ridge` | 0.0706 / -0.6133 | 0.0830 / -0.9675 | 0.0372 / -1.3245 | 0.0010 / 0.5924 | 0.6451 / 1.0362 | 0.9540 / 1.8215 | 0.6341 / 0.2134 |
| 2B `greedy/ridge` | -0.0049 / n/a | -0.2419 / n/a | 0.0111 / n/a | 0.0080 / n/a | 0.6606 / n/a | 0.9920 / n/a | 0.6334 / n/a |
| 2B `replay/ridge` | -0.1544 / n/a | 0.0185 / n/a | -0.3269 / n/a | 0.9760 / n/a | 0.6922 / n/a | 1.0632 / n/a | 0.5615 / n/a |
| 2B `fixed/ridge` | 0.0053 / n/a | 0.1340 / n/a | -0.0318 / n/a | 0.0839 / n/a | 0.6798 / n/a | 0.9869 / n/a | 0.6219 / n/a |
| 2B `trajectory/ridge` | -0.0961 / n/a | -0.0612 / n/a | -0.1224 / n/a | 0.3966 / n/a | 0.6790 / n/a | 1.0360 / n/a | 0.5703 / n/a |
| 2B `control/ridge` | -0.0437 / n/a | 0.0937 / n/a | -0.0956 / n/a | 0.1968 / n/a | 0.6806 / n/a | 1.0110 / n/a | 0.5807 / n/a |
| 2B `combined/ridge` | -5.6538 / n/a | -0.9952 / n/a | -13.6751 / n/a | 0.8432 / n/a | 0.8603 / n/a | 2.5526 / n/a | 0.6361 / n/a |
| `MaskOnly-AvailabilityControl` | -0.0197 / 0.0224 | 0.0142 / 0.0145 | -0.0074 / 0.0224 | 0.7273 / 0.1469 | 0.6707 / 0.9313 | 0.9993 / 1.4179 | 0.6402 / 0.2690 |

#### B1 uncentered domain NLL

| Arm | Pooled R² | Macro R² | Rep. R² | Rep. p | MAE | RMSE | Cosine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Col 0 `raw/ridge` | -0.3133 / -0.3900 | -0.3509 / -0.2166 | -0.4047 / -0.3748 | 0.9720 / 0.6793 | 1.3023 / 1.7489 | 2.2349 / 2.7106 | 0.9711 / 0.9863 |
| 2A `blind/ridge` | 0.5229 / 0.8792 | 0.5772 / 0.8021 | 0.4247 / 0.7669 | 0.0010 / 0.0010 | 0.9665 / 0.5906 | 1.3471 / 0.7990 | 0.9954 / 0.9637 |
| 2B `open/ridge` | -87.9049 / n/a | -20.1004 / n/a | -37.6124 / n/a | 0.3147 / n/a | 3.0938 / n/a | 18.3883 / n/a | 0.9956 / n/a |
| 2B `internal/ridge` | 0.2365 / n/a | 0.0932 / n/a | 0.2082 / n/a | 0.0010 / n/a | 1.0317 / n/a | 1.7040 / n/a | 0.9951 / n/a |
| 2B `greedy/ridge` | -0.0178 / n/a | -0.3706 / n/a | -0.1424 / n/a | 0.7562 / n/a | 1.3405 / n/a | 1.9675 / n/a | 0.9956 / n/a |
| 2B `replay/ridge` | 0.2509 / n/a | -0.7240 / n/a | 0.2456 / n/a | 0.0010 / n/a | 1.0593 / n/a | 1.6879 / n/a | 0.9955 / n/a |
| 2B `fixed/ridge` | 0.2568 / n/a | 0.3777 / n/a | 0.2443 / n/a | 0.0010 / n/a | 1.1190 / n/a | 1.6813 / n/a | 0.9958 / n/a |
| 2B `trajectory/ridge` | 0.2459 / n/a | -0.6115 / n/a | 0.1375 / n/a | 0.0010 / n/a | 1.0684 / n/a | 1.6935 / n/a | 0.9956 / n/a |
| 2B ★ `control/ridge` | 0.4304 / 0.7884 | 0.0999 / 0.6445 | 0.3798 / 0.4903 | 0.0010 / 0.0010 | 0.9425 / 0.7370 | 1.4719 / 1.0575 | 0.9957 / 0.9917 |
| 2B `combined/ridge` | -0.0764 / n/a | 0.0306 / n/a | -0.0848 / n/a | 0.0050 / n/a | 1.0501 / n/a | 2.0233 / n/a | 0.9921 / n/a |
| `MaskOnly-AvailabilityControl` | -0.0190 / 0.0157 | 0.0374 / 0.0260 | -0.0165 / 0.0245 | 0.7512 / 0.1469 | 1.2678 / 1.6995 | 1.9686 / 2.2810 | 0.9958 / 0.9929 |

#### OpenEnded-8Domain · Relative NLL

| Arm | Pooled R² | Macro R² | Rep. R² | Rep. p | MAE | RMSE | Cosine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Col 0 `raw/ridge` | -0.3358 / -12.9941 | -4.6240 / -17.0276 | -0.2531 / -4.3599 | 0.8881 / 0.0450 | 1.1883 / 0.8445 | 3.3222 / 1.3294 | 0.2038 / 0.0602 |
| 2A `raw/cosine` | 0.0003 / 0.1627 | -0.0861 / 0.1354 | 0.0013 / 0.1886 | 0.0130 / 0.0330 | 0.6703 / 0.2640 | 2.8740 / 0.3252 | 0.4335 / 0.4402 |
| 2B `open/ridge` | -0.9283 / n/a | 0.7336 / n/a | -1.4567 / n/a | 0.3027 / n/a | 0.4626 / n/a | 3.9915 / n/a | 0.5690 / n/a |
| 2B `internal/ridge` | -0.0674 / n/a | -0.5603 / n/a | -0.1103 / n/a | 0.4416 / n/a | 0.7866 / n/a | 2.9697 / n/a | 0.4602 / n/a |
| 2B `greedy/ridge` | -0.3490 / n/a | -6.2325 / n/a | -0.3991 / n/a | 0.9800 / n/a | 1.2608 / n/a | 3.3386 / n/a | 0.3975 / n/a |
| 2B `replay/ridge` | -0.4631 / n/a | -1.6253 / n/a | -0.2009 / n/a | 0.7962 / n/a | 1.2302 / n/a | 3.4769 / n/a | 0.3862 / n/a |
| 2B `fixed/ridge` | -0.2345 / n/a | -0.4480 / n/a | -0.1481 / n/a | 0.8112 / n/a | 0.9527 / n/a | 3.1937 / n/a | 0.4028 / n/a |
| 2B `trajectory/ridge` | -0.4352 / n/a | -7.9234 / n/a | -0.5438 / n/a | 0.9790 / n/a | 1.4001 / n/a | 3.4435 / n/a | 0.3629 / n/a |
| 2B `control/ridge` | -0.4221 / n/a | -1.7876 / n/a | -0.2864 / n/a | 0.7842 / n/a | 1.1532 / n/a | 3.4278 / n/a | 0.3674 / n/a |
| 2B ★ `combined/ridge` | 0.0098 / -0.9938 | 0.5100 / -0.3324 | 0.0828 / -2.4815 | 0.0070 / 0.0240 | 0.6744 / 0.2644 | 2.8603 / 0.5018 | 0.4385 / 0.4631 |
| `MaskOnly-AvailabilityControl` | 0.0008 / -0.0819 | 0.1164 / -0.0782 | 0.0002 / -0.0819 | 0.2478 / 1.0000 | 0.6482 / 0.3185 | 2.8732 / 0.3696 | 0.4277 / 0.3854 |

#### OpenEnded-8Domain · Uncentered NLL

| Arm | Pooled R² | Macro R² | Rep. R² | Rep. p | MAE | RMSE | Cosine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Col 0 `raw/ridge` | -0.3566 / -12.9840 | -3.7459 / -20.2250 | -0.2065 / -3.9243 | 0.8052 / 0.7642 | 13.3311 / 9.0777 | 31.5316 / 13.2421 | 0.4005 / -0.1419 |
| 2A `blind/ridge` | -0.2251 / -13.8607 | -7.2247 / -23.7898 | -0.1646 / -10.3577 | 0.3576 / 0.9041 | 10.9876 / 10.1223 | 29.9640 / 13.6509 | 0.5040 / -0.0032 |
| 2B ★ `open/ridge` | 0.9250 / 0.9981 | 0.9890 / 0.9974 | 0.7957 / 0.9979 | 0.0060 / 0.0010 | 0.9917 / 0.1168 | 7.4121 / 0.1559 | 0.9977 / 0.9945 |
| 2B `internal/ridge` | -0.0582 / n/a | -0.3614 / n/a | -0.0939 / n/a | 0.3766 / n/a | 8.1972 / n/a | 27.8479 / n/a | 0.6392 / n/a |
| 2B `greedy/ridge` | -0.3506 / n/a | -4.4554 / n/a | -0.4026 / n/a | 0.9830 / n/a | 13.2331 / n/a | 31.4613 / n/a | 0.9012 / n/a |
| 2B `replay/ridge` | -0.4382 / n/a | -1.2999 / n/a | -0.1933 / n/a | 0.7652 / n/a | 12.9045 / n/a | 32.4663 / n/a | 0.8224 / n/a |
| 2B `fixed/ridge` | -0.1955 / n/a | -0.2319 / n/a | -0.1155 / n/a | 0.7383 / n/a | 10.2833 / n/a | 29.6000 / n/a | 0.4973 / n/a |
| 2B `trajectory/ridge` | -0.4293 / n/a | -5.5059 / n/a | -0.5502 / n/a | 0.9810 / n/a | 14.7055 / n/a | 32.3653 / n/a | 0.8755 / n/a |
| 2B `control/ridge` | -0.3723 / n/a | -1.3935 / n/a | -0.2548 / n/a | 0.7333 / n/a | 12.3051 / n/a | 31.7138 / n/a | 0.6099 / n/a |
| 2B `combined/ridge` | 0.3489 / n/a | 0.5885 / n/a | 0.2811 / n/a | 0.0020 / n/a | 6.4431 / n/a | 21.8446 / n/a | 0.6793 / n/a |
| `MaskOnly-AvailabilityControl` | 0.0020 / -0.1078 | 0.1987 / -0.1101 | 0.0017 / -0.1098 | 0.1708 / 1.0000 | 6.8024 / 3.6214 | 27.0454 / 3.7272 | 0.9962 / 0.9952 |

#### OpenEnded-8Domain · 32 individual byte NLLs

| Arm | Pooled R² | Macro R² | Rep. R² | Rep. p | MAE | RMSE | Cosine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Col 0 `raw/ridge` | -0.3575 / -12.9812 | -3.7558 / -20.1420 | -0.2076 / -3.9292 | 0.8052 / 0.7672 | 13.3385 / 9.0789 | 31.9414 / 13.3949 | 0.4041 / -0.1405 |
| 2A `raw/ridge` | -0.3575 / -12.9812 | -3.7558 / -20.1420 | -0.2076 / -3.9292 | 0.8052 / 0.7672 | 13.3385 / 9.0789 | 31.9414 / 13.3949 | 0.4041 / -0.1405 |
| 2B ★ `open/ridge` | 0.8686 / 0.9937 | 0.9818 / 0.9913 | 0.7168 / 0.9934 | 0.0060 / 0.0010 | 1.2223 / 0.2089 | 9.9371 / 0.2849 | 0.9917 / 0.9810 |
| 2B `internal/ridge` | -0.0584 / n/a | -0.3661 / n/a | -0.0943 / n/a | 0.3776 / n/a | 8.2108 / n/a | 28.2041 / n/a | 0.6388 / n/a |
| 2B `greedy/ridge` | -0.3506 / n/a | -4.4792 / n/a | -0.4026 / n/a | 0.9830 / n/a | 13.2479 / n/a | 31.8599 / n/a | 0.8915 / n/a |
| 2B `replay/ridge` | -0.4387 / n/a | -1.3040 / n/a | -0.1934 / n/a | 0.7662 / n/a | 12.9136 / n/a | 32.8835 / n/a | 0.8143 / n/a |
| 2B `fixed/ridge` | -0.1966 / n/a | -0.2357 / n/a | -0.1165 / n/a | 0.7403 / n/a | 10.2894 / n/a | 29.9894 / n/a | 0.4988 / n/a |
| 2B `trajectory/ridge` | -0.4293 / n/a | -5.5401 / n/a | -0.5499 / n/a | 0.9810 / n/a | 14.7171 / n/a | 32.7757 / n/a | 0.8658 / n/a |
| 2B `control/ridge` | -0.3736 / n/a | -1.4036 / n/a | -0.2558 / n/a | 0.7383 / n/a | 12.3075 / n/a | 32.1302 / n/a | 0.6075 / n/a |
| 2B `combined/ridge` | 0.3418 / n/a | 0.5867 / n/a | 0.2768 / n/a | 0.0020 / n/a | 6.4565 / n/a | 22.2420 / n/a | 0.6771 / n/a |
| `MaskOnly-AvailabilityControl` | 0.0020 / -0.1077 | 0.1982 / -0.1098 | 0.0017 / -0.1096 | 0.1698 / 1.0000 | 6.8162 / 3.6298 | 27.3879 / 3.7704 | 0.9881 / 0.9846 |

### Parent-deduplicated cohort

#### T1 · B1 four-choice accuracy

| Arm | Pooled R² | Macro R² | Rep. R² | Rep. p | MAE | RMSE | Cosine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Col 0 `raw/ridge` | -0.1030 / -0.0422 | -0.3709 / -0.0705 | -0.1030 / -0.0422 | 0.8082 / 0.6813 | 0.0175 / 0.0233 | 0.0321 / 0.0393 | 0.9931 / 0.9907 |
| 2A `raw/cosine` | -0.0005 / -0.0004 | 0.0080 / -0.0011 | -0.0005 / -0.0004 | 0.3736 / 0.8731 | 0.0153 / 0.0218 | 0.0305 / 0.0385 | 0.9938 / 0.9915 |
| 2B `open/ridge` | -105.0997 / n/a | -26.3936 / n/a | -105.0997 / n/a | 0.2418 / n/a | 0.0427 / n/a | 0.3145 / n/a | 0.9813 / n/a |
| 2B `internal/ridge` | -0.2654 / n/a | -5.3082 / n/a | -0.2654 / n/a | 0.9840 / n/a | 0.0209 / n/a | 0.0344 / n/a | 0.9920 / n/a |
| 2B ★ `greedy/ridge` | -0.0398 / -0.0367 | -3.3990 / 0.0051 | -0.0398 / -0.0367 | 0.0969 / 0.2428 | 0.0177 / 0.0240 | 0.0311 / 0.0392 | 0.9936 / 0.9913 |
| 2B `replay/ridge` | -0.0873 / n/a | -0.5192 / n/a | -0.0873 / n/a | 0.2068 / n/a | 0.0181 / n/a | 0.0318 / n/a | 0.9932 / n/a |
| 2B `fixed/ridge` | -0.0611 / n/a | -3.2323 / n/a | -0.0611 / n/a | 0.1578 / n/a | 0.0182 / n/a | 0.0315 / n/a | 0.9933 / n/a |
| 2B `trajectory/ridge` | -0.0718 / n/a | -2.7967 / n/a | -0.0718 / n/a | 0.0370 / n/a | 0.0186 / n/a | 0.0316 / n/a | 0.9933 / n/a |
| 2B `control/ridge` | -0.1389 / n/a | -4.0536 / n/a | -0.1389 / n/a | 0.2767 / n/a | 0.0196 / n/a | 0.0326 / n/a | 0.9929 / n/a |
| 2B `combined/ridge` | -4.1418 / n/a | -5.7773 / n/a | -4.1418 / n/a | 0.3606 / n/a | 0.0256 / n/a | 0.0692 / n/a | 0.9884 / n/a |
| `MaskOnly-AvailabilityControl` | -0.0007 / -0.0063 | -0.3865 / -0.0098 | -0.0007 / -0.0063 | 0.3956 / 1.0000 | 0.0154 / 0.0220 | 0.0305 / 0.0386 | 0.9937 / 0.9915 |

#### T2 · B1 relative domain NLL

| Arm | Pooled R² | Macro R² | Rep. R² | Rep. p | MAE | RMSE | Cosine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Col 0 `raw/ridge` | -0.0642 / -0.0289 | -0.0950 / -1.7150 | -0.0642 / -0.0289 | 0.3956 / 0.1369 | 0.1467 / 0.1955 | 0.2481 / 0.3226 | 0.1218 / 0.0489 |
| 2A `separation_16/ridge` | -0.0094 / -0.0093 | -0.0818 / -0.0836 | -0.0094 / -0.0093 | 0.4555 / 0.4426 | 0.1413 / 0.1922 | 0.2416 / 0.3195 | 0.0328 / -0.0373 |
| 2B `open/ridge` | -766.6887 / n/a | -142.5634 / n/a | -766.6887 / n/a | 0.8561 / n/a | 0.6456 / n/a | 6.6625 / n/a | 0.0575 / n/a |
| 2B `internal/ridge` | -0.1457 / n/a | -2.6299 / n/a | -0.1457 / n/a | 0.4406 / n/a | 0.1565 / n/a | 0.2574 / n/a | 0.1118 / n/a |
| 2B `greedy/ridge` | -0.1075 / n/a | -1.4320 / n/a | -0.1075 / n/a | 0.6883 / n/a | 0.1516 / n/a | 0.2531 / n/a | 0.0747 / n/a |
| 2B `replay/ridge` | -0.0998 / n/a | -0.4226 / n/a | -0.0998 / n/a | 0.3067 / n/a | 0.1464 / n/a | 0.2522 / n/a | 0.1275 / n/a |
| 2B ★ `fixed/ridge` | -0.0623 / -0.0060 | -0.5513 / 0.1759 | -0.0623 / -0.0060 | 0.2128 / 0.1748 | 0.1455 / 0.1960 | 0.2478 / 0.3190 | 0.1990 / 0.0680 |
| 2B `trajectory/ridge` | -0.1307 / n/a | -1.9781 / n/a | -0.1307 / n/a | 0.3297 / n/a | 0.1501 / n/a | 0.2557 / n/a | 0.1309 / n/a |
| 2B `control/ridge` | -0.1191 / n/a | -0.7690 / n/a | -0.1191 / n/a | 0.2148 / n/a | 0.1491 / n/a | 0.2544 / n/a | 0.1672 / n/a |
| 2B `combined/ridge` | -13.4259 / n/a | -4.6491 / n/a | -13.4259 / n/a | 0.7183 / n/a | 0.2177 / n/a | 0.9133 / n/a | 0.1041 / n/a |
| `MaskOnly-AvailabilityControl` | 0.0046 / -0.0033 | -0.0305 / 0.0209 | 0.0046 / -0.0033 | 0.0430 / 0.8801 | 0.1395 / 0.1891 | 0.2399 / 0.3186 | 0.0514 / -0.0524 |

#### T3 · B1 contrasts on 256 items

| Arm | Pooled R² | Macro R² | Rep. R² | Rep. p | MAE | RMSE | Cosine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Col 0 `raw/ridge` | 0.8768 / 0.8626 | 0.8060 / 0.7950 | 0.8768 / 0.8626 | 0.0010 / 0.0010 | 0.2277 / 0.2881 | 0.3779 / 0.5126 | 0.9171 / 0.8919 |
| 2A `raw/ridge` | 0.8768 / 0.8626 | 0.8060 / 0.7950 | 0.8768 / 0.8626 | 0.0010 / 0.0010 | 0.2277 / 0.2881 | 0.3779 / 0.5126 | 0.9171 / 0.8919 |
| 2B `open/ridge` | -793.9653 / n/a | -154.4805 / n/a | -793.9653 / n/a | 0.9341 / n/a | 3.6155 / n/a | 30.3522 / n/a | 0.6248 / n/a |
| 2B `internal/ridge` | -0.0044 / n/a | 0.0803 / n/a | -0.0044 / n/a | 0.0100 / n/a | 0.6991 / n/a | 1.0789 / n/a | 0.6292 / n/a |
| 2B ★ `greedy/ridge` | 0.0100 / 0.0117 | -0.2363 / 0.0455 | 0.0100 / 0.0117 | 0.0110 / 0.5614 | 0.6897 / 0.8126 | 1.0711 / 1.3747 | 0.6340 / 0.4718 |
| 2B `replay/ridge` | -0.2566 / n/a | -0.0578 / n/a | -0.2566 / n/a | 0.9061 / n/a | 0.7617 / n/a | 1.2068 / n/a | 0.5309 / n/a |
| 2B `fixed/ridge` | -0.0908 / n/a | 0.0944 / n/a | -0.0908 / n/a | 0.4426 / n/a | 0.7697 / n/a | 1.1243 / n/a | 0.4676 / n/a |
| 2B `trajectory/ridge` | -0.1107 / n/a | -0.1692 / n/a | -0.1107 / n/a | 0.2727 / n/a | 0.7209 / n/a | 1.1345 / n/a | 0.5689 / n/a |
| 2B `control/ridge` | -0.1508 / n/a | 0.0399 / n/a | -0.1508 / n/a | 0.4326 / n/a | 0.7605 / n/a | 1.1548 / n/a | 0.5165 / n/a |
| 2B `combined/ridge` | -11.2189 / n/a | -2.0511 / n/a | -11.2189 / n/a | 0.8072 / n/a | 1.0185 / n/a | 3.7630 / n/a | 0.6309 / n/a |
| `MaskOnly-AvailabilityControl` | -0.0420 / 0.0251 | 0.0134 / 0.0177 | -0.0420 / 0.0251 | 0.9530 / 0.1469 | 0.7217 / 0.8114 | 1.0989 / 1.3653 | 0.6270 / 0.4851 |

#### B1 uncentered domain NLL

| Arm | Pooled R² | Macro R² | Rep. R² | Rep. p | MAE | RMSE | Cosine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Col 0 `raw/ridge` | -0.5900 / -0.5726 | -0.6498 / -0.6555 | -0.5900 / -0.5726 | 0.9710 / 0.8601 | 1.3943 / 1.6532 | 2.6163 / 2.2086 | 0.9764 / 0.9504 |
| 2A `blind/rbf` | 0.2695 / 0.4286 | 0.5183 / 0.1084 | 0.2695 / 0.4286 | 0.0010 / 0.0010 | 1.1727 / 1.0638 | 1.7734 / 1.3313 | 0.9966 / 0.9946 |
| 2B `open/ridge` | -44.7581 / n/a | -8.7439 / n/a | -44.7581 / n/a | 0.3277 / n/a | 2.4128 / n/a | 14.0354 / n/a | 0.9955 / n/a |
| 2B `internal/ridge` | 0.1729 / n/a | 0.2754 / n/a | 0.1729 / n/a | 0.0010 / n/a | 1.0658 / n/a | 1.8870 / n/a | 0.9958 / n/a |
| 2B `greedy/ridge` | -0.0177 / n/a | 0.0596 / n/a | -0.0177 / n/a | 0.1429 / n/a | 1.2887 / n/a | 2.0932 / n/a | 0.9960 / n/a |
| 2B `replay/ridge` | 0.2976 / n/a | -0.5176 / n/a | 0.2976 / n/a | 0.0010 / n/a | 1.0025 / n/a | 1.7390 / n/a | 0.9963 / n/a |
| 2B `fixed/ridge` | 0.1257 / n/a | 0.4762 / n/a | 0.1257 / n/a | 0.0010 / n/a | 1.2364 / n/a | 1.9401 / n/a | 0.9965 / n/a |
| 2B `trajectory/ridge` | 0.2181 / n/a | -0.1333 / n/a | 0.2181 / n/a | 0.0010 / n/a | 1.0466 / n/a | 1.8347 / n/a | 0.9960 / n/a |
| 2B ★ `control/ridge` | 0.3220 / 0.5678 | 0.2381 / 0.2483 | 0.3220 / 0.5678 | 0.0010 / 0.0010 | 1.0485 / 0.8261 | 1.7084 / 1.1578 | 0.9963 / 0.9944 |
| 2B `combined/ridge` | 0.0414 / n/a | 0.2471 / n/a | 0.0414 / n/a | 0.0020 / n/a | 1.0351 / n/a | 2.0315 / n/a | 0.9869 / n/a |
| `MaskOnly-AvailabilityControl` | -0.0734 / 0.0196 | 0.0296 / 0.0099 | -0.0734 / 0.0196 | 0.9570 / 0.1469 | 1.3275 / 1.5203 | 2.1497 / 1.7438 | 0.9966 / 0.9951 |

#### OpenEnded-8Domain · Relative NLL

| Arm | Pooled R² | Macro R² | Rep. R² | Rep. p | MAE | RMSE | Cosine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Col 0 `raw/ridge` | -0.1758 / -2.9606 | -2.7591 / -4.7831 | -0.1758 / -2.9606 | 0.7213 / 0.0420 | 0.8188 / 0.4192 | 2.7907 / 0.5953 | 0.2538 / 0.2475 |
| 2A `separation_16/ridge` | -0.0029 / -0.0441 | -0.0267 / -0.4447 | -0.0029 / -0.0441 | 0.2827 / 0.0250 | 0.4748 / 0.2282 | 2.5774 / 0.3056 | 0.4658 / 0.5261 |
| 2B `open/ridge` | -2.2258 / n/a | 0.3261 / n/a | -2.2258 / n/a | 0.3367 / n/a | 0.4907 / n/a | 4.6225 / n/a | 0.5267 / n/a |
| 2B `internal/ridge` | -0.0692 / n/a | -0.8323 / n/a | -0.0692 / n/a | 0.2438 / n/a | 0.6509 / n/a | 2.6612 / n/a | 0.5203 / n/a |
| 2B `greedy/ridge` | -0.3063 / n/a | -6.1655 / n/a | -0.3063 / n/a | 0.9720 / n/a | 0.9888 / n/a | 2.9415 / n/a | 0.3838 / n/a |
| 2B `replay/ridge` | -0.1496 / n/a | -1.6021 / n/a | -0.1496 / n/a | 0.7043 / n/a | 0.8111 / n/a | 2.7595 / n/a | 0.4161 / n/a |
| 2B `fixed/ridge` | -0.1004 / n/a | -0.2528 / n/a | -0.1004 / n/a | 0.6793 / n/a | 0.6748 / n/a | 2.6998 / n/a | 0.4483 / n/a |
| 2B `trajectory/ridge` | -0.4294 / n/a | -11.5639 / n/a | -0.4294 / n/a | 0.8641 / n/a | 1.1420 / n/a | 3.0770 / n/a | 0.3803 / n/a |
| 2B `control/ridge` | -0.1954 / n/a | -1.7740 / n/a | -0.1954 / n/a | 0.6174 / n/a | 0.8554 / n/a | 2.8138 / n/a | 0.3933 / n/a |
| 2B ★ `combined/ridge` | 0.0914 / -3.0464 | 0.0654 / -0.8834 | 0.0914 / -3.0464 | 0.0010 / 0.0040 | 0.5574 / 0.3164 | 2.4533 / 0.6017 | 0.5032 / 0.3917 |
| `MaskOnly-AvailabilityControl` | 0.0002 / -0.0731 | 0.0728 / -0.0749 | 0.0002 / -0.0731 | 0.2827 / 1.0000 | 0.4687 / 0.2579 | 2.5734 / 0.3099 | 0.4376 / 0.4773 |

#### OpenEnded-8Domain · Uncentered NLL

| Arm | Pooled R² | Macro R² | Rep. R² | Rep. p | MAE | RMSE | Cosine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Col 0 `raw/ridge` | -0.1654 / -2.6932 | -1.8762 / -4.0970 | -0.1654 / -2.6932 | 0.7133 / 0.7692 | 8.4959 / 4.4441 | 26.1608 / 5.7983 | 0.4562 / 0.1909 |
| 2A `blind/rbf` | -0.0003 / 0.0013 | -0.0004 / 0.0010 | -0.0003 / 0.0013 | 0.4226 / 0.4346 | 5.1398 / 2.9103 | 24.2368 / 3.0152 | 0.9968 / 0.9962 |
| 2B ★ `open/ridge` | 0.8406 / 0.9939 | 0.9730 / 0.9935 | 0.8406 / 0.9939 | 0.0010 / 0.0010 | 1.1561 / 0.1848 | 9.6758 / 0.2363 | 0.9966 / 0.9923 |
| 2B `internal/ridge` | -0.0677 / n/a | -0.5590 / n/a | -0.0677 / n/a | 0.2438 / n/a | 6.7154 / n/a | 25.0399 / n/a | 0.7849 / n/a |
| 2B `greedy/ridge` | -0.3088 / n/a | -4.7619 / n/a | -0.3088 / n/a | 0.9790 / n/a | 10.1508 / n/a | 27.7237 / n/a | 0.8248 / n/a |
| 2B `replay/ridge` | -0.1579 / n/a | -1.1301 / n/a | -0.1579 / n/a | 0.7193 / n/a | 8.7152 / n/a | 26.0767 / n/a | 0.9757 / n/a |
| 2B `fixed/ridge` | -0.0939 / n/a | -0.0371 / n/a | -0.0939 / n/a | 0.6503 / n/a | 7.7843 / n/a | 25.3456 / n/a | 0.6109 / n/a |
| 2B `trajectory/ridge` | -0.4362 / n/a | -8.1166 / n/a | -0.4362 / n/a | 0.8771 / n/a | 11.9569 / n/a | 29.0415 / n/a | 0.8881 / n/a |
| 2B `control/ridge` | -0.2016 / n/a | -1.3023 / n/a | -0.2016 / n/a | 0.6024 / n/a | 9.6001 / n/a | 26.5640 / n/a | 0.7166 / n/a |
| 2B `combined/ridge` | 0.2496 / n/a | 0.2129 / n/a | 0.2496 / n/a | 0.0050 / n/a | 5.4714 / n/a | 20.9927 / n/a | 0.8608 / n/a |
| `MaskOnly-AvailabilityControl` | 0.0015 / -0.1118 | 0.1609 / -0.1128 | 0.0015 / -0.1118 | 0.1918 / 1.0000 | 4.8457 / 3.0792 | 24.2149 / 3.1813 | 0.9968 / 0.9962 |

#### OpenEnded-8Domain · 32 individual byte NLLs

| Arm | Pooled R² | Macro R² | Rep. R² | Rep. p | MAE | RMSE | Cosine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Col 0 `raw/ridge` | -0.1657 / -2.6966 | -1.8858 / -4.0809 | -0.1657 / -2.6966 | 0.7133 / 0.7712 | 8.5039 / 4.4473 | 26.4956 / 5.8692 | 0.4577 / 0.1939 |
| 2A `raw/ridge` | -0.1657 / -2.6966 | -1.8858 / -4.0809 | -0.1657 / -2.6966 | 0.7133 / 0.7712 | 8.5039 / 4.4473 | 26.4956 / 5.8692 | 0.4577 / 0.1939 |
| 2B ★ `open/ridge` | 0.7974 / 0.9871 | 0.9671 / 0.9842 | 0.7974 / 0.9871 | 0.0010 / 0.0010 | 1.3067 / 0.2503 | 11.0468 / 0.3463 | 0.9914 / 0.9760 |
| 2B `internal/ridge` | -0.0677 / n/a | -0.5655 / n/a | -0.0677 / n/a | 0.2418 / n/a | 6.7321 / n/a | 25.3577 / n/a | 0.7879 / n/a |
| 2B `greedy/ridge` | -0.3087 / n/a | -4.7785 / n/a | -0.3087 / n/a | 0.9780 / n/a | 10.1641 / n/a | 28.0743 / n/a | 0.8205 / n/a |
| 2B `replay/ridge` | -0.1576 / n/a | -1.1349 / n/a | -0.1576 / n/a | 0.7193 / n/a | 8.7307 / n/a | 26.4039 / n/a | 0.9680 / n/a |
| 2B `fixed/ridge` | -0.0943 / n/a | -0.0397 / n/a | -0.0943 / n/a | 0.6513 / n/a | 7.7871 / n/a | 25.6711 / n/a | 0.6135 / n/a |
| 2B `trajectory/ridge` | -0.4359 / n/a | -8.1622 / n/a | -0.4359 / n/a | 0.8771 / n/a | 11.9738 / n/a | 29.4062 / n/a | 0.8805 / n/a |
| 2B `control/ridge` | -0.2017 / n/a | -1.3120 / n/a | -0.2017 / n/a | 0.6024 / n/a | 9.6038 / n/a | 26.9017 / n/a | 0.7125 / n/a |
| 2B `combined/ridge` | 0.2461 / n/a | 0.2102 / n/a | 0.2461 / n/a | 0.0050 / n/a | 5.4884 / n/a | 21.3083 / n/a | 0.8564 / n/a |
| `MaskOnly-AvailabilityControl` | 0.0015 / -0.1115 | 0.1604 / -0.1124 | 0.0015 / -0.1115 | 0.1948 / 1.0000 | 4.8666 / 3.0828 | 24.5217 / 3.2183 | 0.9896 / 0.9867 |

## Development freeze

The [manifest](dev_2b_freeze_manifest.json) and [SHA-256 sidecar](dev_2b_freeze_manifest.sha256)
record the development fits before joint scoring. Read-only verification
authenticated the 200 receipts and archives, the transfer ledger, the
eligibility masks and both freezes. No reserved outcomes entered these fits.
The four reserved families are `gemma3_text`, `gpt_neox`, `lfm2` and `qwen3`.

Open-text observations predicted the **level of text loss** across development
families. On the full eligible cohort, nested R² was 0.9250 for uncentered
domain NLL and 0.8686 for individual texts. Subtracting each model's mean left
a much weaker relative profile (0.0310 pooled). Its family mean was 0.6743.
The two summaries weight families differently, so that mean alone would
overstate performance on the pooled task. The 32 item outcomes are byte NLL
values. Only B1 T3 uses choice contrasts (256 items, three coordinates each).

For B1, the raw ridge baseline retained a large advantage on T3. Its pooled
R² was 0.8665 against 0.0706 for the best new arm. None of the eight candidate arms
beat the training mean on four-choice accuracy in either cohort. The
availability control slightly exceeded the best new arm on full-cohort T2.
Nested T3 R² fell to -13.6831 when refit on the 122 representatives.
The result is sensitive to which checkpoints enter the fit. These
comparisons do not establish transfer to the four reserved families.

### Development support

| Cohort | B1 rows | B1 parent representatives | Open rows | Open parent representatives | Families, B1 / open |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full | 163 | 122 | 149 | 111 | 12 / 11 |
| Parent-deduplicated | 100 | 100 | 92 | 92 | 12 / 11 |

The 100-row cohort is a frozen subset of the 163 rows. All 24 legacy
development tokenizers were verified, so neither cohort needed a separate
legacy-inclusive analysis. Verification can still identify invalid texts.
All 32 target strings failed the indicated pre-forward check for each
checkpoint below. These exclusions removed the only `openai-gpt` row.
Every B1 target kept the entire development cohort.

<details>
<summary>Open-text exclusions by original panel index</summary>

| Index | Checkpoint | Reason | In 100-row cohort |
| ---: | --- | --- | --- |
| 12 | `episod/tt-tnt` | `roundtrip_utf8_mismatch` | Yes |
| 13 | `P1ayer-1/TinyStories` | `roundtrip_utf8_mismatch` | Yes |
| 32 | `GiangSon-5/c4-gpt-mini-causallm` | `roundtrip_utf8_mismatch` | Yes |
| 43 | `maxgfr/poucet-demo` | `roundtrip_utf8_mismatch` | No |
| 59 | `LongshenOu/m2m_arranger` | `contains_unk_token` | No |
| 69 | `AI4PD/ProtGPT3-112M` | `roundtrip_utf8_mismatch` | Yes |
| 70 | `AI4PD/ProtGPT3-MSA` | `contains_unk_token` | Yes |
| 75 | `episod/tt-tnt-1024` | `roundtrip_utf8_mismatch` | No |
| 121 | `aariciah/gpt2-japanese-20k-lc` | `roundtrip_utf8_mismatch` | Yes |
| 166 | `aariciah/gpt2-japanese-dutch-routed` | `roundtrip_utf8_mismatch` | No |
| 167 | `colinglab/CLASS_IT-140M` | `roundtrip_utf8_mismatch` | No |
| 169 | `openai-community/openai-gpt` | `roundtrip_utf8_mismatch` | Yes |
| 209 | `CLAUSE-Bielefeld/communicative-baby-dpo` | `roundtrip_utf8_mismatch` | Yes |
| 210 | `CLAUSE-Bielefeld/communicative-baby-dpo-synthetic` | `roundtrip_utf8_mismatch` | No |

</details>

### Development comparisons

Each row compares pooled leave-one-family-out R² for Col 0 (raw ridge),
the frozen 2A feature and readout choice, the availability-only control
and the selected 2B arm. The 2B column names the ridge features and final
penalty. Selection used the same development folds, so the selected score
can be optimistic. Nested R² repeats arm and penalty selection inside each fold.
Macro R² averages those nested family scores equally. All family denominators
were defined.

Representative R² and its one-sided p-value use the nested procedure refit
on one checkpoint per parent, with 1,000 permutations within size terciles.
The last column tests the best representative score across the eight new
arms, repeating the search on each draw. Neither test compares two arms
directly or adjusts across targets. A small p-value can accompany negative
R² when permuted fits perform even worse.

#### Full development cohort

| Target | Col 0 | 2A | Mask only | 2B arm (penalty) | Selected R² | Nested R² | Macro R² | Rep. R² | Nested p | Search p |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| T1 accuracy | -0.0623 | -0.0011 | 0.0007 | `fixed` (1000) | -0.0573 | -0.1891 | -3.1459 | -0.0436 | 0.0400 | 0.1129 |
| T2 relative NLL | -0.1888 | 0.0011 | 0.0119 | `fixed` (1000) | 0.0082 | -0.1387 | -0.0689 | -21.6756 | 0.9720 | 0.6673 |
| T3 contrasts | 0.8665 | 0.8665 | -0.0197 | `internal` (1000) | 0.0706 | 0.0706 | 0.0830 | -13.6831 | 0.9700 | 0.0040 |
| B1 uncentered NLL | -0.3133 | 0.5229 | -0.0190 | `control` (100) | 0.4304 | 0.3617 | 0.0867 | 0.3200 | 0.0010 | 0.0010 |
| Open relative NLL | -0.3358 | 0.0003 | 0.0008 | `combined` (1000) | 0.0098 | 0.0310 | 0.6743 | 0.0153 | 0.0050 | 0.0070 |
| Open uncentered NLL | -0.3566 | -0.2251 | 0.0020 | `open` (0.001) | 0.9250 | 0.9250 | 0.9890 | 0.7957 | 0.0010 | 0.0060 |
| Open item NLL | -0.3575 | -0.3575 | 0.0020 | `open` (0.001) | 0.8686 | 0.8686 | 0.9818 | 0.7168 | 0.0010 | 0.0060 |

#### Parent-deduplicated development cohort

| Target | Col 0 | 2A | Mask only | 2B arm (penalty) | Selected R² | Nested R² | Macro R² | Rep. R² | Nested p | Search p |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| T1 accuracy | -0.1030 | -0.0005 | -0.0007 | `greedy` (1000) | -0.0398 | -0.0531 | -3.4215 | -0.0531 | 0.0979 | 0.1399 |
| T2 relative NLL | -0.0642 | -0.0094 | 0.0046 | `fixed` (1000) | -0.0623 | -13.4420 | -3.0362 | -13.4420 | 0.9610 | 0.4745 |
| T3 contrasts | 0.8768 | 0.8768 | -0.0420 | `greedy` (1000) | 0.0100 | -11.2631 | -2.1117 | -11.2631 | 0.9690 | 0.0260 |
| B1 uncentered NLL | -0.5900 | 0.2695 | -0.0734 | `control` (1000) | 0.3220 | 0.2311 | 0.2133 | 0.2311 | 0.0010 | 0.0010 |
| Open relative NLL | -0.1758 | -0.0029 | 0.0002 | `combined` (0.0001) | 0.0914 | 0.0150 | 0.3766 | 0.0150 | 0.0040 | 0.0010 |
| Open uncentered NLL | -0.1654 | -0.0003 | 0.0015 | `open` (1) | 0.8406 | 0.8406 | 0.9730 | 0.8406 | 0.0010 | 0.0010 |
| Open item NLL | -0.1657 | -0.1657 | 0.0015 | `open` (1) | 0.7974 | 0.7974 | 0.9671 | 0.7974 | 0.0010 | 0.0010 |

The manifest includes each arm's penalty grid losses, family metrics, MAE,
RMSE, cosine, representative fits and permutation counts under
`cohorts.<cohort>.targets.<target>`. The separate 2A freeze identifies the
transferred comparators. For T3 and open item NLL, 2A and Col 0 coincide.

## Verify the completed evaluation

From this directory, run `shasum -a 256 -c SHA256SUMS` and
`python -m pytest -q test_unseal_receipts.txt`. These checks use only
retained files. The single joint run is complete. Preserve the start,
claim and results together. The standalone 2A scorer remains unused.

The verifier authenticates the pinned panel, source versions, ledger, receipt
chain, embedded identities and array headers. It compares the recorded tensor
hashes with B1. It does not download checkpoints to recompute those hashes.
The second freeze binds each analysis Python file separately from the two
extraction source epochs. Its analysis digest hashes the sorted, compact JSON
map of filenames to SHA-256 digests. Both freezes and all 200 archives are
bound into one exclusive start record.
The scorer checks the bindings again and claims the run before decoding any
reserved response. Preserve the start and claim even if scoring fails.
All outputs live beside the scripts. A changed freeze or a repeat run fails
closed. File hashes detect changes relative to the retained records. They do
not establish the provenance of a replacement set of files.

## Recovery and eligibility

The original 28 accepted indices below 30 retain their schema 1 source
identities and files. The amendment authenticates both maps of file hashes,
the archived stop records and the original 29 charges. The next 28 charges
cover only pinned tokenizer and configuration files. The remaining 172
charges start at index 30, the sole repeated model attempt. The entire
schedule costs 64,179,731,572 bytes against a cap of 80,530,636,800 bytes.
A missing charged output stops recovery. There are no automatic retries.
For files pinned by Git blob ID, the downloader checks that ID and size,
checks the saved bytes against the stream SHA-256 and records the latter.
Where available it checks the roster SHA-256 directly.

Schema 2 starts at index 30. Before inference, test every unchanged string
for a usable prefix, vocabulary and position bounds, absence of unknown
tokens, and exact UTF-8 recovery with decoding cleanup disabled. A missing
digit only affects replay. An argmax outside the input embeddings invalidates
that greedy path. Neither changes outcome eligibility.

## Analysis

The analyzer requests B1 outcomes and opens individual archives only for the
163 pinned development indices. The parent cohort is the frozen 100-row subset.
The 32 held-out texts supply byte NLL targets only. Each domain contributes
four items. The relative profile subtracts the model's eight-domain mean.
All four original B1 targets remain in the report. For the three new targets,
the frozen 2A comparators transfer the relative domain, uncentered domain and
item contrast winners respectively to the corresponding open-text outcomes.

Each new arm uses ridge. Internal features contain both pools, four quantile
Grams, pairwise centered kernel alignment, log effective ranks and drift.
Mask all derived features with their source availability. Fit each coordinate
mean on valid training rows only and drop columns with no such rows.
Append varying predictor availability indicators, deduplicated on training
rows. The separate `MaskOnly-AvailabilityControl` ridge fit uses indicators
alone and cannot win the channel search. No design includes target masks,
failure reasons, epoch, prefix mode or tokenizer and checkpoint identifiers. Greedy, fixed
and replay each use 32 roots by 16 steps. The two-path comparison holds replay
constant and substitutes fixed for greedy. The combined arm uses observations,
internal features, greedy and replay.

Leave one family out. Within each outer training set, choose penalties by
inner family validation SSE. Repeat probe ordering, imputation, scaling and
kernel fitting on the corresponding training rows. Select the 2B winner by
pooled development R2 among new arms, breaking ties in declaration order.
The final penalty per arm minimizes summed development out-of-fold SSE on
the fixed grid. The nested estimate independently selects both arm and
penalty inside each outer fold. The winner's development score is subject
to selection bias.

B1 retains all 163 and 100 development rows and 37 and 20 reserved rows.
For each open outcome, `verified_primary` requires all 32 target strings
to pass, including tokenizer verification for legacy rows. If reconstruction
fails, `legacy_inclusive_sensitivity` also includes those unverified original
outcomes. Their unavailable predictors remain masked. Never impute outcomes.
All arms share the same eligible rows. The freeze reports exclusions, reasons,
family and parent counts, and the lowest eligible index per parent. Rebuild
size terciles after filtering. Mark groups with fewer than two families
unavailable. Nested development fitting requires at least three families.

Use 1,000 label permutations within size terciles of eligible parent
representatives (122 and 100 for B1). Recompute every inner minimum, nested arm choice
and maximum over new arms per draw. Only label-independent operators are
shared. The 2A comparators are conditional on the earlier freeze.

For the 37 and 20 reserved rows, use the corresponding development target
mean as the R2 reference. Report pooled and equally weighted family means,
elementwise MAE, RMSE and mean row cosine. A zero norm makes the slice
cosine undefined. A zero reference SSE makes R2 and its permutation test
undefined. Empty slices have zero rows and null metrics. If any family lacks
R2, report a null macro R2, the family counts and a separate partial mean.

A development target has no winner when support is empty
(`empty_eligible_support`), nested fitting lacks three families
(`insufficient_eligible_families`) or pooled development R2 is undefined
(`undefined_pooled_dev_objective`). Other targets retain their own fits.
Reserved scoring requires two eligible families.

Conditional on the frozen fits, shuffle reserved target profiles within
parameter terciles of the lowest-index representative per reserved parent.
The one-sided representative R2 test counts ties and uses the plus-one
correction. The pooled diagnostic uses those same draws and holds all
other rows fixed. It can remain defined when representative R2 is null.
