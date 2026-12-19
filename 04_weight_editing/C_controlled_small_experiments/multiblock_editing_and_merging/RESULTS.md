# Editing and merging results

## Planted six-block transformer

| Edits | Method | Flip % | LOEO % | Max anchor drift |
| ---: | --- | ---: | ---: | ---: |
| 4 | SingleBlock | 100.0 | 100.0 | 0 |
| 4 | SequentialResidual-MultiBlock | 100.0 | 100.0 | 0 |
| 8 | SingleBlock | 50.0 | 50.0 | 0 |
| 8 | SequentialResidual-MultiBlock | 100.0 | 100.0 | 0 |
| 16 | SingleBlock | 25.0 | 25.0 | 0 |
| 16 | SequentialResidual-MultiBlock | 100.0 | 100.0 | 0 |
| 24 | SingleBlock | 16.7 | 16.7 | 0 |
| 24 | SequentialResidual-MultiBlock | 100.0 | 100.0 | 0 |

## EleutherAI/pythia-70m

Selected layers [3, 5] (zero-based), relative ridge 0.01, covariance cutoff 0.0.

Brackets give 95% item bootstrap intervals. Interference uses logits.

| Edits | Arm | Flip % | LOEO % | Paraphrase % | PPL | Interference |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 8 | Origin-Unedited | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 138.9 [115, 167.4] | 0 [0, 0] |
| 8 | SingleBlock-MidLayer | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 0.0 [0.0, 0.0] | 678.9 [525, 866.1] | 0.01765 [0.01403, 0.02091] |
| 8 | UniformMultiBlock-NaiveSum | 12.5 [0.0, 37.5] | 12.5 [0.0, 37.5] | 12.5 [0.0, 31.2] | 1256 [1000, 1568] | 0.4663 [0.2342, 0.8203] |
| 8 | Theorem6-SequentialMultiBlock | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 0.0 [0.0, 0.0] | 685.2 [529.8, 873.9] | 0.01626 [0.01347, 0.0191] |
| 8 | RandomNullspace-MatchedNorm | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 144 [119.6, 173.2] | 0.03202 [0.02813, 0.03655] |
| 16 | Origin-Unedited | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 138.9 [114.1, 168.6] | 0 [0, 0] |
| 16 | SingleBlock-MidLayer | 100.0 [100.0, 100.0] | 93.8 [81.2, 100.0] | 0.0 [0.0, 0.0] | 856.3 [669.9, 1084] | 0.02904 [0.02346, 0.03547] |
| 16 | UniformMultiBlock-NaiveSum | 12.5 [0.0, 31.2] | 6.2 [0.0, 18.8] | 12.5 [0.0, 31.2] | 3.135e+05 [1.357e+05, 6.739e+05] | 1.385 [0.7481, 2.149] |
| 16 | Theorem6-SequentialMultiBlock | 100.0 [100.0, 100.0] | 93.8 [81.2, 100.0] | 0.0 [0.0, 0.0] | 928.1 [726.1, 1181] | 0.02513 [0.01938, 0.03196] |
| 16 | RandomNullspace-MatchedNorm | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 150.5 [124.1, 181.9] | 0.06706 [0.05698, 0.07664] |
| 32 | Origin-Unedited | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 138.9 [115, 169.1] | 0 [0, 0] |
| 32 | SingleBlock-MidLayer | 93.8 [84.4, 100.0] | 78.1 [62.5, 90.6] | 4.7 [0.0, 9.4] | 1262 [950.8, 1651] | 0.04839 [0.03782, 0.06108] |
| 32 | UniformMultiBlock-NaiveSum | 12.5 [3.1, 25.0] | 9.4 [0.0, 18.8] | 12.5 [4.7, 20.3] | 2.669e+04 [1.783e+04, 4.014e+04] | 1.35 [0.8803, 1.905] |
| 32 | Theorem6-SequentialMultiBlock | 100.0 [100.0, 100.0] | 84.4 [71.9, 96.9] | 14.1 [6.2, 23.4] | 1907 [1373, 2613] | 0.04811 [0.03734, 0.06128] |
| 32 | RandomNullspace-MatchedNorm | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 169.4 [140.6, 206] | 0.0891 [0.07838, 0.1004] |

### Sequential minus middle-layer baseline

Paired differences use the same resampled rows in both arms.

| Edits | LOEO difference in percentage points | Anchor PPL difference |
| ---: | ---: | ---: |
| 8 | 0.0 [0.0, 0.0] | 6.361 [2.463, 11.44] |
| 16 | 0.0 [0.0, 0.0] | 71.88 [46.19, 106.3] |
| 32 | 6.2 [0.0, 15.6] | 645.2 [402.8, 1004] |

### Domain transfer

Arithmetic scale 0.75, TIES density 0.25. Lower values are better. Domain losses are nats per completion byte.

| Arm | JSON | Units | Mean | English PPL |
| --- | ---: | ---: | ---: | ---: |
| Base-Origin | 0.5083 | 2.1675 | 1.3379 | 147.42 |
| Specialist-A | 0.2447 | 2.1981 | 1.2214 | 149.96 |
| Specialist-B | 0.8142 | 0.3176 | 0.5659 | 184.71 |
| NaiveWeightAverage | 0.1612 | 0.5888 | 0.3750 | 149.49 |
| TaskArithmetic | 0.1835 | 0.3390 | 0.2612 | 164.77 |
| TIES-Merging | 0.2031 | 0.3183 | 0.2607 | 165.20 |
| NullspaceBehavioralMerge | 0.2817 | 1.0974 | 0.6896 | 145.13 |

## HuggingFaceTB/SmolLM2-135M

Selected layers [22, 23, 24, 25, 26, 27, 28, 29] (zero-based), relative ridge 0.25, covariance cutoff 0.01.

Brackets give 95% item bootstrap intervals. Interference uses logits.

| Edits | Arm | Flip % | LOEO % | Paraphrase % | PPL | Interference |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 8 | Origin-Unedited | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 55.19 [43.69, 68.85] | 0 [0, 0] |
| 8 | SingleBlock-MidLayer | 12.5 [0.0, 37.5] | 12.5 [0.0, 37.5] | 12.5 [0.0, 31.2] | 126 [95.35, 164.1] | 2.084 [1.453, 2.783] |
| 8 | UniformMultiBlock-NaiveSum | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 2.389e+07 [1.315e+07, 4.613e+07] | 3.52 [1.858, 5.405] |
| 8 | Theorem6-SequentialMultiBlock | 62.5 [25.0, 87.5] | 62.5 [25.0, 87.5] | 18.8 [0.0, 43.9] | 59.92 [47.27, 75.26] | 0.3602 [0.2231, 0.5134] |
| 8 | RandomNullspace-MatchedNorm | 12.5 [0.0, 37.5] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 58.4 [46.17, 73.61] | 0.05332 [0.03592, 0.07925] |
| 16 | Origin-Unedited | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 55.19 [43.41, 69.48] | 0 [0, 0] |
| 16 | SingleBlock-MidLayer | 18.8 [0.0, 43.8] | 18.8 [0.0, 43.8] | 6.2 [0.0, 15.6] | 247.4 [179.5, 340.4] | 1.589 [1.332, 1.855] |
| 16 | UniformMultiBlock-NaiveSum | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 4.436e+12 [8.712e+11, 2.488e+13] | 2.599 [1.807, 3.583] |
| 16 | Theorem6-SequentialMultiBlock | 75.0 [50.0, 93.8] | 68.8 [43.8, 93.8] | 18.8 [6.2, 31.2] | 104.8 [81.65, 134.7] | 0.6454 [0.5138, 0.8203] |
| 16 | RandomNullspace-MatchedNorm | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 77.9 [60.8, 99.07] | 0.03158 [0.0241, 0.04003] |
| 32 | Origin-Unedited | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 55.19 [44.15, 68.97] | 0 [0, 0] |
| 32 | SingleBlock-MidLayer | 21.9 [9.4, 37.5] | 18.8 [6.2, 34.4] | 0.0 [0.0, 0.0] | 599.7 [413.7, 858.5] | 1.178 [1.017, 1.367] |
| 32 | UniformMultiBlock-NaiveSum | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 2.24e+10 [6.158e+09, 8.505e+10] | 3.816 [3.26, 4.422] |
| 32 | Theorem6-SequentialMultiBlock | 75.0 [59.4, 87.5] | 65.6 [50.0, 81.2] | 3.1 [0.0, 7.8] | 510.7 [265.4, 1326] | 0.6598 [0.5526, 0.7825] |
| 32 | RandomNullspace-MatchedNorm | 6.2 [0.0, 15.6] | 0.0 [0.0, 0.0] | 6.2 [1.6, 12.5] | 119.5 [92.24, 154.5] | 0.03174 [0.02552, 0.03788] |

### Sequential minus middle-layer baseline

Paired differences use the same resampled rows in both arms.

| Edits | LOEO difference in percentage points | Anchor PPL difference |
| ---: | ---: | ---: |
| 8 | 50.0 [12.5, 87.5] | -66.07 [-92.92, -45.04] |
| 16 | 50.0 [25.0, 75.0] | -142.6 [-223.6, -86.53] |
| 32 | 46.9 [25.0, 65.6] | -89.03 [-364.2, 587.2] |

### Domain transfer

Arithmetic scale 0.75, TIES density 0.1. Lower values are better. Domain losses are nats per completion byte.

| Arm | JSON | Units | Mean | English PPL |
| --- | ---: | ---: | ---: | ---: |
| Base-Origin | 0.5104 | 1.1909 | 0.8507 | 69.87 |
| Specialist-A | 0.1466 | 1.1998 | 0.6732 | 89.04 |
| Specialist-B | 0.4859 | 0.1681 | 0.3270 | 82.20 |
| NaiveWeightAverage | 0.1668 | 0.3471 | 0.2569 | 72.21 |
| TaskArithmetic | 0.1504 | 0.2306 | 0.1905 | 76.66 |
| TIES-Merging | 0.1537 | 0.2041 | 0.1789 | 72.77 |
| NullspaceBehavioralMerge | 0.2022 | 0.3528 | 0.2775 | 70.13 |
