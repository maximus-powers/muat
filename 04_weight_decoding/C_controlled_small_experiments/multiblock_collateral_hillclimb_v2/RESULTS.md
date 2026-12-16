# Paired exploratory follow-up on the 0.4.0 panel

The primary arm is Combined. The 0.4.0 rows are preserved observations. Each size uses a different subject batch. Domain losses are nats per completion byte. English PPL pools 48 texts. See the [protocol and limitations](README.md).

## EleutherAI/pythia-70m

Development selection was **feasible** with beta 0.001 and rho 0.25. Base PPL was 147.73. The ceiling was 177.27. The selected arm had 12/12 strict flips and PPL 148.60.

Layers [3, 5] used 11,520 fit tokens. Hard projector dimensions remaining in layer order were [0, 0].

| Edits | Method | Flip | Strict LOEO | Paraphrase | Anchor PPL |
| ---: | --- | ---: | ---: | ---: | ---: |
| 8 | Base | 0/8 | 0/8 | 0/16 | 138.87 |
| 8 | Col 0 SingleBlock | 8/8 | 8/8 | 0/16 | 678.86 |
| 8 | Col 1 SequentialMultiBlock | 8/8 | 8/8 | 0/16 | 685.22 |
| 8 | Expanded all tokens | 0/8 | 0/8 | 0/16 | 138.87 |
| 8 | Prefix context only | 0/8 | 0/8 | 0/16 | 138.87 |
| 8 | Tikhonov cap only | 8/8 | 8/8 | 1/16 | 152.88 |
| 8 | Combined | 8/8 | 8/8 | 8/16 | 142.56 |
| 16 | Base | 0/16 | 0/16 | 0/32 | 138.87 |
| 16 | Col 0 SingleBlock | 16/16 | 15/16 | 0/32 | 856.26 |
| 16 | Col 1 SequentialMultiBlock | 16/16 | 15/16 | 0/32 | 928.15 |
| 16 | Expanded all tokens | 0/16 | 0/16 | 0/32 | 138.87 |
| 16 | Prefix context only | 0/16 | 0/16 | 0/32 | 138.87 |
| 16 | Tikhonov cap only | 16/16 | 15/16 | 2/32 | 153.98 |
| 16 | Combined | 15/16 | 14/16 | 8/32 | 143.95 |
| 32 | Base | 0/32 | 0/32 | 0/64 | 138.87 |
| 32 | Col 0 SingleBlock | 30/32 | 25/32 | 3/64 | 1261.73 |
| 32 | Col 1 SequentialMultiBlock | 32/32 | 27/32 | 9/64 | 1906.89 |
| 32 | Expanded all tokens | 0/32 | 0/32 | 0/64 | 138.87 |
| 32 | Prefix context only | 0/32 | 0/32 | 0/64 | 138.87 |
| 32 | Tikhonov cap only | 32/32 | 30/32 | 5/64 | 148.82 |
| 32 | Combined | 31/32 | 29/32 | 8/64 | 142.36 |

### Combined minus reference

Entries give percentage point differences for the first three metrics and raw PPL differences for the last. Brackets give paired 95% percentile intervals.

| Edits | Reference | Flip | Strict LOEO | Paraphrase | Anchor PPL |
| ---: | --- | ---: | ---: | ---: | ---: |
| 8 | Col 0 SingleBlock | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +50.00 [+25.00, +75.00] | -536.30 [-700.83, -400.50] |
| 8 | Col 1 SequentialMultiBlock | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +50.00 [+25.00, +75.00] | -542.66 [-709.56, -404.37] |
| 8 | Expanded all tokens | +100.00 [+100.00, +100.00] | +100.00 [+100.00, +100.00] | +50.00 [+25.00, +75.00] | +3.69 [+0.39, +7.92] |
| 8 | Prefix context only | +100.00 [+100.00, +100.00] | +100.00 [+100.00, +100.00] | +50.00 [+25.00, +75.00] | +3.69 [+0.39, +7.92] |
| 8 | Tikhonov cap only | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +43.75 [+18.75, +75.00] | -10.31 [-18.82, -3.50] |
| 16 | Col 0 SingleBlock | -6.25 [-18.75, +0.00] | -6.25 [-18.75, +0.00] | +25.00 [+12.50, +37.50] | -712.32 [-916.09, -543.80] |
| 16 | Col 1 SequentialMultiBlock | -6.25 [-18.75, +0.00] | -6.25 [-18.75, +0.00] | +25.00 [+12.50, +37.50] | -784.20 [-1015.57, -596.97] |
| 16 | Expanded all tokens | +93.75 [+81.25, +100.00] | +87.50 [+68.75, +100.00] | +25.00 [+12.50, +37.50] | +5.08 [+1.46, +8.88] |
| 16 | Prefix context only | +93.75 [+81.25, +100.00] | +87.50 [+68.75, +100.00] | +25.00 [+12.50, +37.50] | +5.08 [+1.46, +8.88] |
| 16 | Tikhonov cap only | -6.25 [-18.75, +0.00] | -6.25 [-18.75, +0.00] | +18.75 [+3.12, +34.38] | -10.03 [-18.73, -3.28] |
| 32 | Col 0 SingleBlock | +3.12 [-6.25, +15.62] | +12.50 [-6.25, +31.25] | +7.81 [+0.00, +15.66] | -1119.38 [-1482.67, -830.36] |
| 32 | Col 1 SequentialMultiBlock | -3.12 [-9.38, +0.00] | +6.25 [-12.50, +21.88] | -1.56 [-14.06, +10.94] | -1764.54 [-2448.35, -1246.00] |
| 32 | Expanded all tokens | +96.88 [+90.62, +100.00] | +90.62 [+81.17, +100.00] | +12.50 [+6.25, +20.31] | +3.49 [+0.22, +7.09] |
| 32 | Prefix context only | +96.88 [+90.62, +100.00] | +90.62 [+81.17, +100.00] | +12.50 [+6.25, +20.31] | +3.49 [+0.22, +7.09] |
| 32 | Tikhonov cap only | -3.12 [-9.38, +0.00] | -3.12 [-15.62, +9.38] | +4.69 [-4.69, +14.06] | -6.47 [-11.91, -1.82] |

### Specialist transfer

TIES selected density 0.25. Ridge selected strength 1.0 and shrinkage matched strength 1.0. The hybrid selected density 1.0 and strength 1.0.

| Method | A | B | Mean | English PPL | Absolute gap to Base | Delta norm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base-Origin | 0.50833 | 2.16751 | 1.33792 | 147.418 | 0.000 | 0.00000 |
| Specialist-A | 0.24468 | 2.19809 | 1.22139 | 149.963 | 2.544 | 0.14997 |
| Specialist-B | 0.81417 | 0.31756 | 0.56586 | 184.708 | 37.290 | 0.30765 |
| TIES-Only | 0.20313 | 0.31833 | 0.26073 | 165.196 | 17.778 | 0.28428 |
| SoftRidgeProtection-Only | 0.20300 | 0.84543 | 0.52422 | 144.847 | 2.571 | 0.23978 |
| NormMatched-Shrinkage | 0.17638 | 0.36026 | 0.26832 | 160.760 | 13.342 | 0.23978 |
| Hybrid-TIES-Then-RidgeProtection | 0.31304 | 1.16303 | 0.73804 | 145.590 | 1.828 | 0.19602 |
| NormMatched-AtRidgeWinner | 0.17638 | 0.36026 | 0.26832 | 160.760 | 13.342 | 0.23978 |

Among the four tuned merges, TIES-Only had the lowest mean byte loss. SoftRidgeProtection-Only had the lowest English PPL. Hybrid-TIES-Then-RidgeProtection was closest to Base PPL.

## HuggingFaceTB/SmolLM2-135M

Development selection was **feasible** with beta 0.1 and rho 0.25. Base PPL was 72.86. The ceiling was 87.43. The selected arm had 7/12 strict flips and PPL 72.43.

Layers [22, 23, 24, 25, 26, 27, 28, 29] used 11,520 fit tokens. Hard projector dimensions remaining in layer order were [1480, 1474, 1480, 1492, 1482, 1489, 1535, 1530].

| Edits | Method | Flip | Strict LOEO | Paraphrase | Anchor PPL |
| ---: | --- | ---: | ---: | ---: | ---: |
| 8 | Base | 0/8 | 0/8 | 0/16 | 55.19 |
| 8 | Col 0 SingleBlock | 1/8 | 1/8 | 2/16 | 125.99 |
| 8 | Col 1 SequentialMultiBlock | 5/8 | 5/8 | 3/16 | 59.92 |
| 8 | Expanded all tokens | 4/8 | 4/8 | 3/16 | 58.45 |
| 8 | Prefix context only | 6/8 | 6/8 | 6/16 | 55.23 |
| 8 | Tikhonov cap only | 4/8 | 4/8 | 4/16 | 56.51 |
| 8 | Combined | 6/8 | 6/8 | 6/16 | 55.22 |
| 16 | Base | 0/16 | 0/16 | 0/32 | 55.19 |
| 16 | Col 0 SingleBlock | 3/16 | 3/16 | 2/32 | 247.37 |
| 16 | Col 1 SequentialMultiBlock | 12/16 | 11/16 | 6/32 | 104.78 |
| 16 | Expanded all tokens | 11/16 | 10/16 | 6/32 | 65.24 |
| 16 | Prefix context only | 14/16 | 14/16 | 8/32 | 55.33 |
| 16 | Tikhonov cap only | 11/16 | 10/16 | 5/32 | 56.18 |
| 16 | Combined | 14/16 | 14/16 | 7/32 | 55.34 |
| 32 | Base | 0/32 | 0/32 | 0/64 | 55.19 |
| 32 | Col 0 SingleBlock | 7/32 | 6/32 | 0/64 | 599.69 |
| 32 | Col 1 SequentialMultiBlock | 24/32 | 21/32 | 2/64 | 510.66 |
| 32 | Expanded all tokens | 23/32 | 20/32 | 4/64 | 101.50 |
| 32 | Prefix context only | 26/32 | 23/32 | 14/64 | 55.54 |
| 32 | Tikhonov cap only | 24/32 | 21/32 | 7/64 | 64.19 |
| 32 | Combined | 26/32 | 22/32 | 12/64 | 55.50 |

### Combined minus reference

Entries give percentage point differences for the first three metrics and raw PPL differences for the last. Brackets give paired 95% percentile intervals.

| Edits | Reference | Flip | Strict LOEO | Paraphrase | Anchor PPL |
| ---: | --- | ---: | ---: | ---: | ---: |
| 8 | Col 0 SingleBlock | +62.50 [+25.00, +87.81] | +62.50 [+25.00, +87.81] | +25.00 [+0.00, +43.75] | -70.77 [-98.49, -48.63] |
| 8 | Col 1 SequentialMultiBlock | +12.50 [+0.00, +37.50] | +12.50 [+0.00, +37.50] | +18.75 [-6.25, +43.75] | -4.69 [-9.13, -1.35] |
| 8 | Expanded all tokens | +25.00 [+0.00, +50.00] | +25.00 [+0.00, +50.00] | +18.75 [-6.25, +43.75] | -3.22 [-6.25, -0.53] |
| 8 | Prefix context only | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | -0.00 [-0.08, +0.09] |
| 8 | Tikhonov cap only | +25.00 [+0.00, +50.00] | +25.00 [+0.00, +50.00] | +12.50 [-12.50, +37.50] | -1.29 [-2.91, +0.08] |
| 16 | Col 0 SingleBlock | +68.75 [+43.75, +93.75] | +68.75 [+43.75, +93.75] | +15.62 [+0.00, +31.25] | -192.03 [-274.42, -131.84] |
| 16 | Col 1 SequentialMultiBlock | +12.50 [-12.50, +37.50] | +18.75 [-6.25, +43.75] | +3.12 [-12.50, +18.75] | -49.44 [-68.00, -35.60] |
| 16 | Expanded all tokens | +18.75 [-6.25, +43.75] | +25.00 [+0.00, +50.00] | +3.12 [-12.50, +18.75] | -9.90 [-14.74, -6.08] |
| 16 | Prefix context only | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | -3.12 [-9.38, +0.00] | +0.01 [-0.12, +0.14] |
| 16 | Tikhonov cap only | +18.75 [-6.25, +43.75] | +25.00 [+0.00, +50.00] | +6.25 [-9.38, +21.88] | -0.84 [-2.27, +0.41] |
| 32 | Col 0 SingleBlock | +59.38 [+40.62, +75.00] | +50.00 [+28.12, +68.75] | +18.75 [+10.94, +26.60] | -544.19 [-796.48, -363.06] |
| 32 | Col 1 SequentialMultiBlock | +6.25 [-12.50, +21.88] | +3.12 [-18.75, +21.88] | +15.62 [+6.25, +25.00] | -455.16 [-1266.01, -215.21] |
| 32 | Expanded all tokens | +9.38 [-6.25, +25.00] | +6.25 [-12.50, +25.00] | +12.50 [+1.56, +23.44] | -46.00 [-69.84, -27.41] |
| 32 | Prefix context only | +0.00 [+0.00, +0.00] | -3.12 [-9.38, +0.00] | -3.12 [-7.81, +0.00] | -0.04 [-0.20, +0.12] |
| 32 | Tikhonov cap only | +6.25 [-12.50, +21.88] | +3.12 [-18.75, +21.88] | +7.81 [-1.56, +17.19] | -8.69 [-13.17, -5.02] |

### Specialist transfer

TIES selected density 0.1. Ridge selected strength 1.0 and shrinkage matched strength 0.1. The hybrid selected density 1.0 and strength 1.0.

| Method | A | B | Mean | English PPL | Absolute gap to Base | Delta norm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base-Origin | 0.51041 | 1.19095 | 0.85068 | 69.866 | 0.000 | 0.00000 |
| Specialist-A | 0.14664 | 1.19976 | 0.67320 | 89.036 | 19.170 | 0.76437 |
| Specialist-B | 0.48594 | 0.16814 | 0.32704 | 82.197 | 12.331 | 1.10609 |
| TIES-Only | 0.15375 | 0.20407 | 0.17891 | 72.769 | 2.903 | 1.09946 |
| SoftRidgeProtection-Only | 0.13531 | 0.16696 | 0.15114 | 87.588 | 17.722 | 1.16421 |
| NormMatched-Shrinkage | 0.15095 | 0.22162 | 0.18628 | 78.785 | 8.919 | 1.12077 |
| Hybrid-TIES-Then-RidgeProtection | 0.16326 | 0.26429 | 0.21378 | 71.137 | 1.271 | 0.93649 |
| NormMatched-AtRidgeWinner | 0.15158 | 0.22040 | 0.18599 | 79.855 | 9.990 | 1.16421 |

Among the four tuned merges, SoftRidgeProtection-Only had the lowest mean byte loss. Hybrid-TIES-Then-RidgeProtection had the lowest English PPL. Hybrid-TIES-Then-RidgeProtection was closest to Base PPL.
