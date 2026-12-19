# Development measurements

All comparisons use paired hardware. Each stack holds the full set of
weights. Prefill processes 128 tokens and decode advances one token.
Costs use seconds of GPU time per million tokens at the listed rate.
The p95 is the largest of eleven warm samples. GB read is the modeled
weight traffic per token. GiB is the sum of allocator peaks.

## 8 x L4

| Model | Phase | Tokens/s | p50 ms | p95 ms | Peak GiB | GB read | USD/1M |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 7B | prefill | 1448.15 | 88.39 | 88.57 | 13.37 | 0.107 | 1.14 |
| 7B | decode | 14.74 | 67.86 | 73.44 | 13.27 | 13.724 | 111.84 |
| 14B | prefill | 821.36 | 155.84 | 157.65 | 26.46 | 0.216 | 2.01 |
| 14B | decode | 8.19 | 122.14 | 122.26 | 26.34 | 27.665 | 201.29 |
| 32B | prefill | 373.33 | 342.86 | 350.52 | 59.98 | 0.497 | 4.41 |
| 32B | decode | 3.78 | 264.41 | 270.27 | 59.82 | 63.621 | 435.74 |
| 70B | prefill | 184.20 | 694.91 | 699.88 | 130.80 | 1.090 | 8.95 |
| 70B | decode | 1.78 | 560.64 | 564.74 | 130.61 | 139.455 | 923.94 |
| ultra | prefill | 618.74 | 206.87 | 212.19 | 130.73 | 0.399 | 2.66 |
| ultra | decode | 5.71 | 174.99 | 185.83 | 130.63 | 27.175 | 288.38 |
| peer | prefill | 142.73 | 896.78 | 907.17 | 136.02 | 0.431 | 11.55 |
| peer | decode | 5.77 | 173.33 | 184.36 | 130.63 | 27.213 | 285.64 |
| unfolded | prefill | 139.77 | 915.80 | 916.74 | 138.24 | 0.449 | 11.79 |
| unfolded | decode | 6.30 | 158.61 | 170.63 | 132.81 | 29.525 | 261.40 |

Ultra-Circuit used 265 real slots across the stack on the decode step
(13.705B active parameters). Its decode cost was 1.43 times
dense 14B cost. Dense 70B cost was 3.20 times Ultra-Circuit cost.

## 4 x L40S

| Model | Phase | Tokens/s | p50 ms | p95 ms | Peak GiB | GB read | USD/1M |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 7B | prefill | 3741.87 | 34.21 | 34.44 | 13.25 | 0.107 | 0.59 |
| 7B | decode | 39.54 | 25.29 | 25.43 | 13.21 | 13.724 | 55.94 |
| 14B | prefill | 2156.89 | 59.34 | 59.43 | 26.32 | 0.216 | 1.03 |
| 14B | decode | 21.96 | 45.55 | 45.62 | 26.26 | 27.665 | 100.75 |
| 32B | prefill | 995.51 | 128.58 | 128.74 | 59.82 | 0.497 | 2.22 |
| 32B | decode | 9.95 | 100.47 | 100.52 | 59.74 | 63.621 | 222.25 |
| 70B | prefill | 492.67 | 259.81 | 260.14 | 130.61 | 1.090 | 4.49 |
| 70B | decode | 4.83 | 207.07 | 207.24 | 130.51 | 139.455 | 458.03 |
| ultra | prefill | 1379.33 | 92.80 | 93.27 | 130.61 | 0.398 | 1.60 |
| ultra | decode | 14.20 | 70.44 | 71.58 | 130.56 | 27.179 | 155.81 |
| peer | prefill | 387.85 | 330.03 | 330.41 | 133.26 | 0.431 | 5.70 |
| peer | decode | 14.67 | 68.19 | 68.36 | 130.56 | 27.213 | 150.83 |
| unfolded | prefill | 377.02 | 339.51 | 339.71 | 135.46 | 0.449 | 5.87 |
| unfolded | decode | 16.62 | 60.16 | 60.46 | 132.75 | 29.525 | 133.08 |

Ultra-Circuit used 271 real slots across the stack on the decode step
(13.707B active parameters). Its decode cost was 1.55 times
dense 14B cost. Dense 70B cost was 2.94 times Ultra-Circuit cost.

## 2 x A100-80GB

| Model | Phase | Tokens/s | p50 ms | p95 ms | Peak GiB | GB read | USD/1M |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 7B | prefill | 4196.06 | 30.50 | 30.66 | 13.20 | 0.107 | 0.36 |
| 7B | decode | 47.60 | 21.01 | 21.13 | 13.17 | 13.724 | 31.39 |
| 14B | prefill | 3083.53 | 41.51 | 41.56 | 26.26 | 0.216 | 0.48 |
| 14B | decode | 34.15 | 29.28 | 29.35 | 26.23 | 27.665 | 43.75 |
| 32B | prefill | 1632.89 | 78.39 | 78.63 | 59.74 | 0.497 | 0.91 |
| 32B | decode | 17.19 | 58.17 | 59.53 | 59.70 | 63.621 | 86.91 |
| 70B | prefill | 798.26 | 160.35 | 160.97 | 130.51 | 1.090 | 1.87 |
| 70B | decode | 9.14 | 109.43 | 110.02 | 130.46 | 139.455 | 163.48 |
| ultra | prefill | 1165.13 | 109.86 | 123.61 | 130.55 | 0.396 | 1.28 |
| ultra | decode | 11.97 | 83.56 | 84.63 | 130.53 | 27.181 | 124.84 |
| peer | prefill | 633.13 | 202.17 | 203.12 | 131.88 | 0.431 | 2.36 |
| peer | decode | 12.36 | 80.88 | 81.09 | 130.53 | 27.213 | 120.84 |
| unfolded | prefill | 602.76 | 212.36 | 212.59 | 134.07 | 0.449 | 2.48 |
| unfolded | decode | 14.69 | 68.09 | 78.93 | 132.72 | 29.525 | 101.73 |

Ultra-Circuit used 274 real slots across the stack on the decode step
(13.708B active parameters). Its decode cost was 2.85 times
dense 14B cost. Dense 70B cost was 1.31 times Ultra-Circuit cost.

## Single layer

Median latency ratios across all nonzero-k cells. A ratio above one
favors the denominator. PEER runs eagerly, so its graph comparison
also includes the effect of eliminating host launches.

| GPU | PEER / eager | PEER / compiled | PEER / graph | Linear / product at 4096 | At 16384 | At 65536 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| L4 | 0.974 | 0.789 | 10.823 | 0.432 | 0.716 | 1.770 |
| L40S | 0.960 | 0.680 | 5.336 | 0.457 | 0.917 | 1.675 |
| A100-80GB | 0.968 | 0.733 | 3.418 | 0.668 | 1.412 | 2.959 |

## Live vLLM generation

One GPU and an eight-token completion. Costs include prompt processing.

| GPU | Mode | Tokens/s | p50 ms | p95 ms | Peak GiB | USD/1M | Graphs | Reference match |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| L4 | graph | 387.81 | 20.63 | 22.96 | 7.75 | 0.53 | 3 | no |
| L4 | eager | 160.18 | 49.94 | 51.92 | 7.74 | 1.29 | 0 | no |
| L40S | graph | 707.69 | 11.30 | 12.63 | 15.57 | 0.78 | 3 | yes |
| L40S | eager | 341.29 | 23.44 | 25.10 | 15.56 | 1.62 | 0 | yes |
| A100-80GB | graph | 738.66 | 10.83 | 11.11 | 27.76 | 1.01 | 3 | yes |
| A100-80GB | eager | 298.03 | 26.84 | 27.77 | 27.75 | 2.51 | 0 | yes |

On L4, BF16 greedy generation first differed at token 4. The reference
emitted 158 and vLLM emitted 70 in both eager and graph execution.

## Full-stack numerical controls

Maximum absolute BF16 logit difference against Ultra-Circuit and the
greedy output indices at the end of prefill and decode. The largest
difference was 0.05078125 for PEER prefill on L40S.

| GPU | Method | Prefill error | Decode error | First ID | Next ID |
| --- | --- | ---: | ---: | ---: | ---: |
| L4 | ultra | 0.0000000 | 0.0000000 | 29702 | 29702 |
| L4 | peer | 0.0000000 | 0.0000000 | 29702 | 29702 |
| L4 | unfolded | 0.0341797 | 0.0312500 | 29702 | 29702 |
| L40S | ultra | 0.0000000 | 0.0000000 | 23192 | 25950 |
| L40S | peer | 0.0507812 | 0.0468750 | 23192 | 25950 |
| L40S | unfolded | 0.0078125 | 0.0078125 | 23192 | 25950 |
| A100-80GB | ultra | 0.0000000 | 0.0000000 | 15624 | 18832 |
| A100-80GB | peer | 0.0507812 | 0.0449219 | 15624 | 18832 |
| A100-80GB | unfolded | 0.0449219 | 0.0480042 | 15624 | 18832 |
