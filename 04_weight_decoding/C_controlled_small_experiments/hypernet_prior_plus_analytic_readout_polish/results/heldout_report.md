# Held-out evaluation

32 equally weighted teachers. Frozen analytic arm `conditioned/disjoint/Coupled-Block-Backfit-Polish-0Grad-3`.

Paired MSE differences with one-sided 97.5% bootstrap upper bounds. A also requires median polish below 50 ms.

| Contrast | Difference | Seen | Unseen | Upper | Pass |
|---|---:|---:|---:|---:|---|
| A | -0.0319920 | -0.0093350 | -0.0546490 | -0.0273029 | True |
| B | -0.2401400 | -0.2702556 | -0.2100244 | -0.2237424 | True |

Mean logit MSE and forward KL in nats on 512 new sequences per teacher. Times are medians in ms. K_eq is the first sampled scratch budget matching or beating mean MSE. Costs exclude teacher queries and evaluation.

| Arm | MSE | KL | Modeled FLOPs | Total ms | Update ms | K_eq |
|---|---:|---:|---:|---:|---:|---:|
| Raw-Hypernet-0Step | 0.0842570 | 0.0275348 | 253952 | 0.0482 | 0.0000 | 256 |
| Mean-Response | 0.5022130 | 0.1601418 | 253952 | 0.0293 | 0.0000 | 16 |
| Shuffled-Response | 0.4161821 | 0.1333781 | 253952 | 0.0253 | 0.0000 | 16 |
| conditioned/shared/Analytic-Readout-Polish-0Grad | 0.0751547 | 0.0254471 | 980308 | 0.8573 | 0.8106 | >256 |
| conditioned/shared/Coupled-Block-Backfit-Polish-0Grad-1 | 0.0559927 | 0.0189331 | 2962768 | 2.7626 | 2.7132 | >256 |
| conditioned/shared/Coupled-Block-Backfit-Polish-0Grad-2 | 0.0524599 | 0.0177550 | 5606048 | 5.3219 | 5.2751 | >256 |
| conditioned/shared/Coupled-Block-Backfit-Polish-0Grad-3 | 0.0518017 | 0.0175622 | 8249328 | 7.8410 | 7.7913 | >256 |
| conditioned/disjoint/Analytic-Readout-Polish-0Grad | 0.0741493 | 0.0251302 | 980308 | 0.8026 | 0.7556 | >256 |
| conditioned/disjoint/Coupled-Block-Backfit-Polish-0Grad-1 | 0.0547594 | 0.0184973 | 2962768 | 2.7194 | 2.6726 | >256 |
| conditioned/disjoint/Coupled-Block-Backfit-Polish-0Grad-2 | 0.0528348 | 0.0179130 | 5606048 | 5.2821 | 5.2303 | >256 |
| conditioned/disjoint/Coupled-Block-Backfit-Polish-0Grad-3 | 0.0522650 | 0.0177252 | 8249328 | 7.8648 | 7.8163 | >256 |
| Random-Feature-Analytic-Readout/shared/Analytic-Readout-Polish-0Grad | 0.4968789 | 0.1581949 | 980308 | 0.7816 | 0.7521 | 16 |
| Random-Feature-Analytic-Readout/shared/Coupled-Block-Backfit-Polish-0Grad-1 | 0.3044469 | 0.0986160 | 2962768 | 2.6976 | 2.6656 | 64 |
| Random-Feature-Analytic-Readout/shared/Coupled-Block-Backfit-Polish-0Grad-2 | 0.2949289 | 0.0954100 | 5606048 | 5.2445 | 5.2147 | 64 |
| Random-Feature-Analytic-Readout/shared/Coupled-Block-Backfit-Polish-0Grad-3 | 0.2938464 | 0.0953022 | 8249328 | 7.8224 | 7.7905 | 64 |
| Random-Feature-Analytic-Readout/disjoint/Analytic-Readout-Polish-0Grad | 0.4983073 | 0.1594771 | 980308 | 0.7867 | 0.7557 | 16 |
| Random-Feature-Analytic-Readout/disjoint/Coupled-Block-Backfit-Polish-0Grad-1 | 0.3050862 | 0.0989698 | 2962768 | 2.6921 | 2.6629 | 64 |
| Random-Feature-Analytic-Readout/disjoint/Coupled-Block-Backfit-Polish-0Grad-2 | 0.2948724 | 0.0956802 | 5606048 | 5.2504 | 5.2251 | 64 |
| Random-Feature-Analytic-Readout/disjoint/Coupled-Block-Backfit-Polish-0Grad-3 | 0.2924050 | 0.0948173 | 8249328 | 7.7985 | 7.7706 | 64 |
| mean-nonlinear/shared/Analytic-Readout-Polish-0Grad | 0.4197969 | 0.1333099 | 1234260 | 0.8340 | 0.7537 | 16 |
| mean-nonlinear/shared/Coupled-Block-Backfit-Polish-0Grad-1 | 0.2929461 | 0.0958879 | 3216720 | 2.7416 | 2.6686 | 64 |
| mean-nonlinear/shared/Coupled-Block-Backfit-Polish-0Grad-2 | 0.2883102 | 0.0942701 | 5860000 | 5.3066 | 5.2298 | 64 |
| mean-nonlinear/shared/Coupled-Block-Backfit-Polish-0Grad-3 | 0.2878298 | 0.0942756 | 8503280 | 7.8131 | 7.7381 | 64 |
| mean-nonlinear/disjoint/Analytic-Readout-Polish-0Grad | 0.4190380 | 0.1335215 | 1234260 | 0.8207 | 0.7465 | 16 |
| mean-nonlinear/disjoint/Coupled-Block-Backfit-Polish-0Grad-1 | 0.2935905 | 0.0955297 | 3216720 | 2.7458 | 2.6718 | 64 |
| mean-nonlinear/disjoint/Coupled-Block-Backfit-Polish-0Grad-2 | 0.2858892 | 0.0930085 | 5860000 | 5.2929 | 5.2149 | 64 |
| mean-nonlinear/disjoint/Coupled-Block-Backfit-Polish-0Grad-3 | 0.2849430 | 0.0926398 | 8503280 | 7.8424 | 7.7656 | 64 |
| Functional-Replay-Polish-1Step | 0.0776140 | 0.0254238 | 1826816 | 0.6431 | 0.5945 | >256 |
| Functional-Replay-Polish-4Step | 0.0630454 | 0.0208254 | 6545408 | 1.9481 | 1.9001 | >256 |
| Functional-Replay-Polish-16Step | 0.0392750 | 0.0135021 | 25419776 | 6.9726 | 6.9250 | >256 |
| Functional-Replay-Polish-64Step | 0.0206452 | 0.0073522 | 100917248 | 26.8180 | 26.7662 | >256 |
| Scratch-AdamW-1Step | 1.5492295 | 0.5266356 | 1572864 | 0.4624 | 0.0000 | 1 |
| Scratch-AdamW-4Step | 0.8390705 | 0.2870206 | 6291456 | 1.7033 | 0.0000 | 4 |
| Scratch-AdamW-16Step | 0.3670326 | 0.1231246 | 25165824 | 6.6338 | 0.0000 | 16 |
| Scratch-AdamW-64Step | 0.1700164 | 0.0590101 | 100663296 | 26.3578 | 0.0000 | 64 |
| Scratch-AdamW-256Step | 0.0827429 | 0.0290985 | 402653184 | 104.7778 | 0.0000 | 256 |

## Pareto frontiers

Ordered by increasing cost, including controls. Scratch times include initialization and all steps in the total column.

- flops_kl `Raw-Hypernet-0Step`, `conditioned/disjoint/Analytic-Readout-Polish-0Grad`, `conditioned/disjoint/Coupled-Block-Backfit-Polish-0Grad-1`, `conditioned/shared/Coupled-Block-Backfit-Polish-0Grad-2`, `conditioned/shared/Coupled-Block-Backfit-Polish-0Grad-3`, `Functional-Replay-Polish-16Step`, `Functional-Replay-Polish-64Step`
- flops_mse `Raw-Hypernet-0Step`, `conditioned/disjoint/Analytic-Readout-Polish-0Grad`, `conditioned/disjoint/Coupled-Block-Backfit-Polish-0Grad-1`, `conditioned/shared/Coupled-Block-Backfit-Polish-0Grad-2`, `conditioned/shared/Coupled-Block-Backfit-Polish-0Grad-3`, `Functional-Replay-Polish-16Step`, `Functional-Replay-Polish-64Step`
- ms_kl `Shuffled-Response`, `Raw-Hypernet-0Step`, `Functional-Replay-Polish-1Step`, `conditioned/disjoint/Analytic-Readout-Polish-0Grad`, `Functional-Replay-Polish-4Step`, `conditioned/disjoint/Coupled-Block-Backfit-Polish-0Grad-1`, `conditioned/disjoint/Coupled-Block-Backfit-Polish-0Grad-2`, `conditioned/shared/Coupled-Block-Backfit-Polish-0Grad-2`, `Functional-Replay-Polish-16Step`, `Functional-Replay-Polish-64Step`
- ms_mse `Shuffled-Response`, `Raw-Hypernet-0Step`, `Functional-Replay-Polish-1Step`, `conditioned/disjoint/Analytic-Readout-Polish-0Grad`, `Functional-Replay-Polish-4Step`, `conditioned/disjoint/Coupled-Block-Backfit-Polish-0Grad-1`, `conditioned/disjoint/Coupled-Block-Backfit-Polish-0Grad-2`, `conditioned/shared/Coupled-Block-Backfit-Polish-0Grad-2`, `Functional-Replay-Polish-16Step`, `Functional-Replay-Polish-64Step`
