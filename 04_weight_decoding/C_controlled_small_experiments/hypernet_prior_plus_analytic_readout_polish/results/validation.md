# Development validation

16 equally weighted teachers. Frozen analytic arm `conditioned/disjoint/Coupled-Block-Backfit-Polish-0Grad-3`.

Stage 2 remains sealed. Validation selected the lowest mean MSE among conditioned analytic arms under 50 ms. The same teachers supply the estimates below. They do not independently confirm that choice.

Mean logit MSE and forward KL in nats on 512 new sequences per teacher. Times are medians in ms. K_eq is the first sampled scratch budget matching or beating mean MSE. Costs exclude teacher queries and evaluation.

| Arm | MSE | KL | Modeled FLOPs | Total ms | Update ms | K_eq |
|---|---:|---:|---:|---:|---:|---:|
| Raw-Hypernet-0Step | 0.0326268 | 0.0113694 | 253952 | 0.0521 | 0.0000 | >256 |
| Mean-Response | 0.4993291 | 0.1613168 | 253952 | 0.0351 | 0.0000 | 16 |
| Shuffled-Response | 0.4466021 | 0.1447257 | 253952 | 0.0325 | 0.0000 | 16 |
| conditioned/shared/Analytic-Readout-Polish-0Grad | 0.0314470 | 0.0110294 | 980308 | 0.9490 | 0.8930 | >256 |
| conditioned/shared/Coupled-Block-Backfit-Polish-0Grad-1 | 0.0246717 | 0.0086025 | 2962768 | 2.9139 | 2.8635 | >256 |
| conditioned/shared/Coupled-Block-Backfit-Polish-0Grad-2 | 0.0240181 | 0.0084232 | 5606048 | 5.5084 | 5.4593 | >256 |
| conditioned/shared/Coupled-Block-Backfit-Polish-0Grad-3 | 0.0238887 | 0.0083819 | 8249328 | 8.2268 | 8.1752 | >256 |
| conditioned/disjoint/Analytic-Readout-Polish-0Grad | 0.0309062 | 0.0107830 | 980308 | 0.8454 | 0.7910 | >256 |
| conditioned/disjoint/Coupled-Block-Backfit-Polish-0Grad-1 | 0.0247840 | 0.0085818 | 2962768 | 2.8401 | 2.7794 | >256 |
| conditioned/disjoint/Coupled-Block-Backfit-Polish-0Grad-2 | 0.0237494 | 0.0082374 | 5606048 | 5.5869 | 5.5294 | >256 |
| conditioned/disjoint/Coupled-Block-Backfit-Polish-0Grad-3 | 0.0236642 | 0.0082077 | 8249328 | 8.1221 | 8.0700 | >256 |
| Random-Feature-Analytic-Readout/shared/Analytic-Readout-Polish-0Grad | 0.4946765 | 0.1602751 | 980308 | 0.8256 | 0.7899 | 16 |
| Random-Feature-Analytic-Readout/shared/Coupled-Block-Backfit-Polish-0Grad-1 | 0.3087151 | 0.1005224 | 2962768 | 2.8214 | 2.7857 | 64 |
| Random-Feature-Analytic-Readout/shared/Coupled-Block-Backfit-Polish-0Grad-2 | 0.2985060 | 0.0974603 | 5606048 | 5.4556 | 5.4159 | 64 |
| Random-Feature-Analytic-Readout/shared/Coupled-Block-Backfit-Polish-0Grad-3 | 0.2969455 | 0.0969346 | 8249328 | 8.2377 | 8.1984 | 64 |
| Random-Feature-Analytic-Readout/disjoint/Analytic-Readout-Polish-0Grad | 0.4958874 | 0.1610851 | 980308 | 0.8195 | 0.7822 | 16 |
| Random-Feature-Analytic-Readout/disjoint/Coupled-Block-Backfit-Polish-0Grad-1 | 0.3103989 | 0.1006002 | 2962768 | 2.8506 | 2.8092 | 64 |
| Random-Feature-Analytic-Readout/disjoint/Coupled-Block-Backfit-Polish-0Grad-2 | 0.3021171 | 0.0976415 | 5606048 | 5.4843 | 5.4550 | 64 |
| Random-Feature-Analytic-Readout/disjoint/Coupled-Block-Backfit-Polish-0Grad-3 | 0.3005521 | 0.0972118 | 8249328 | 8.0460 | 8.0112 | 64 |
| mean-nonlinear/shared/Analytic-Readout-Polish-0Grad | 0.4219421 | 0.1366299 | 1234260 | 0.8767 | 0.7787 | 16 |
| mean-nonlinear/shared/Coupled-Block-Backfit-Polish-0Grad-1 | 0.3008609 | 0.0992116 | 3216720 | 2.8306 | 2.7407 | 64 |
| mean-nonlinear/shared/Coupled-Block-Backfit-Polish-0Grad-2 | 0.2905046 | 0.0956612 | 5860000 | 5.5257 | 5.4310 | 64 |
| mean-nonlinear/shared/Coupled-Block-Backfit-Polish-0Grad-3 | 0.2913744 | 0.0959896 | 8503280 | 8.1186 | 8.0190 | 64 |
| mean-nonlinear/disjoint/Analytic-Readout-Polish-0Grad | 0.4232248 | 0.1375446 | 1234260 | 0.8813 | 0.7902 | 16 |
| mean-nonlinear/disjoint/Coupled-Block-Backfit-Polish-0Grad-1 | 0.2992674 | 0.0975151 | 3216720 | 2.8603 | 2.7740 | 64 |
| mean-nonlinear/disjoint/Coupled-Block-Backfit-Polish-0Grad-2 | 0.2939680 | 0.0950959 | 5860000 | 5.5696 | 5.4772 | 64 |
| mean-nonlinear/disjoint/Coupled-Block-Backfit-Polish-0Grad-3 | 0.2932869 | 0.0948769 | 8503280 | 8.1626 | 8.0790 | 64 |
| Functional-Replay-Polish-1Step | 0.0281058 | 0.0098529 | 1826816 | 0.7524 | 0.6954 | >256 |
| Functional-Replay-Polish-4Step | 0.0209157 | 0.0073848 | 6545408 | 2.3709 | 2.3198 | >256 |
| Functional-Replay-Polish-16Step | 0.0164448 | 0.0058240 | 25419776 | 8.3743 | 8.3179 | >256 |
| Functional-Replay-Polish-64Step | 0.0149349 | 0.0052911 | 100917248 | 32.0690 | 32.0166 | >256 |
| Scratch-AdamW-1Step | 1.4683932 | 0.5146247 | 1572864 | 0.5596 | 0.0000 | 1 |
| Scratch-AdamW-4Step | 0.8175400 | 0.2859943 | 6291456 | 2.0161 | 0.0000 | 4 |
| Scratch-AdamW-16Step | 0.3731668 | 0.1256358 | 25165824 | 7.8579 | 0.0000 | 16 |
| Scratch-AdamW-64Step | 0.1761961 | 0.0608749 | 100663296 | 31.4325 | 0.0000 | 64 |
| Scratch-AdamW-256Step | 0.0809633 | 0.0282602 | 402653184 | 124.5286 | 0.0000 | 256 |

## Pareto frontiers

Ordered by increasing cost, including controls. Scratch times include initialization and all steps in the total column.

- flops_kl `Raw-Hypernet-0Step`, `conditioned/disjoint/Analytic-Readout-Polish-0Grad`, `Functional-Replay-Polish-1Step`, `conditioned/disjoint/Coupled-Block-Backfit-Polish-0Grad-1`, `conditioned/disjoint/Coupled-Block-Backfit-Polish-0Grad-2`, `Functional-Replay-Polish-4Step`, `Functional-Replay-Polish-16Step`, `Functional-Replay-Polish-64Step`
- flops_mse `Raw-Hypernet-0Step`, `conditioned/disjoint/Analytic-Readout-Polish-0Grad`, `Functional-Replay-Polish-1Step`, `conditioned/shared/Coupled-Block-Backfit-Polish-0Grad-1`, `conditioned/disjoint/Coupled-Block-Backfit-Polish-0Grad-2`, `Functional-Replay-Polish-4Step`, `Functional-Replay-Polish-16Step`, `Functional-Replay-Polish-64Step`
- ms_kl `Shuffled-Response`, `Raw-Hypernet-0Step`, `Functional-Replay-Polish-1Step`, `Functional-Replay-Polish-4Step`, `Functional-Replay-Polish-16Step`, `Functional-Replay-Polish-64Step`
- ms_mse `Shuffled-Response`, `Raw-Hypernet-0Step`, `Functional-Replay-Polish-1Step`, `Functional-Replay-Polish-4Step`, `Functional-Replay-Polish-16Step`, `Functional-Replay-Polish-64Step`
