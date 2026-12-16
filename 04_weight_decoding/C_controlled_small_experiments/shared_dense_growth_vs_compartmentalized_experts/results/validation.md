# Validation

Each row covers 256 primitive queries, 512 compositions and 256 technical log sequences. Losses are in nats.

| Arm | Primitive accuracy | Composition accuracy | Composition KL | Combined accuracy | Background NLL | Background firing | Task firing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed | 20.70% | 14.06% | 4.470631 | 16.28% | 0.040490 | - | - |
| repacked | 17.19% | 14.26% | 4.515976 | 15.23% | 0.040480 | - | - |
| widening | 20.31% | 13.48% | 4.509274 | 15.76% | 0.039785 | - | - |
| deepening | 18.75% | 12.89% | 4.654296 | 14.84% | 0.039171 | - | - |
| cosine | 20.70% | 13.09% | 4.524500 | 15.62% | 0.039661 | 0.00% | 36.46% |
| contrastive | 21.09% | 13.28% | 4.524186 | 15.89% | 0.039984 | 0.00% | 59.24% |

Validation selected widening and contrastive.

A. Dense minus routed changed composition accuracy by +0.195 percentage points and KL by -0.014912 nats.

B. Dense minus repacked changed combined accuracy by +0.521 percentage points. The background loss ratio was 0.982810 against a 1.01 cap.

C. Contrastive minus cosine changed background firing by +0.000 percentage points. The contrastive rate was below 5%.

The JSON summary includes descriptive paired intervals. One training seed and templated inputs limit generalization.
