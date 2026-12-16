# Held-out results

Each row covers 256 primitive queries, 512 compositions and 256 technical log sequences. Losses are in nats.

| Arm | Primitive accuracy | Composition accuracy | Composition KL | Combined accuracy | Background NLL | Background firing | Task firing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed | 20.70% | 14.45% | 4.632812 | 16.54% | 0.038251 | - | - |
| repacked | 19.53% | 14.84% | 4.604333 | 16.41% | 0.039637 | - | - |
| widening | 19.92% | 15.04% | 4.578329 | 16.67% | 0.039630 | - | - |
| deepening | 19.14% | 15.23% | 4.693045 | 16.54% | 0.038376 | - | - |
| cosine | 19.92% | 15.43% | 4.575381 | 16.93% | 0.039494 | 0.00% | 38.54% |
| contrastive | 18.36% | 15.04% | 4.562463 | 16.15% | 0.039732 | 0.00% | 64.45% |

Validation selected widening and contrastive.

A. Dense minus routed changed composition accuracy by +0.000 percentage points and KL by +0.015866 nats.

B. Dense minus repacked changed combined accuracy by +0.260 percentage points. The background loss ratio was 0.999814 against a 1.01 cap.

C. Contrastive minus cosine changed background firing by +0.000 percentage points. The contrastive rate was below 5%.

The JSON summary includes descriptive paired intervals. One training seed and templated inputs limit generalization.
