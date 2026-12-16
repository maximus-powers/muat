# Confirmatory results

Fresh-token MSE on 32 teachers. Lower is better. Each regime gives equal weight to both sparsities.

| M/d | Clean | Linear | Delta orthogonal | Delta tangled | Delta gate | Delta up | Mean | Swapped |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 0.006239 | 0.008573 | 0.017678 | 0.013382 | 0.016866 | 0.014607 | 0.069807 | 0.019204 |
| 1.0 | 0.023418 | 0.017272 | 0.055035 | 0.026796 | 0.032691 | 0.029599 | 0.075756 | 0.039368 |
| 2.0 | 0.020665 | 0.029627 | 0.056406 | 0.029554 | 0.035116 | 0.031702 | 0.063105 | 0.042623 |
| 4.0 | 0.022355 | 0.032386 | 0.031313 | 0.028775 | 0.032778 | 0.030271 | 0.042395 | 0.025170 |

## AdamW from scratch and fresh background drift

| M/d | 0 steps | 4 | 16 | 64 | Clean drift | Linear drift | Selected edit |
|---|---:|---:|---:|---:|---:|---:|---|
| 0.5 | 0.130694 | 0.034429 | 0.017315 | 0.008792 | 0.006092 | 0.008158 | linear_tangled_A_16 |
| 1.0 | 0.141324 | 0.047048 | 0.024739 | 0.013671 | 0.010847 | 0.015186 | linear_tangled_B_16 |
| 2.0 | 0.141006 | 0.058013 | 0.033584 | 0.022644 | 0.015662 | 0.020735 | linear_tangled_A_32 |
| 4.0 | 0.105440 | 0.050164 | 0.035209 | 0.028070 | 0.017652 | 0.000425 | linear_tangled_C_1 |

Both drift columns use the selected retained base. The common drift ceiling applies on probes. Fresh drift can differ.

## Confirmatory contrasts

Negative differences favor clean generation. The one-sided upper limits use 10,000 paired stratified bootstrap draws and Bonferroni correction.

- A has mean -0.00949659 and upper limit -0.00834769. Supported = True.
- B has mean -0.00812087 and upper limit -0.00750269. Supported = True.
- C has mean -0.02398534 and upper limit -0.01962612. Supported = True.

Exact paired assignment p = 0.00001526.
