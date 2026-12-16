# Validation results

Fresh-token MSE on 16 teachers. Lower is better. Each regime gives equal weight to both sparsities.

| M/d | Clean | Linear | Delta orthogonal | Delta tangled | Delta gate | Delta up | Mean | Swapped |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 0.005375 | 0.007356 | 0.018214 | 0.011948 | 0.014885 | 0.012931 | 0.067203 | 0.014589 |
| 1.0 | 0.017209 | 0.017651 | 0.051276 | 0.025845 | 0.029114 | 0.026977 | 0.083412 | 0.036699 |
| 2.0 | 0.019354 | 0.032276 | 0.055795 | 0.032374 | 0.034848 | 0.033085 | 0.076092 | 0.025892 |
| 4.0 | 0.020817 | 0.030339 | 0.030118 | 0.028011 | 0.032409 | 0.029806 | 0.042863 | 0.024156 |

## AdamW from scratch and fresh background drift

| M/d | 0 steps | 4 | 16 | 64 | Clean drift | Linear drift | Selected edit |
|---|---:|---:|---:|---:|---:|---:|---|
| 0.5 | 0.126139 | 0.031979 | 0.016270 | 0.008222 | 0.006126 | 0.006601 | linear_tangled_A_16 |
| 1.0 | 0.151728 | 0.051172 | 0.026952 | 0.014588 | 0.010344 | 0.016408 | linear_tangled_B_16 |
| 2.0 | 0.156693 | 0.063550 | 0.036533 | 0.024780 | 0.016514 | 0.024040 | linear_tangled_A_32 |
| 4.0 | 0.105579 | 0.048908 | 0.033715 | 0.026220 | 0.019223 | 0.000446 | linear_tangled_C_1 |

Both drift columns use the selected retained base. The common drift ceiling applies on probes. Fresh drift can differ.

Exact within-pair assignment p = 0.00390625 for task MSE.

These teachers selected the checkpoint and linear comparator. All comparisons are descriptive. Stage 2 remains sealed.
