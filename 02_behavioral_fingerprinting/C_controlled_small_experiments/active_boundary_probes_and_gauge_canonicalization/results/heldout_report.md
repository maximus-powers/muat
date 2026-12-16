# Stage 2 paired evaluation

Teachers = 32. Locked A policy = LogDet-Leverage-Diversified.

Canonical MSE at 128 probes, equally weighted over normal and boundary inputs.

| Policy | Gauge | Uncanonicalized | Balanced | Behavioral |
| --- | --- | ---: | ---: | ---: |
| Random-Dense | identity | 1.6668212e-06 | 1.6668212e-06 | 1.6668212e-06 |
| Random-Dense | compact | 1.6668212e-06 | 1.6668212e-06 | 1.6668212e-06 |
| Random-Dense | quarter | 0.023925916 | 8.2570666e-07 | 8.2570666e-07 |
| Random-Dense | four | 0.021803819 | 7.1388164e-06 | 7.1388164e-06 |
| Random-Dense | combined | 0.010770387 | 2.6703616e-06 | 2.6703616e-06 |
| Variance-Greedy-Active | identity | 5.7676938e-07 | 5.7676938e-07 | 5.7676938e-07 |
| Variance-Greedy-Active | compact | 5.7676938e-07 | 5.7676938e-07 | 5.7676938e-07 |
| Variance-Greedy-Active | quarter | 0.025308553 | 3.2928707e-07 | 3.2928707e-07 |
| Variance-Greedy-Active | four | 0.022819668 | 3.1502082e-06 | 3.1502082e-06 |
| Variance-Greedy-Active | combined | 0.012198952 | 8.0318517e-07 | 8.0318517e-07 |
| LogDet-Leverage-Diversified | identity | 2.4432102e-07 | 2.4432102e-07 | 2.4432102e-07 |
| LogDet-Leverage-Diversified | compact | 2.4432102e-07 | 2.4432102e-07 | 2.4432102e-07 |
| LogDet-Leverage-Diversified | quarter | 0.016207688 | 1.7215392e-07 | 1.7215392e-07 |
| LogDet-Leverage-Diversified | four | 0.01279215 | 3.0008525e-07 | 3.0008525e-07 |
| LogDet-Leverage-Diversified | combined | 0.008034099 | 2.3220016e-07 | 2.3220016e-07 |
| Boundary-Curvature-Plus-LogDet | identity | 1.2910773e-06 | 1.2910773e-06 | 1.2910773e-06 |
| Boundary-Curvature-Plus-LogDet | compact | 1.2910773e-06 | 1.2910773e-06 | 1.2910773e-06 |
| Boundary-Curvature-Plus-LogDet | quarter | 0.031225943 | 8.3398423e-07 | 8.3398423e-07 |
| Boundary-Curvature-Plus-LogDet | four | 0.026350275 | 3.6593492e-06 | 3.6593492e-06 |
| Boundary-Curvature-Plus-LogDet | combined | 0.016172569 | 1.6062168e-06 | 1.6062168e-06 |

Paired differences in order are A vs random, A vs greedy and B vs uncanonicalized.
Negative favors the proposed method.

```json
{
  "A_met": true,
  "B_met": true,
  "mean": [
    -2.4381614372254776e-06,
    -5.709850115900173e-07,
    -0.016170962947702084
  ],
  "upper": [
    -1.9684867080414563e-06,
    -4.45820913261773e-07,
    -0.014327485746148005
  ]
}
```

The accompanying summary gives all budgets, forward KL, observed-function losses, drift and identification errors.
