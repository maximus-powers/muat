# Stage 1 validation

Teachers = 16. Locked A policy = LogDet-Leverage-Diversified.

Canonical MSE at 128 probes, equally weighted over normal and boundary inputs.

| Policy | Gauge | Uncanonicalized | Balanced | Behavioral |
| --- | --- | ---: | ---: | ---: |
| Random-Dense | identity | 1.6859926e-06 | 1.6859926e-06 | 1.6859926e-06 |
| Random-Dense | compact | 1.6859926e-06 | 1.6859926e-06 | 1.6859926e-06 |
| Random-Dense | quarter | 0.026262763 | 8.3990768e-07 | 8.3990768e-07 |
| Random-Dense | four | 0.023450499 | 6.9766206e-06 | 6.9766206e-06 |
| Random-Dense | combined | 0.0117171 | 2.3438072e-06 | 2.3438072e-06 |
| Variance-Greedy-Active | identity | 5.6856817e-07 | 5.6856817e-07 | 5.6856817e-07 |
| Variance-Greedy-Active | compact | 5.6856817e-07 | 5.6856817e-07 | 5.6856817e-07 |
| Variance-Greedy-Active | quarter | 0.024340338 | 3.3438798e-07 | 3.3438798e-07 |
| Variance-Greedy-Active | four | 0.02052705 | 2.5821172e-06 | 2.5821172e-06 |
| Variance-Greedy-Active | combined | 0.011265839 | 9.725675e-07 | 9.725675e-07 |
| LogDet-Leverage-Diversified | identity | 2.3923157e-07 | 2.3923157e-07 | 2.3923157e-07 |
| LogDet-Leverage-Diversified | compact | 2.3923157e-07 | 2.3923157e-07 | 2.3923157e-07 |
| LogDet-Leverage-Diversified | quarter | 0.015830234 | 1.6614756e-07 | 1.6614756e-07 |
| LogDet-Leverage-Diversified | four | 0.012750623 | 2.859572e-07 | 2.859572e-07 |
| LogDet-Leverage-Diversified | combined | 0.0071893814 | 2.2780464e-07 | 2.2780464e-07 |
| Boundary-Curvature-Plus-LogDet | identity | 1.2309886e-06 | 1.2309886e-06 | 1.2309886e-06 |
| Boundary-Curvature-Plus-LogDet | compact | 1.2309886e-06 | 1.2309886e-06 | 1.2309886e-06 |
| Boundary-Curvature-Plus-LogDet | quarter | 0.032049608 | 7.8167244e-07 | 7.8167244e-07 |
| Boundary-Curvature-Plus-LogDet | four | 0.02601719 | 3.4326141e-06 | 3.4326141e-06 |
| Boundary-Curvature-Plus-LogDet | combined | 0.014961609 | 1.4282822e-06 | 1.4282822e-06 |

Paired differences in order are A vs random, A vs greedy and B vs uncanonicalized.
Negative favors the proposed method.

```json
{
  "mean": [
    -2.116002545643716e-06,
    -7.447628575613901e-07,
    -0.014960180583299483
  ]
}
```

The accompanying summary gives all budgets, forward KL, observed-function losses, drift and identification errors.
