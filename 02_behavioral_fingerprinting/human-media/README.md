# Can a fingerprint survive a reordered output head?

Model-J checkpoints predict different subsets of CIFAR-100 classes. A concept fingerprint summarizes confidence and agreement across several images of each class, even when output coordinates have been permuted.

---

### Evidence

On the fresh checkpoint split, the FP32 fingerprints achieved cross-architecture membership ROC-AUC of 0.9311 and 0.9099 in the two directions. The effect varied with precision. The original report includes the weight comparators, paired intervals and failures.

[ProbeX report](../D_reproduced_medium_experiments/probex/README.md) · [Figures](visualizations/README.md)
