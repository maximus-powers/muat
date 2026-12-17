# Joint Codes, Moving Matrices, and Rate-Distortion on Grassmannians

Companion paper draft spun out from [`../behavioral-fingerprint-v1/`](../behavioral-fingerprint-v1/), connecting multi-block subspace compression to [`02_behavioral_fingerprinting`](../../02_behavioral_fingerprinting/) and [`03_weight_decoding`](../../03_weight_decoding/).

## Included proofs and outlined empirical sections

- **Section 2 & Appendix B:** Exact inner width $k$ of continuous matrix factorizations $U(y)V(y) \approx B(y)$ and first affine ReLU layers across changes of rank ($s \le k \le \min(n, s + \dim Y)$).
- **Section 3 & Appendix A:** Basis-panel $1/N$ Gram certification and worst-case coordinate additivity across moving multi-block subspaces.
- **Section 4:** Mean-error decay under decoder or weight sensitivity $L$, showing joint pooling across $b$ blocks improves the decay exponent from $t+1$ to $bt+1$ with normalized asymptotic exponent $R - s$.
- **Section 5:** Finite $B$-bit Grassmannian codebook selection under $\xi$-bounded feature jumps, achieving asymptotic rate $\min\{\beta, R - s\}$.
- **Section 1.5 (Domain outline):** Multi-head attention subspace pooling and quantized adapter codebook experiments.
