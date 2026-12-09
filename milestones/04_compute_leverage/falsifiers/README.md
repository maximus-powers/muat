# Milestone 4 Fast Falsifiers & By-Hand Algebra (`04_compute_leverage`)

Executed exclusively on Modal (`<0.05s` per sweep):
1. **FLOP & Memory Leverage Calculator:** Exact symbolic comparison of from-scratch pretraining ($6 N T_{\mathrm{world}}$) vs. MUAT zoo probing ($2 J M N$) + streaming rank-$K$ SVD ($O(J K N)$) + subspace decoder training + $S$-step Latent-Space Adam ($6 S B_{\mathrm{cal}} N$), verifying $>10^4\times$ FLOP advantage across `7B`, `14B`, and `32B` regimes.
2. **Off-Manifold Catastrophic Forgetting Test:** Simulates noisy few-shot gradient updates in $\mathbb{R}^N$ vs. subspace-preconditioned Latent Adam in $\mathbb{R}^k$, verifying exact $(N/k)\times$ variance reduction and zero orthogonal knowledge drift.
