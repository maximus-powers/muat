# Milestone 3 Fast Falsifiers & By-Hand Algebra (`03_additive_superposition`)

Executed exclusively on Modal (`<0.05s` per sweep):
1. **By-Hand 4-Neuron Superposition Formula:** Derives exact closed-form weights $W(z_1, z_2) \in \mathbb{R}^{4 \times d_{\mathrm{in}}}$ baking two nonlinear symmetric predicates into a single unchanged 4-neuron hidden layer (zero width growth, zero LoRA), quantifying the exact quadratic compensation term $z_1 z_2 \Gamma$ missed by linear Task Arithmetic.
2. **Park–Choe–Veitch Covariance Whitening Check:** Demonstrates off-target bleed under unwhitened Euclidean mean-difference vectors on correlated multi-skill zoos vs. zero bleed under $\Sigma^{-1}$-whitened coordinates.
