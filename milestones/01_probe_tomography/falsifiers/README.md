# Milestone 1 Fast Falsifiers & By-Hand Algebra (`01_probe_tomography`)

Executed exclusively on Modal (`<0.05s` per sweep):
1. **1st-Order Symmetry Blindspot Algebra:** Exact SymPy proof that $\mathrm{Cov}(\sigma(w^\top x + b), x_i) \equiv 0$ on reflection-symmetric predicates (`palindrome`, `has_majority`, `XOR`), while poised degree-$\ge 2$ probe projections achieve full rank $k$.
2. **Randomized Rank & Frame-Constant Falsifier:** Tests candidate probe bounds $M(k)$ across random $k$-dimensional ReLU/GELU/Attention manifolds of varying width ($|\Theta| \in [50, 50000]$) to verify empirically and algebraically that the frame constant $\gamma_M$ is invariant to $|\Theta|$.
