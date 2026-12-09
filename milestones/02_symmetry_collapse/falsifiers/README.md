# Milestone 2 Fast Falsifiers & By-Hand Algebra (`02_symmetry_collapse`)

Executed exclusively on Modal (`<0.05s` per sweep):
1. **Dym–Lawrence–Siegel $d=2, p=2$ Loop Test:** Tracks a closed loop $(u(\theta), v(\theta)) = ((\cos\theta, \sin\theta), (-\cos\theta, -\sin\theta))$ as $\theta$ winds $0 \to \pi$ (which swaps $(u,v) \leftrightarrow (v,u)$!) to demonstrate the exact topological discontinuity of any global input-side canonicalizer on $(\mathbb{R}^2)^2$, while verifying MUAT's invariant probe signature + contractible output lifting remains $C^\infty$ smooth!
2. **Transformer Product-Symmetry Check:** Verifies exact 0-drift invariance under simultaneous residual orthogonal basis transform + multi-head permutation + FFN slot permutation.
