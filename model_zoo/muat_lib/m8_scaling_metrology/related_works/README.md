# M8 · Scaling Laws, Compute-Optimal Metrology & Width Transfer (`m8_scaling_metrology`) — Co-Located Related Works

## [Kaplan Neural Scaling Laws](2020_Kaplan_Scaling_Laws_for_Neural_Language_Models.pdf)
- **Title:** *Scaling Laws for Neural Language Models*
- **Authors & Venue:** Jared Kaplan et al. (arXiv 2020) · arXiv: `2001.08361` · `2.378 MiB`
- **2-Sentence Takeaway:** Kaplan et al. demonstrate that cross-entropy test loss of autoregressive Transformers follows smooth power laws over several orders of magnitude in non-embedding parameter count $N$, dataset size $D$, and compute $C$ whenever the other two factors are not bottlenecks. Small-scale power-law exponents reliably forecast large-scale regime behavior and irreducible floors.
- **How It Connects to MUAT:** Anchors `m8_scaling_metrology` and `SCALING_LAW_MEASUREMENT_CONTRACT.md`, motivating our log-log forward-KL / excess-Brier decomposition across subject baseline capacity ($N_{\mathrm{subject}}$), probe query budget ($m, R$), target edit excess KL, and protected drift up `S1-R -> S6 (<= 10M)`.

## [Chinchilla Compute-Optimal Scaling](2022_Hoffmann_Chinchilla_Training_Compute_Optimal_LLMs.pdf)
- **Title:** *Training Compute-Optimal Large Language Models*
- **Authors & Venue:** Jordan Hoffmann et al. (NeurIPS 2022) · arXiv: `2203.15556` · `5.726 MiB`
- **2-Sentence Takeaway:** Chinchilla fits parametric isoFLOP and joint loss surfaces $L(N, D) = E + A N^{-\alpha} + B D^{-\beta}$, showing that prior LLMs were severely under-trained and that parameters $N$ and training tokens $D$ should scale in roughly equal proportion under a fixed compute budget. Accounting for full cosine-schedule horizon and total token exposure is essential to avoid biased scaling-exponent estimates.
- **How It Connects to MUAT:** Directly informs both our `S1-R` equal-exposure teacher controls (`A0..A9` decoupling family count from total token exposure `15.28M` vs. `30.55M`) and `m8_scaling_metrology`'s all-in iso-cost amortization crossover $T^*$ (charging offline teacher calibration + per-edit solver FLOPs/GPU-ms/USD).

## [muP (Maximal Update Parametrization)](2022_Yang_Tensor_Programs_V_muP_Zero_Shot_Width_Transfer.pdf)
- **Title:** *Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer*
- **Authors & Venue:** Greg Yang et al. (arXiv 2022) · arXiv: `2203.03466` · `3.048 MiB`
- **2-Sentence Takeaway:** Tensor Programs V ($\mu$P) derives the unique width-scaling parameterization of initialization variances, layer multipliers, and learning rates under which feature learning remains nontrivial in the infinite-width limit and optimal hyperparameters transfer zero-shot from small proxies to massive models. Unscaled standard parameterizations silently distort effective update magnitudes across widths.
- **How It Connects to MUAT:** Directly inspires Astra's 2x width-clone ridge falsifier (`ap-N9pvvJmNJUSTe9vSCV5vfD`), `Suite W6`, and Wave-5 Theorem `#64` (`WidthInvariantSpectralDampingStmt`), proving that fixed ridge $\lambda_0$ drifts under width cloning whereas scaling feature damping as $k\lambda_0$ (with fixed bias ridge $\lambda_b$) preserves the exact logit-shift operator across widths.
