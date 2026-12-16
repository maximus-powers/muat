# What should determine the next block?

Two generators can emit weights in the same order. One predicts the next tensor from earlier tensors. The other runs the partial receiver, measures its errors and chooses a correction. Which part of the second computation helps on inputs outside the panel?

The [small-scale evidence report](../../docs/muat_small_scale_evidence_report.md) gives a reason to ask. A four-behavior representation passed its transfer criteria, yet a subsequent ridge editor passed only 4 of 288 development cases. A useful target representation and a working model require separate tests. The [original literature notes](../../docs/literature_weight_space_activation_steering_notes.md) motivate shuffled signatures, retrieval and unconditional task vectors as controls.

## 1. When does a residual step improve the approximation?

[Jones (1992)](https://doi.org/10.1214/aos/1176348546) studies greedy approximation in a Hilbert space. For a target in the closed convex hull of a bounded dictionary, a suitable relaxed greedy choice gives $O(1/K)$ **squared** error. [Barron (1993)](https://doi.org/10.1109/18.256500) obtains an integrated squared-error bound of this order for sums of sigmoids on bounded domains under a finite first absolute Fourier moment. The norm rate is $O(1/\sqrt K)$.

Two calculations in `B_theory/` clarify the difference between a single improvement and a rate. For residual $r=z-f$ and nonzero direction $g$, exact line search removes $\langle r,g\rangle^2/\|g\|^2$ from squared error. An orthogonal choice gains nothing. For a rate, start at zero, bound $\|g_t\|\le M$, require $\langle z-f_t,g_t\rangle\ge\langle z-f_t,z\rangle$ and mix $g_t$ into $f_t$ with coefficient $2/(t+2)$. Then $\|z-f_K\|^2\le4M^2/K$. A learned nonlinear block can violate the alignment condition even when its training loss falls.

[Friedman (2001)](https://doi.org/10.1214/aos/1013203451) fits a weak learner to the negative loss gradient at training examples. Squared loss gives the familiar residual target. [Mallat (1989)](https://doi.org/10.1109/34.192463) decomposes a signal into a coarse projection and orthogonal details in nested spaces. To test whether later blocks recover distinct detail, measure correlations between successive output increments on new inputs. Depth alone imposes no orthogonality.

[Jastrzębski et al. (2018)](https://arxiv.org/abs/1710.04773) study iterative feature refinement within residual stages. [Neural ODEs](https://arxiv.org/abs/1806.07366) parameterize a continuous-depth vector field. The discrete comparison is **weight-tied autonomous versus depth-indexed residual operators**. An autonomous rule uses the same map of the current state at every step. A depth-indexed rule also receives $k$ or has separate parameters. A shared generator can still emit different blocks as its state changes. Evaluate both beyond the training depth and count deteriorating prefixes.

[Hinton and van Camp (1993)](https://doi.org/10.1145/168304.168306) penalize the description length of weights. [Ba and Caruana](https://arxiv.org/abs/1312.6184) fit shallow networks to deep predictions, and [distillation](https://arxiv.org/abs/1503.02531) trains a student on soft responses. For **prefix depth compression**, fix a tolerance and compare the shortest validated prefix matching the deeper circuit with a separately distilled shallow receiver. Report held-out fidelity, serial depth and parameter count separately.

## 2. What information enters weight generation?

| Method | Observation and structural assumption | Output |
| --- | --- | --- |
| [HyperNetworks](https://arxiv.org/abs/1609.09106) and [von Oswald et al.](https://arxiv.org/abs/1906.00695) | A conditioning state, or a task embedding and chunk identifier in a prescribed layout | Adaptive weights or chunks assembled into a network |
| [GHN-3, Knyazev et al. (2023)](https://arxiv.org/abs/2303.04143) | A supplied computation graph and its operator types | Weights for that graph, trained through task performance |
| [SANE, Schürholt et al. (2024)](https://proceedings.mlr.press/v235/schurholt24a.html) and [p-diff, Wang et al. (2024)](https://arxiv.org/abs/2402.13144) | Tokenized checkpoint windows or latent codes of selected parameter tensors | Decoded weight sequences or samples from latent diffusion |
| [RPG, Wang et al. (NeurIPS 2025)](https://proceedings.neurips.cc/paper_files/paper/2025/hash/85de6d4171114a24a083b5cdbc49091f-Abstract-Conference.html) | Recurrent context for positions in a parameter sequence | Diffusion-generated parameter tokens |
| [IGPG, Soro et al. (2026)](https://arxiv.org/abs/2611.25538) | An instruction and preceding discrete codes from a learned vector quantizer | Autoregressive tokens decoded into parameters |
| [HyperDeepONet, Lee et al. (ICLR 2023)](https://arxiv.org/abs/2312.15949) and [Function Encoders, Ingebrand et al. (2025)](https://arxiv.org/abs/2501.18373) | Values of an input function at sensors, or examples evaluated against a learned basis | A generated target network or fitted basis coefficients |

In the graph and token generators above the receiving layout is supplied or encoded in the sequence. Generation can be recurrent yet open loop with respect to the partial receiver's errors. Raw weight MSE also depends on a choice of neuron coordinates. [DWSNets](https://arxiv.org/abs/2301.12780) and [NFNs](https://arxiv.org/abs/2302.14040) build permutation equivariance into weight-space maps. Test a paired channel permutation by checking both the transformed update and the realized function. [Meynent et al.](https://arxiv.org/abs/2503.17138) already use behavioral reconstruction loss. Using responses in a training loss leaves open whether feeding back the current error at generation time helps.

The [weight decoding comparison](../../03_weight_decoding/A_related_works/README.md) motivates a narrower test. Give each decoder the same target $z^\star$. In the closed-loop dual-state condition use

$$
W_{k+1}=\mathcal R_\phi(z^\star,\Delta y^{(k)},W_{1:k},h_k(P_{\mathrm{anchor}})).
$$

A summary of the written blocks encodes the weight history. The current output discrepancy and anchor states reveal what that history does. Each block adds to a shared residual stream with an executable readout at every prefix. Supervise all $k=1,\ldots,K$ on fresh unlabeled queries $x\in X_{\mathrm{fit}}\setminus P$ using reference responses. Compare with supervision confined to the narrow panel, then remove history or live feedback one at a time. Keep the same prefix objective in the parameter-matched one-shot parallel control.

[Bicameral, Gu, Iyer and Oskin (2026)](https://arxiv.org/abs/2612.12167) regenerates matrices from latent tensors during backpropagation. [Paper 1, Appendix B.2](../../05_papers/paper1_muat/main.pdf#page=29) derives a replay schedule for independently reproducible chunks at fixed parameters. Here a boundary state can influence later weights as well as the next activation. Replay both paths and accumulate every prefix loss. Compare gradients and a full optimizer step with ordinary backpropagation before reporting memory savings.

## 3. Which operations survive a change of model family?

[Contrastive Decoding, Li et al. (2023)](https://arxiv.org/abs/2210.15097) subtracts amateur from expert log probabilities among plausible continuations. Both models participate at inference. [Task Arithmetic, Ilharco et al. (2023)](https://arxiv.org/abs/2212.04089) adds or subtracts fine-tuning deltas. [TIES, Yadav et al. (2023)](https://arxiv.org/abs/2306.01708) trims small deltas and resolves conflicting signs. [Model Soups](https://arxiv.org/abs/2203.05482) averages compatible fine-tunes. [ADAPT](https://arxiv.org/abs/2608.22854) transfers a distillation delta across post-trained variants as an initialization.

These weight operations require corresponding tensor entries. A shared initialization lineage and tokenizer supply the usual alignment for whole language models. Independently trained units may be permuted, and equal row indices may denote different tokens. [Git Re-Basin](https://arxiv.org/abs/2209.04836) addresses some hidden permutations. It supplies no vocabulary correspondence.

[AlphaEdit](https://arxiv.org/abs/2410.02355) constrains updates using the nullspace of preserved keys. For a bank with key columns $C$, a soft Tikhonov alternative to hard nullspace projection right-multiplies an update by $I-C(C^\top C+\lambda I)^{-1}C^\top$ for $\lambda>0$. This attenuates directions continuously and allows leakage. Test [retention](../../04_weight_editing/A_related_works/README.md) on independent keys and unrelated tasks.

For population steering, define tokenizer-agnostic coordinates by prompt bytes, continuation spans, boundaries and a common scoring rule. Two token sequences can decode to the same bytes. A single tokenization can therefore miss part of an event's probability. [Phan, Khisti and Ullrich](https://arxiv.org/abs/2512.14954) study cross-tokenizer likelihood scoring. For a fixed list of alternatives, compose centered log probabilities and normalize the result with softmax. Freeze the panel target $z^\star$ and compile it into one standalone receiver. Three hypotheses follow.

- **Subspace Pareto specialist synthesis.** Partition the profile into task subspaces. For each, take the validation winner only if it clears a competence margin. Check the combined receiver against floors on protected tasks. Compare each task against the best single model, a same-backbone merge and an aligned logit ensemble. A higher average can conceal a dominated solution.
- **Cross-scale secant extrapolation.** On an equally spaced log-size grid, extrapolate from $A,B$ to $z_B+(\gamma-1)(z_B-z_A)$ with $\gamma>1$. Use a third smaller model to estimate curvature from successive validation secants. Clamp $\gamma$ to limit the estimated quadratic correction. This diagnostic cannot bound unknown higher derivatives. Compare with normalized $p_B^{1/\tau}$. Temperature can change confidence while preserving rank.
- **Cross-family behavioral analogy and subtraction.** Transfer a contrast as $z_C+(z_B-z_A)$ or remove it as $z_C-(z_B-z_A)$. Shuffle the paired spans and reverse the contrast. Score the intended change and collateral drift separately. A valid arithmetic expression may lie outside the receiver's attainable behaviors.

## 4. Spend the next evaluation on a probe or a block?

[Query by Committee, Seung, Opper and Sompolinsky (1992)](https://doi.org/10.1145/130385.130417) asks for labels where plausible hypotheses disagree. [Kiefer and Wolfowitz (1960)](https://doi.org/10.4153/CJM-1960-030-4) relate determinant and worst prediction variance criteria for a specified regression design. Both motivate [probe comparisons](../../02_behavioral_fingerprinting/A_related_works/README.md) at equal query cost.

[Paper 1, Section 5, Theorem 2](../../05_papers/paper1_muat/main.pdf#page=13) gives an exact diagnostic on a Euclidean unit ball with linear readings $S_Pu$, target $Bu$, continuous $r$-coordinate code and freely chosen continuous realization into a subspace $V$. The minimum uniform error is

$$
\max\left\{\|B|_{\ker S_P}\|_{\mathrm{op}},\ \|(I-\Pi_V)B\|_{\mathrm{op}},\ \sigma_{r+1}(B)\right\}.
$$

Opposite subjects in the kernel share every reading. For $S_Pu=u_1$ and $Bu=u_2$ in the unit disk, $(0,1)$ and $(0,-1)$ force error at least one. Reading $u_2$ removes that obstruction. Extra decoding steps leave the kernel fixed. In `disagreement_probe_selection`, rank new inputs by disagreement among plausible receivers and query the subject. Compare with random and design-based panels including selection costs. Every committee member can miss the same direction. Disagreement gives no certificate for the operator norm.

In `candidate_block_beam_search`, expand candidate prefixes at decode time, rank them on the finite panel and keep the strongest continuations. Repeated selection can exploit panel noise. Lock the winning prefix before evaluation on disjoint $X_{\mathrm{test}}\setminus P$. Here $B$ denotes search width. For $B$ equal-cost proposals per step over $K$ steps, compare with greedy width one at $K'=B K$. If several parents expand or scoring costs differ, match measured FLOPs including all discarded candidates. Report panel and test gains separately.
