# Learning representations of weights

Predicting a capability score, reconstructing parameter tensors and emitting working adapter weights solve different problems. In the last case, the receiving architecture, its parameterization and the requested behavior all enter the specification. The early library preserved the HyperNetworks paper. The author’s subsequent notes proposed comparing a signature-conditioned decoder with a fixed parameter update. [Archived HyperNetworks paper](../../docs/related_works/8_hypernetworks.pdf) · [Original literature notes](../../docs/literature_weight_space_activation_steering_notes.md) · [SANE and Text-to-LoRA reproductions](../D_reproduced_medium_experiments/)

## Mathematical foundations

- Tianping Chen, Hong Chen (1995). *Universal Approximation to Nonlinear Operators by Neural Networks with Arbitrary Activation Functions and Its Application to Dynamical Systems*. IEEE Transactions on Neural Networks. The operator theorem assumes continuity, compactness and an appropriate activation. Evaluating an approximate output function at query points gives a different output type from emitting one admissible set of receiving weights that realizes the function on its entire domain. [Source](https://doi.org/10.1109/72.392253)
- Peter H. Schönemann (1966). *A Generalized Solution of the Orthogonal Procrustes Problem*. Psychometrika. Use paired observations to fit an orthogonal alignment and record held-out residuals against an unconstrained linear baseline. [Source](https://doi.org/10.1007/BF02289451)

## Weight-space learning and modern representation geometry

- David Ha, Andrew M. Dai, Quoc V. Le (2017). *HyperNetworks*. ICLR. First circulated in 2016, this paper established the architecture of one network generating another network’s weights. Behavioral approximation requires additional hypotheses on the function family and its receiver. [Source](https://openreview.net/forum?id=rkpACe1lx)
- Lu Lu, Pengzhan Jin, Guofei Pang, Zhongqiang Zhang, George Em Karniadakis (2021). *Learning Nonlinear Operators via DeepONet Based on the Universal Approximation Theorem of Operators*. Nature Machine Intelligence. DeepONet separates the sampled input function from the query location using branch and trunk networks. It supplies a function-valued comparator for weight-valued decoding. [Source](https://doi.org/10.1038/s42256-021-00302-5)
- Aviv Navon, Aviv Shamsian, Idan Achituve, Ethan Fetaya, Gal Chechik, Haggai Maron (2023). *Equivariant Architectures for Learning in Deep Weight Spaces*. ICML. DWSNets implement permutation-equivariant maps on deep weight spaces. Distinguish invariance of a scalar prediction from equivariance of a weight-valued prediction. [Source](https://proceedings.mlr.press/v202/navon23a.html)
- Allan Zhou, Kaien Yang, Kaylee Burns, Adriano Cardace, Yiding Jiang, Samuel Sokota, J. Zico Kolter, Chelsea Finn (2023). *Permutation Equivariant Neural Functionals*. NeurIPS. Neural functionals exploit layerwise permutation structure. Record the allowed reparameterizations for each graph and parameter axis. [Source](https://doi.org/10.52202/075280-1085)
- Derek Lim, Haggai Maron, Marc T. Law, Jonathan Lorraine, James Lucas (2024). *Graph Metanetworks for Processing Diverse Neural Architectures*. ICLR. Graph metanetworks encode parameters and computational relations as a graph. Hold out architectures with different connectivity. [Source](https://proceedings.iclr.cc/paper_files/paper/2024/hash/2feafd84b23a52b3fa434bc6d7682256-Abstract-Conference.html)
- Konstantin Schürholt, Michael W. Mahoney, Damian Borth (2024). *Towards Scalable and Versatile Weight Space Learning*. ICML. SANE tokenizes network weights. Evaluate reconstruction of the tensor and the function obtained by installing it in its original network. [Source](https://proceedings.mlr.press/v235/schurholt24a.html)
- Rujikorn Charakorn, Edoardo Cetin, Yujin Tang, Robert Tjarko Lange (2025). *Text-to-LoRA: Instant Transformer Adaption*. ICML. Text-conditioned adapter generation provides a fixed receiving model. Shuffle task descriptions and compare with one unconditional adapter. [Source](https://proceedings.mlr.press/v267/charakorn25a.html)
- Prakhar Kaushik, Shravan Chaudhari, Ankit Vaidya, Rama Chellappa, Alan Yuille (2025). *The Universal Weight Subspace Hypothesis*. arXiv:2512.05117v1. Reported shared spectral subspaces motivate measuring projection residuals on held-out families. Captured weight variance alone gives no behavioral error bound. [Source](https://arxiv.org/abs/2512.05117v1)
- Marco Fumero, Marco Pegoraro, Valentino Maiorca, Francesco Locatello, Emanuele Rodolà (2024). *Latent Functional Maps: A Spectral Framework for Representation Alignment*. NeurIPS. Latent functional maps align representations in spectral coordinates. Recheck the alignment on fresh inputs and after rotating bases inside repeated eigenspaces. [Source](https://proceedings.neurips.cc/paper_files/paper/2024/hash/79be41d858841037987964e3f5caf76d-Abstract-Conference.html)
- Damian Smith, Harvey Mannering, Antonia Marcu (2025). *Functional Alignment Can Mislead: Examining Model Stitching*. ICML. Successful model stitching can mask differences between representations. Restrict stitching-map capacity and compare against random correspondences. [Source](https://proceedings.mlr.press/v267/smith25a.html)

## Control-theoretic connections

- L. S. Pontryagin, V. G. Boltyanskii, R. V. Gamkrelidze, E. F. Mishchenko (1962). *The Mathematical Theory of Optimal Processes*. Interscience, English translation. Adjoint variables express sensitivities along specified controlled trajectories. Measure how a predicted parameter change affects the receiving function along a particular input trajectory. [Source](https://ci.nii.ac.jp/ncid/BA0461291X?l=en)
- Ricky T. Q. Chen, Yulia Rubanova, Jesse Bettencourt, David K. Duvenaud (2018). *Neural Ordinary Differential Equations*. NeurIPS. Neural ODEs train continuous-depth models using sensitivities of the dynamics. Compare directional derivatives with finite differences at several step sizes before interpreting first-order sensitivity as a faithful edit estimate. [Source](https://papers.neurips.cc/paper_files/paper/2018/hash/69386f6bb1dfed68692a24c8686939b9-Abstract.html)

## From a probe panel to a working output model

[HyperDeepONet](https://arxiv.org/abs/2312.15949) generates target weights from input function values. Its Sections 3.3 and 4 motivate comparing a generated final layer with a generated network at fixed panel size. [Function Encoders](https://arxiv.org/abs/2501.18373) supply a least-squares baseline on shared features. A [conditional emulator](https://proceedings.mlr.press/v235/herrmann24a.html) can receive the same responses and make predictions directly.

[Meynent et al.](https://arxiv.org/abs/2503.17138) reconstruct tokenized weights with a behavioral loss. Specify whether responses enter the encoder, the loss or both. [Sarangi et al.](https://arxiv.org/pdf/2609.33901#page=19) give a recovery algorithm when every layer is observed. [ADAPT](https://arxiv.org/abs/2608.22854) transfers weight changes across post-trained variants. Both require information beyond the final class scores used in the vision study.

Following the [distillation fidelity study](https://arxiv.org/abs/2106.05945), retain paired predictions. Compare different subjects trained on the same labels in the same order. Report agreement on subject disagreements as well as task accuracy.

## Parameter generation architectures and rematerialized synthesis

A decoder must choose which weights to generate together and how to share information between them. [von Oswald et al.](https://arxiv.org/abs/1906.00695) use a chunk identifier to reuse a smaller hypernetwork. [HyperDeepONet](https://arxiv.org/abs/2312.15949) conditions the parameters of a target network on samples of an input function. [GHN-3](https://arxiv.org/abs/2303.04143) conditions on the computation graph. A held-out skip connection tests whether a decoder can combine operators it has seen in a new order.

[p-diff](https://arxiv.org/abs/2402.13144) learns a distribution over parameter representations with latent diffusion. [RPG](https://proceedings.neurips.cc/paper_files/paper/2025/hash/85de6d4171114a24a083b5cdbc49091f-Abstract-Conference.html) uses recurrence to produce conditioning vectors for diffusion across parameter tokens. [IGPG](https://arxiv.org/abs/2611.25538) quantizes parameters with a VQ-VAE and generates discrete tokens autoregressively. To isolate the contribution of live responses, give two recurrent decoders the same probe panel and let only one inspect the generated network's intermediate activations. This comparison tests the handoff, and by itself cannot identify how the decoder handles hidden-channel permutations.

[Bicameral, Section 3.1](https://arxiv.org/pdf/2612.12167#page=3) regenerates a weight matrix from a latent representation when its gradient is needed. In a branched student, the derivative at a shared activation includes every outgoing path. A useful check compares the entire optimizer update to ordinary backpropagation, including the effect of that activation on later weights. Report saved activations, resident parameters, optimizer state and measured peak allocations separately.

The [CIFAR-100 comparison](../E_empirical_large_experiments/from_scratch_bakeoff/README.md)
adapts these ideas to a common input and training budget. It asks which
teacher responses a generated classifier preserves on new classes and
on a new residual layout. It also checks gradients and optimizer updates
against ordinary backpropagation. The comparison cannot establish a
ranking of the published systems under their original protocols.

## A discriminating experiment

With a modulator depending only on the singular values, the formal bridge is invariant under paired singular-vector sign changes and rotations inside repeated-value blocks. An external change of weight coordinates transforms its output equivariantly. These are algebraic controls for testing a fitted decoder. [Spectral bridge identities](../../01_foundations/B_theory/ClassicalGeometry/Bridge.lean)

Fit the bridge and choose rank on training anchors. Break out same-family, cross-architecture, cross-family and cross-modal transfer wherever a receiving parameterization is defined. Test sign flips and rotations inside repeated-singular-value blocks, compare the transformed weight tensors, and evaluate held-out realized functions. Report projection residual, adapter rank and behavioral error separately. Low reconstruction error alone gives little information about a poorly represented but behaviorally important direction.

## Local reading copies

- [Towards Scalable and Versatile Weight Space Learning](2024_Schurholt_SANE_Scalable_Versatile_Weight_Space_Learning.pdf)
- [Text-to-LoRA: Instant Transformer Adaption](2025_SakanaAI_Text_to_LoRA_Instant_Transformer_Adaption.pdf)

The [archived PDF](2025_Smith_Functional_Alignment_Can_Mislead.pdf) is the unmodified paper by Damian Smith, Harvey Mannering, Antonia Marcu (2025), *Functional Alignment Can Mislead: Examining Model Stitching*, ICML. [Publication record](https://proceedings.mlr.press/v267/smith25a.html) · [PMLR publication agreement](https://proceedings.mlr.press/pmlr-license-agreement.html) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

---

## What should determine the next block?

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

The [weight decoding comparison](#from-a-probe-panel-to-a-working-output-model) motivates a narrower test. Give each decoder the same target $z^\star$. In the closed-loop dual-state condition use

$$
W_{k+1}=\mathcal R_\phi(z^\star,\Delta y^{(k)},W_{1:k},h_k(P_{\mathrm{anchor}})).
$$

A summary of the written blocks encodes the weight history. The current output discrepancy and anchor states reveal what that history does. Each block adds to a shared residual stream with an executable readout at every prefix. Supervise all $k=1,\ldots,K$ on fresh unlabeled queries $x\in X_{\mathrm{fit}}\setminus P$ using reference responses. Compare with supervision confined to the narrow panel, then remove history or live feedback one at a time. Keep the same prefix objective in the parameter-matched one-shot parallel control.

[Bicameral, Gu, Iyer and Oskin (2026)](https://arxiv.org/abs/2612.12167) regenerates matrices from latent tensors during backpropagation. [Paper 1, Appendix B.2](../../05_papers/paper1_muat/main.pdf#page=29) derives a replay schedule for independently reproducible chunks at fixed parameters. Here a boundary state can influence later weights as well as the next activation. Replay both paths and accumulate every prefix loss. Compare gradients and a full optimizer step with ordinary backpropagation before reporting memory savings.


## Variable projection and recurrent generation

Golub and Pereyra's variable projection eliminates linear coefficients conditional on nonlinear parameters in separable least squares. The [ridge refiner](../weight-decoding/src/weight_decoding/ridge_refiner.py) fits a regularized local map on live receiver features and truncates it to a rank budget. This local solve gives a comparison with [RPG](../D_reproduced_medium_experiments/recurrent_parameter_generation/), whose recurrent context describes the parameter sequence.

## Spend the next evaluation on a probe or a block?


[Query by Committee, Seung, Opper and Sompolinsky (1992)](https://doi.org/10.1145/130385.130417) asks for labels where plausible hypotheses disagree. [Kiefer and Wolfowitz (1960)](https://doi.org/10.4153/CJM-1960-030-4) relate determinant and worst prediction variance criteria for a specified regression design. Both motivate [probe comparisons](../../02_behavioral_fingerprinting/A_related_works/README.md) at equal query cost.

[Paper 1, Section 5, Theorem 2](../../05_papers/paper1_muat/main.pdf#page=13) gives an exact diagnostic on a Euclidean unit ball with linear readings $S_Pu$, target $Bu$, continuous $r$-coordinate code and freely chosen continuous realization into a subspace $V$. The minimum uniform error is

$$
\max\left\{\|B|_{\ker S_P}\|_{\mathrm{op}},\ \|(I-\Pi_V)B\|_{\mathrm{op}},\ \sigma_{r+1}(B)\right\}.
$$

Opposite subjects in the kernel share every reading. For $S_Pu=u_1$ and $Bu=u_2$ in the unit disk, $(0,1)$ and $(0,-1)$ force error at least one. Reading $u_2$ removes that obstruction. Extra decoding steps leave the kernel fixed. In `disagreement_probe_selection`, rank new inputs by disagreement among plausible receivers and query the subject. Compare with random and design-based panels including selection costs. Every committee member can miss the same direction. Disagreement gives no certificate for the operator norm.

In `candidate_block_beam_search`, expand candidate prefixes at decode time, rank them on the finite panel and keep the strongest continuations. Repeated selection can exploit panel noise. Lock the winning prefix before evaluation on disjoint $X_{\mathrm{test}}\setminus P$. Here $B$ denotes search width. For $B$ equal-cost proposals per step over $K$ steps, compare with greedy width one at $K'=B K$. If several parents expand or scoring costs differ, match measured FLOPs including all discarded candidates. Report panel and test gains separately.

---

## Localizing and editing factual associations

Specify the requested change, the behaviors that should follow from it, and a separate set to preserve. Repeated edits add a retention question. Does an early change survive later updates? The original literature notes identified an unconditional task-vector control. The AlphaEdit reproduction supplies a sequential editing protocol. [Original literature notes](../../docs/literature_weight_space_activation_steering_notes.md) · [AlphaEdit reproduction](../D_reproduced_medium_experiments/alphaedit/)

## Mathematical foundations for sequential updates

- Jack Sherman, Winifred J. Morrison (1950). *Adjustment of an Inverse Matrix Corresponding to a Change in One Element of a Given Matrix*. Annals of Mathematical Statistics. This inverse update for a one-element matrix change gives a rank-one precedent. A denominator approaching zero is a conditioning diagnostic. [Source](https://doi.org/10.1214/aoms/1177729893)
- Max A. Woodbury (1950). *Inverting Modified Matrices*. Statistical Research Group, Princeton University, Memorandum Report 42. A low-rank inverse modification reduces to a solve in the update subspace if the relevant matrices are invertible. Compare the recursive solve with a fresh factorization. [Source](https://books.google.com/books?id=_zAnzgEACAAJ)
- R. L. Plackett (1950). *Some Theorems in Least Squares*. Biometrika. Recursive least squares relates a fit before and after adding observations. A preservation constraint changes both conditioning and the space of feasible updates. [Source](https://doi.org/10.1093/biomet/37.1-2.149)
- R. E. Kalman (1960). *A New Approach to Linear Filtering and Prediction Problems*. Journal of Basic Engineering. The state-space filter updates a state estimate and covariance under specified noise assumptions. For an empirical activation covariance, separately test whether a refresh predicts held-out preservation. [Source](https://doi.org/10.1115/1.3662552)
- Shun-ichi Amari (1998). *Natural Gradient Works Efficiently in Learning*. Neural Computation. The Fisher metric defines a natural-gradient update on a regular statistical model. Record the distribution defining the metric and the damping applied to a singular estimate. [Source](https://doi.org/10.1162/089976698300017746)
- Arthur Jacot, Franck Gabriel, Clément Hongler (2018). *Neural Tangent Kernel: Convergence and Generalization in Neural Networks*. NeurIPS. The tangent kernel describes function evolution under specified wide-network scaling. In a finite nonlinear network, compare the Jacobian prediction with actual output changes at increasing step sizes. [Source](https://proceedings.neurips.cc/paper_files/paper/2018/hash/5a4be1fa34e62bb8a6ec6b91d2462f5a-Abstract.html)

## Modern editing methods and evaluation

- Kevin Meng, David Bau, Alex Andonian, Yonatan Belinkov (2022). *Locating and Editing Factual Associations in GPT*. NeurIPS. ROME combines causal tracing and rank-one updates. Measure the localization statistic, edit success and preservation independently. [Source](https://proceedings.neurips.cc/paper_files/paper/2022/hash/6f1d43d5a82a37e89b0665b33bf3a182-Abstract-Conference.html)
- Kevin Meng, Arnab Sen Sharma, Alex Andonian, Yonatan Belinkov, David Bau (2023). *Mass-Editing Memory in a Transformer*. ICLR. MEMIT writes multiple factual associations across several layers. Compare a batch with the same requests applied sequentially in different orders. [Source](https://openreview.net/forum?id=MkbcAHIYgyS)
- Junfeng Fang, Houcheng Jiang, Kun Wang, Yunshan Ma, Jie Shi, Xiang Wang, Xiangnan He, Tat-Seng Chua (2025). *AlphaEdit: Null-Space Constrained Knowledge Editing for Language Models*. ICLR. AlphaEdit estimates a preservation nullspace from a bank of keys. Directions orthogonal to this bank can still alter behavior on held-out inputs. [Source](https://proceedings.iclr.cc/paper_files/paper/2025/hash/29c8c615b3187ee995029284702d3f43-Abstract-Conference.html)
- Gabriel Ilharco, Marco Tulio Ribeiro, Mitchell Wortsman, Suchin Gururangan, Ludwig Schmidt, Hannaneh Hajishirzi, Ali Farhadi (2023). *Editing Models with Task Arithmetic*. ICLR. Task vectors give an additive baseline. Include a mean update and shuffled requests to isolate the effect of request conditioning. [Source](https://arxiv.org/abs/2212.04089)
- Peter Hase, Mohit Bansal, Been Kim, Asma Ghandeharioun (2023). *Does Localization Inform Editing? Surprising Differences in Causality-Based Localization vs. Knowledge Editing in Language Models*. NeurIPS. Causal tracing and editing can select different layers. Sweep the intervention layer at fixed update budget and compare efficacy and preservation. [Source](https://proceedings.neurips.cc/paper_files/paper/2023/hash/3927bbdcf0e8d1fa8aa23c26f358a281-Abstract-Conference.html)
- Roi Cohen, Eden Biran, Ori Yoran, Amir Globerson, Mor Geva (2024). *Evaluating the Ripple Effects of Knowledge Editing in Language Models*. Transactions of the Association for Computational Linguistics. Changing one fact can imply changes elsewhere. Score requested facts, logically dependent facts and unrelated behavior separately. [Source](https://aclanthology.org/2024.tacl-1.16/)

## Cross-disciplinary connections to memory and retention

- James Kirkpatrick, Razvan Pascanu, Neil Rabinowitz, Joel Veness, Guillaume Desjardins, Andrei A. Rusu, Kieran Milan, John Quan, Tiago Ramalho, Agnieszka Grabska-Barwinska, Demis Hassabis, Claudia Clopath, Dharshan Kumaran, Raia Hadsell (2017). *Overcoming Catastrophic Forgetting in Neural Networks*. Proceedings of the National Academy of Sciences. Elastic weight consolidation penalizes movement in parameters important for previous tasks. Compare with a behavior-based preservation constraint using the same retained examples. [Source](https://doi.org/10.1073/pnas.1611835114)
- Stefano Fusi, Patrick J. Drew, L. F. Abbott (2005). *Cascade Models of Synaptically Stored Memories*. Neuron. A cascade of synaptic states trades acquisition against retention across timescales. Measure earlier edits at several lags within shuffled sequences. [Source](https://doi.org/10.1016/j.neuron.2005.02.001)
- Gina G. Turrigiano (2008). *The Self-Tuning Neuron: Synaptic Scaling of Excitatory Synapses*. Cell. Homeostatic synaptic scaling uses slower feedback to stabilize activity. The analogous experimental control compares fixed and refreshed preservation statistics at matched edit schedules. This comparison concerns feedback timescales. [Source](https://doi.org/10.1016/j.cell.2008.10.008)

## A discriminating experiment

For the measured linearization $J$, the pullback form has kernel exactly $\ker J$. A direction can be invisible to the selected measurements even with trivial gauge symmetry. Preserving the bank therefore needs an independent behavioral check. [Pullback kernel and counterexample](../../01_foundations/B_theory/ClassicalGeometry/Pullback.lean) · [Rank-one inverse formula](../../01_foundations/B_theory/ClassicalGeometry/Kernel.lean)

Freeze an estimation bank and keep an independent preservation bank, paraphrases and logically dependent questions. Replay the same edit sequence in multiple orders at the same rank and regularization. Compare frozen covariance, refreshed covariance and a batch refit. Measure solver residual, update norm, actual held-out drift and prior edit retention by lag and domain. Pooling across domains can hide the cost of preserving a less represented group.

## Local reading copies

- [Locating and Editing Factual Associations in GPT](2022_Meng_ROME_Locating_and_Editing_Factual_Associations_GPT.pdf)
- [AlphaEdit: Null-Space Constrained Knowledge Editing for Language Models](2025_Fang_AlphaEdit_Null_Space_Constrained_Knowledge_Editing.pdf)

The [archived PDF](2024_Cohen_Ripple_Effects.pdf) is the unmodified paper by Roi Cohen, Eden Biran, Ori Yoran, Amir Globerson, Mor Geva (2024), *Evaluating the Ripple Effects of Knowledge Editing in Language Models*, Transactions of the Association for Computational Linguistics. [Publication record](https://aclanthology.org/2024.tacl-1.16/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Baselines and boundary tests

These are reproduction specifications. Each comparison starts with the published checkpoints, data split, metric and budget. Record the code revision and checkpoint hashes before running the baseline. The SHA-256 values identify the local reading copies.

### [GHN-3](2023_Knyazev_GHN3_Scale_Transformers_Predict_Parameters.pdf)

[arXiv 2303.04143v2](https://arxiv.org/abs/2303.04143v2) | SHA-256 `4f666931b7fb117cc210dd13b1e7a971de4b659d18ee12ab2208495dee240684`

A graph transformer encodes architecture and predicts parameter tensors for many networks in one pass.

- **Baseline.** Evaluate predicted weights on unseen ImageNet architectures before fine-tuning. Compare top-1 accuracy with the earlier graph hypernetwork at equal adaptation steps.
- **MUAT test.** Condition the graph on a behavioral target. Compare fixed canonical coordinates with permutation alignment and test unseen widths.

### [Deep weight space networks](2023_Navon_NFN_Equivariant_Deep_Weight_Spaces.pdf)

[arXiv 2301.12780v2](https://arxiv.org/abs/2301.12780v2) | SHA-256 `a685648be137c17bf20d0cd71317f08f24240d40ace17bfbb85992473f684f6e`

Linear maps tied across hidden-unit permutation orbits commute with relabeling. Invariant pooling yields a network-level prediction.

- **Baseline.** Classify MNIST and Fashion-MNIST implicit representations from MLP parameters and measure accuracy under hidden-unit permutations.
- **MUAT test.** Add probe activations that transform with each wire. Compare with weight-only inputs under permutations and orthogonal rotations.

### [Graph metanetworks](2024_Lim_Graph_Metanetworks_GMN.pdf)

[arXiv 2312.04501v2](https://arxiv.org/abs/2312.04501v2) | SHA-256 `bde36c9e74801b9757024c7be036fa8c365f24927c8f8eb5044aeb2791a3781a`

Encode weights and biases as graph features and share message passing across architectures.

- **Baseline.** Predict CIFAR-10 test accuracy from the diverse architecture collection. Report R-squared and Kendall rank correlation on held-out architectures.
- **MUAT test.** Add probe Gram matrices while matching graph depth and parameter count. Check generalization to unseen operators.

### [Transformer fusion with optimal transport](2024_Imfeld_Transformer_Fusion_Optimal_Transport.pdf)

[arXiv 2310.05719v3](https://arxiv.org/abs/2310.05719v3) | SHA-256 `8819771cee0f313a66f074039763262075650858fd9d955a2bd3b46d5a0bed7d`

Transport plans align feature axes across attention heads, residual branches and feed-forward layers before averaging.

- **Baseline.** Fuse independently trained CIFAR-10 vision transformers and compare test accuracy with direct averaging and the two parent models.
- **MUAT test.** Compare soft transport against hard permutations and QR coordinates, checking residual consistency after each block.

### [SliceGPT](2024_Ashkboos_SliceGPT_RMSNorm_Invariance.pdf)

[arXiv 2401.15024v2](https://arxiv.org/abs/2401.15024v2) | SHA-256 `cd316e8a42239f34d8aabdf55fe8449cde6c0d6eb67b1dec1d891ab9bb8b385c`

Orthogonal changes of basis commute with RMS normalization after folding gains. Principal components then select a smaller residual space.

- **Baseline.** Apply the published calibration and slicing procedure to OPT. Measure WikiText-2 perplexity before rotation, after rotation and after width reduction.
- **MUAT test.** Check exact full-width invariance first. Then vary probe rank and measure how much information basis completion leaves unidentified.

### [GPTQ](2023_Frantar_GPTQ.pdf)

[arXiv 2210.17323v2](https://arxiv.org/abs/2210.17323v2) | SHA-256 `35e339171cd48bbf8dda246bd018b11aa33a5cda0c4a1587cdae574208f56396`

A damped input Gram matrix approximates curvature. Cholesky factors propagate column quantization error to remaining weights.

- **Baseline.** Quantize OPT weights to four bits with the paper's calibration budget. Compare WikiText-2 perplexity with round-to-nearest.
- **MUAT test.** Reuse compensation for block synthesis and compare student activations with teacher-forced inputs at matched memory.

### [SparseGPT](2023_Frantar_SparseGPT.pdf)

[arXiv 2301.00774v3](https://arxiv.org/abs/2301.00774v3) | SHA-256 `1ae9e436a5ff2279cf89e1a642c89139ef411e01d21dfd67da2aec40af895f03`

A second-order reconstruction objective couples mask selection to compensating updates of surviving weights.

- **Baseline.** Prune OPT to 50 percent unstructured sparsity in one pass. Compare WikiText-2 perplexity with magnitude pruning on the same model.
- **MUAT test.** Test covariance projection and ridge fitting at fixed sparsity. Measure preservation on independent general text.

### [Neural network diffusion](2024_Wang_Neural_Network_Diffusion_PDiff.pdf)

[arXiv 2402.13144v3](https://arxiv.org/abs/2402.13144v3) | SHA-256 `5a617fcc7074ee93ea54dc01f04426fe05c51ea0021d20f8bc9653e63888975e`

An autoencoder compresses selected checkpoint parameters and a diffusion model learns to sample their latent distribution.

- **Baseline.** Sample the trained parameter subset of ResNet-18 on CIFAR-100 and compare accuracy and prediction diversity with saved checkpoints.
- **MUAT test.** Feed measured behavioral residuals back into the trajectory. Compare open and closed loops at equal numbers of model evaluations.

### [HyperCloning](2024_Samragh_HyperCloning_SNR_Expansion.pdf)

[arXiv 2409.12903v2](https://arxiv.org/abs/2409.12903v2) | SHA-256 `ae1dc0912d5de7e760ce27522122343004993f904f9a2ee69e3be9db90b458a8`

Replicate hidden channels and redistribute outgoing weights so a wider model initially reproduces the smaller network.

- **Baseline.** Initialize OPT-1.3B from OPT-350M and compare initial logits and validation loss over training tokens against a fresh model.
- **MUAT test.** Measure drift before training and vary symmetry-breaking noise. Compare with Net2Net under the same width and token budget.

### [LLaMA Pro](2024_Wu_LLaMA_Pro_Block_Expansion.pdf)

[arXiv 2401.02415v2](https://arxiv.org/abs/2401.02415v2) | SHA-256 `645ae101c557b488338b02cfaae21d56f1d9be906dea8c9f17c168cd08273d16`

Insert copied transformer blocks with zeroed output projections to initialize residual paths as identities.

- **Baseline.** Expand Llama-2-7B to the published 8.3B configuration. Train only inserted blocks on code and math and track general knowledge alongside GSM8K.
- **MUAT test.** Hold added depth fixed and compare uniform placement with a planner driven by layer residuals.

### [LoReFT](2024_Wu_LoReFT.pdf)

[arXiv 2404.03592v3](https://arxiv.org/abs/2404.03592v3) | SHA-256 `0a05f0a333aaa5a660fcd04ebe773904a880168480990dd5e42ab5e0ec56e32b`

A low-rank orthonormal projection replaces selected hidden-state coordinates by an affine prediction and maps the difference back.

- **Baseline.** Fit the published Llama commonsense interventions and compare task accuracy with LoRA at matched trainable size.
- **MUAT test.** Compile the activation change into static weights and measure the cost of removing token-position dependence.

### [Transformer-Squared](2025_Sun_Transformer_Squared_SVF.pdf)

[arXiv 2501.06252v3](https://arxiv.org/abs/2501.06252v3) | SHA-256 `07892fbf1d4244112a475de073c1029b8ddd69b70711e64c0cea2220e169bc81`

Learn expert scaling vectors for frozen singular directions and dispatch or mix them after an initial task pass.

- **Baseline.** Use the paper's singular-value experts and two-pass routing on math and code. Compare GSM8K and HumanEval with the unadapted model.
- **MUAT test.** Replace prompt routing with a fixed compiled target. Charge both inference passes and test mixed-task inputs.

### [Scaling test-time compute](2025_Snell_Scaling_Test_Time_Compute_Process_Search.pdf)

[arXiv 2408.03314v1](https://arxiv.org/abs/2408.03314v1) | SHA-256 `ded7b20b51493258c5ce2a1a024cd33dd752de1fa3373d1207620da4cfe24545`

A process verifier scores partial solutions so beam search can allocate further computation to promising prefixes.

- **Baseline.** On MATH, compare process-guided beam search with best-of-N at fixed generation and verifier cost. Report accuracy by difficulty.
- **MUAT test.** Search over layer prefixes using separate synthesis and selection probes. Require a gain over both repeated sweeps and independent rollouts at matched FLOPs.

## How the comparison uses prior work

[Net2WiderNet](https://arxiv.org/abs/1511.05641) duplicates channels while preserving the function. The [SwiGLU adaptation](../E_empirical_large_experiments/trust_region_repacking_and_superposition_net2wider_1b_3b/results/heldout_receipt.json) reuses parent preactivations and breaks symmetry in the difference channel. [Orthogonal Procrustes](https://web.stanford.edu/class/cs273/refs/procrustes.pdf) supplies the least-squares rotation in [sequential anchor matching](../D_reproduced_medium_experiments/procrustes_gauge_pinning_and_teacher_scaling_law/results/heldout_report.md). Head and neuron assignments are separate steps.

[RMSNorm](https://arxiv.org/abs/1910.07467) permits a common orthogonal residual frame after folding gains. The [observability comparison](../D_reproduced_medium_experiments/any_architecture_probe_observability_decoder/results/heldout_report.md) uses [Iwasawa-QR](https://webhome.auburn.edu/~tamtiny/iwasawaasy2-jlt.pdf) with positive diagonal to fix that frame. The [local proof](../B_theory/WeightDecoding/ProbeSection.lean) assumes the factorization and a covariant square cross-matrix. It cannot certify precision after storage or donor identity after polish.

## How small can a routed edit be?

[Whole-FFN assembly and post-hoc routing](../../03_behavioral_algebra/A_related_works/README.md#when-should-a-specialist-contribute) reuse trained specialists. Three trained sparse architectures motivate separate controls for initialization, expert width and lookup cost.

- [Sparse Upcycling](2023_Komatsuzaki_Sparse_Upcycling.pdf), Komatsuzaki et al. (ICLR 2023). Copy dense FFNs into experts and resume optimization with learned routing. Compare with BTX to isolate the role of distinct initial experts. [arXiv 2212.05055](https://arxiv.org/abs/2212.05055) | SHA-256 `3f2681731ad99ed46735465cb5f9937e0072bed5b5b2c3ced6ce7165da39b9c9`
- [DeepSeekMoE](2024_Dai_DeepSeekMoE.pdf), Dai et al. (ACL 2024). Fine-grained segmentation and shared experts separate common computation from routed capacity during training. [arXiv 2401.06066](https://arxiv.org/abs/2401.06066) | SHA-256 `a64b509e1410d09cf5b70570788d27790985fb9808ce436b9da8de73f2eed651`
- [Mixture of A Million Experts](2024_He_PEER.pdf), He (2024). PEER uses product keys to retrieve tiny learned experts. Measure lookup cost separately from the cost of evaluating selected channels. [arXiv 2407.04153](https://arxiv.org/abs/2407.04153) | SHA-256 `6bb96d43a38051780cbb6fa58944ef1c0653a28cf7b2668ca77ad24a050bb2c2`

The proposed compiler preserves the dense trunk and decomposes gauge-aligned changes under a curvature metric without SGD. Zero-output sinks can absorb any number of routing slots. Test retention against raw SVD and a static sum. The native gate keeps full-softmax probabilities, so sinks still compete for probability mass and consume dispatch slots.

## Product keys, sparse execution and rotary transport

- Lample et al., [Large Memory Layers with Product Keys](2019_Lample_Large_Memory_Layers_Product_Keys.pdf), NeurIPS 2019, [arXiv 1907.05242](https://arxiv.org/abs/1907.05242). SHA-256 `2bad22167b6d5f46424ea4fd9434d012ac4be88d58edfdefb3dfa14b344377f7`.
- Gale et al., [MegaBlocks](2023_Gale_MegaBlocks_Efficient_Sparse_MoE.pdf), MLSys 2023, [arXiv 2211.15841](https://arxiv.org/abs/2211.15841). SHA-256 `70f79f9ee4fb2f3b46ebd071613a55b3124a2a665c49ae79415b3657797db045`.
- Su et al., [RoFormer](2021_Su_RoFormer_Rotary_Position_Embedding.pdf), 2021 preprint, [arXiv 2104.09864](https://arxiv.org/abs/2104.09864). SHA-256 `e9a481fbe1c8a20b7b1fa566b13102a1896c7829fa9a8b4c80528452a5ddaf79`.

### Exact additive addressing

Lample et al. split the query and concatenate two sub-keys. The [circuit router](../weight-decoding/src/weight_decoding/ultra_circuit_kernels.py) uses two full-width projections of the same query. Both give $a_i+b_j$ for pair $(i,j)$. With $E=S^2$, the projections cost $2S$ dot products plus one per sink. If $i$ falls outside the first $k$ left scores, holding $j$ fixed gives $k$ earlier pairs. The same argument holds on the right. Order equal sub-key scores by index and equal pair scores by $iS+j$. Adding sinks can only displace pairs. Thus $k^2$ pair candidates suffice, at most 256 for $k\le16$. The proof concerns real sums. Floating-point rounding can introduce ties.

The full softmax denominator is $(\sum_i e^{\beta a_i})(\sum_j e^{\beta b_j})+\sum_t e^{\beta z_t}$ for sink scores $z_t$. A unique winner with gap $g$ has probability at least $1/(1+(E+N-1)e^{-\beta g})$ with $N$ sinks. Choosing $\beta\ge\log(E+N)+c$ controls dilution for $g\ge1$. Equal logits still split the mass equally.

MUAT carries $s_l=\gamma_l s_{l-1}+(1-\gamma_l)a_l$ and a second stream for $b_l$ between sparse layers. This costs $2S$ floats per token and assumes consistent addresses. Forty layers with $S=64$ contain 163,840 experts. The default 3,584-wide rank-32 banks account for 56,371,445,760 parameters, about 70 billion together with a 13.6 billion parameter highway before router overhead. These are design counts.

### Sparse dispatch and phase

MegaBlocks expresses dropless mixtures as block-sparse products. MUAT sorts assignments by expert and places zeros and sinks beyond the last CSR offset. Grouped products evaluate $D_e(\mathrm{SiLU}(G_e x)\odot U_e x)$ only for live rows. An all-sink token reads no expert weights and contributes exactly zero. Routing, offset construction, output initialization and the shared highway still have costs.

RoFormer uses $R_m^T R_n=R_{n-m}$. A shared planar rotation $A$ of Q and K commutes with each $R_n$, so $A^T R_{n-m} A=R_{n-m}$. The [model printer](../weight-decoding/src/weight_decoding/from_scratch_model_printer.py) combines this $SO(2)^{d_h/2}$ action with balanced assignment of whole grouped-query attention groups, following the alignment problem in [Imfeld et al., ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/7e0af0d1bc0ec2a90fc294be2e00447e-Abstract-Conference.html). Transport V and output columns together. A general orthogonal change across distinct frequencies can alter relative logits. Positive-diagonal QR fixes a separate residual frame using a nonsingular lexical anchor. Neither assignment nor averaging guarantees behavioral transfer.

## Cross-architecture transfer, nonlinear seams and discrete circuit codebooks

- Bick et al., [Transformers to SSMs: Distilling Quadratic Knowledge to Subquadratic Models](2024_Bick_MOHAWK_Transformers_to_SSMs.pdf), NeurIPS 2024, [arXiv 2408.10189v2](https://arxiv.org/abs/2408.10189v2) (CC BY 4.0). SHA-256 `9eea5a394b9ea6f8026d54adff20543bceb76e738ace18566a0f5801ce7af080`. Upstream repository [`goombalab/phi-mamba`](https://github.com/goombalab/phi-mamba) at `b2e405f74d1e2a56ffc4623cf3f4be68f7d6d79e` (no root `LICENSE` file in repository; published `goombalab/Phi-Mamba` checkpoints under MIT License, derived from MIT-licensed `Phi-1.5`).
- Wang et al., [The Mamba in the Llama: Distilling and Accelerating Hybrid Models](2024_Wang_MambaInLlama_Hybrid_Distillation.pdf), NeurIPS 2024, [arXiv 2408.15237v4](https://arxiv.org/abs/2408.15237v4) (CC BY 4.0). SHA-256 `b2545d083b28cb93aa2619d14b6469067812ae2f1449b4b08e41112d930683be`. Upstream repository [`jxiw/MambaInLlama`](https://github.com/jxiw/MambaInLlama) at `b03f123152eeba5f2ae9d8694f4a001147e0a14c` (Apache-2.0 License).
- Bansal, Nakkiran and Barak, [Revisiting Model Stitching to Compare Neural Representations](2021_Bansal_Revisiting_Model_Stitching.pdf), NeurIPS 2021, [arXiv 2106.07682v1](https://arxiv.org/abs/2106.07682v1) (arXiv non-exclusive distribution license). SHA-256 `2b80c242e9205ef2d0a95c7e10025729b1f4b512425d7c61f563569c5c406134`. No standalone author repository released; experiments specify PyTorch `torchvision` ResNet-50, `timm` ViT and [`facebookresearch/vissl`](https://github.com/facebookresearch/vissl) (MIT License) checkpoints joined by gradient-trained linear stitching layers.
- Kim et al., [SOLAR 10.7B: Scaling Large Language Models with Simple yet Effective Depth Up-Scaling](2023_Kim_SOLAR_Depth_Up_Scaling.pdf), NAACL 2024 Industry, [arXiv 2312.15166v3](https://arxiv.org/abs/2312.15166v3) (CC BY-SA 4.0 preprint; model under Apache-2.0 License). SHA-256 `a0a4b4e747313e685306b2b953cc0519da0ad6a4eaa6bab775a82d9beb1114f6`. Upstream checkpoint [`upstage/SOLAR-10.7B-v1.0`](https://huggingface.co/upstage/SOLAR-10.7B-v1.0) at `5a06298f374dae1fb918d73fba72c7722ce71d36` (Apache-2.0 License).
- Egiazarian et al., [Extreme Compression of Large Language Models via Additive Quantization](2024_Egiazarian_AQLM_Additive_Quantization.pdf), ICML 2024, [arXiv 2401.06118v4](https://arxiv.org/abs/2401.06118v4) (CC BY 4.0). SHA-256 `41f0da86fb91478587ab70136b3101f79820c223244cb055bb962cc7c31347f4`. Upstream repository [`Vahe1994/AQLM`](https://github.com/Vahe1994/AQLM) at branch `AQLM_camera_ready` `026b97d6e48b02d1eed1e7669e3f2a4ab1985f07` (`HEAD` `e79a896ed6656fe4ed06193d42d004e7d0bbdbb2`, Apache-2.0 License).
- Tseng et al., [QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks](2024_Tseng_QuIP_Sharp_Lattice_Codebooks.pdf), ICML 2024, [arXiv 2402.04396v2](https://arxiv.org/abs/2402.04396v2) (PMLR 235 author copyright; arXiv non-exclusive distribution license). SHA-256 `2a5c4c103ba31f4a889344d95059c40e96841761e725500829f00b5a16c3d825`. Upstream repository [`Cornell-RelaxML/quip-sharp`](https://github.com/Cornell-RelaxML/quip-sharp) at `1d8f873e9a2a8b86b12bb1064c312c5689b77d98` (GPL-3.0 License).

### Cross-architecture sequence-mixer transfer

MOHAWK and Mamba-in-Llama transfer pretrained Transformer representations into selective state-space models by exploiting structured state-space duality. Wang et al. initialize Mamba $(C, B, x)$ projections directly from Transformer $(W^Q, W^K, W^V)$ weights while freezing Gated MLP blocks during initial distillation, then run multi-billion-token supervised fine-tuning and preference optimization (20B tokens on 8x80GB A100 GPUs). MOHAWK separates transfer into three gradient-optimized phases across 3B to 5B tokens: matching materialized $T \times T$ sequence-mixing matrices in Frobenius norm, matching per-block hidden-state outputs, and end-to-end KL distillation with transferred embeddings and MLPs. Both directions assume an unscrambled Transformer teacher and rely on billion-token gradient optimization to reconcile softmax normalization, rotary phase and selective recurrence. Closed-loop weight synthesis asks the converse and narrower structural question: how much sequence-mixing and channel-mixing structure can be compiled in closed form from state-space dynamics or gauge-aligned probes alone, with zero post-compilation gradient steps, before end-to-end distillation masks geometric mismatch between recurrent kernels and causal rotary attention.

### Model and depth stitching, disjoint slotting and nonlinear seams

Bansal, Nakkiran and Barak connect early layers of one network to late layers of another through a gradient-trained affine $1 \times 1$ or $d \times d$ stitching map, establishing stitching connectivity across independent SGD seeds and objectives within the same architecture. SOLAR Depth Up-Scaling concatenates layers $1..(n-m)$ and $(m+1)..n$ of a single checkpoint without an explicit seam layer, observing an immediate perplexity drop at the depth discontinuity that requires continued billion-token pretraining to heal. When combining multiple checkpoints whose residual streams are rotated by unknown per-layer orthogonal gauges $Q_{m,l} \in O(d)$ and internal head or neuron permutations, three distinct failure modes appear that end-to-end gradient training otherwise conflates:

1. **Boundary and trajectory gauge recovery.** Single-matrix fourth-moment criteria fail when bulk residual coordinates are near-Gaussian. [Orthogonal gauge recovery](../weight-decoding/src/weight_decoding/orthogonal_gauge_recovery.py) separates closed-form algebraic steps (shared-vocabulary Procrustes alignment, tied-embedding polar endpoint bridges $\mathrm{polar}(E_{\mathrm{scr}}^+ L_{\mathrm{scr}})$ and two-ended boundary-zipper transport) from gradient-assisted Riemannian gauge alignment via $O(d)$-equivariant scalar-RMS tangent updates on $\mathfrak{so}(d)$ (which uses Riemannian gradients on $O(d)$ charts during gauge recovery, with zero post-compilation weight gradient steps on the assembled model), alongside rectangular Stiefel similarity audits $s_{\mathrm{rect}}(A, B) = \|A^T B\|_* / (\|A\|_F \|B\|_F)$ across mismatched hidden widths.
2. **Cross-term interference versus linear readout calibration.** Averaging unaligned or partially aligned attention heads and SwiGLU gates introduces quadratic softmax and SiLU cross-terms. [Progressive block boosting](../weight-decoding/src/weight_decoding/progressive_block_boosting.py) isolates sequential covariance-weighted Cholesky ridge boosting and Hungarian SwiGLU neuron fusion on live running student activations, whereas the [disjoint circuit council](../weight-decoding/src/weight_decoding/disjoint_circuit_council.py) eliminates nonlinear cross-terms altogether by packing donor heads and SwiGLU channels into orthogonal slots and solving only linear readouts (`o_proj`, `down_proj`, `lm_head`) in closed loop (`DAgger`).
3. **Linear versus nonlinear depth seams.** Across heterogeneous training lineages and rotary base frequencies, purely orthogonal Procrustes seams leave large inter-stage residual error when no continued pretraining follows. [Nonlinear SiLU seams](../weight-decoding/src/weight_decoding/nonlinear_silu_seams.py) isolate closed-form Cholesky ridge plus damped alternating least-squares micro-expert seams against linear orthogonal stitchers on identical frozen stages, alongside analytical 2-gram $(A, B)$ rotary shift-and-copy induction circuits with bounded readout logits.

### Curvature-weighted vector codebooks and rotary-pair distortion

AQLM and QuIP# compress a single known checkpoint to 2-4 bits per weight under layerwise input-Hessian proxy losses $\mathrm{tr}((\hat W - W) H (\hat W - W)^T)$ with $H = \mathbb{E}[x x^T]$, followed by intra-block and end-to-end KL gradient fine-tuning on millions of calibration tokens. AQLM learns multi-codebook additive vector quantizers via Markov-random-field beam search and Adam codebook updates, whereas QuIP# applies randomized Hadamard incoherence transforms so rotated weights concentrate near an isotropic Gaussian and rounds 8-dimensional blocks onto the $E_8$-padded lattice (`E8P`) via `BlockLDLQ` adaptive Cholesky feedback and multi-stage residual vector quantization. Both methods compress an existing weight matrix in its native coordinate frame. Donor-derived vector-quantized multi-donor circuit compression and re-synthesis across widened target dimensions without post-compilation weight gradient fine-tuning isolates three requirements implemented in the [Fisher-RVQ circuit coder](../weight-decoding/src/weight_decoding/fisher_rvq_circuit_coder.py): (i) skew-orthogonal $J \in SO(2m)$ transformation satisfying the quadratic identity $x^T J x = 0$ identically for every $x \in \mathbb{R}^{2m}$ to eliminate direct self-inner-products on shared representations and empirically attenuate residual skip-path self-token logits when composed with donor-derived readouts, (ii) permuting half-split rotary coordinate pairs $(j, j + d_h/2)$ into contiguous 2D sub-vectors prior to activation-covariance-weighted two-stage residual product vector quantization so discrete centroid rounding preserves planar $SO(2)$ phase angles, and (iii) complete packed-bitstream rate-distortion accounting over multi-subspace centroid tables, packed assignment indices and per-column scale metadata.
