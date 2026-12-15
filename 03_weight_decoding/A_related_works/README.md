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

Following the [distillation fidelity study](https://arxiv.org/abs/2106.05945), retain paired predictions. Compare different subjects trained on the same labels in the same order. Report agreement on subject disagreements as well as task accuracy. The [empirical draft](../../05_papers/paper2_system/README.md) derives what can still be learned if only correct counts survive.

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
