# M2 · Weight Tokenization, Equivariant Metanets & Gauge Canonicalization (`m2_tokenization_gauge`) — Co-Located Related Works

## [SANE](2024_Schurholt_SANE_Scalable_Versatile_Weight_Space_Learning.pdf)
- **Title:** *Towards Scalable and Versatile Weight Space Learning*
- **Authors & Venue:** Konstantin Schürholt et al. (ICML 2024) · arXiv: `2406.09997` · `2.392 MiB`
- **2-Sentence Takeaway:** SANE slices arbitrarily sized neural network weight tensors into fixed-width sequential weight tokens annotated with layer and position embeddings, training a masked/contrastive hyper-transformer over large model zoos. These sequential token representations support both zero-shot weight-property prediction and warm-started weight generation across architectures.
- **How It Connects to MUAT:** Benchmarked directly in `m2_tokenization_gauge.tokenize_weight_matrix` (`Prior-Inc-1`) and analyzed by Wave-5 Theorem `#61` (`ChunkSplittingCovarianceLossStmt`), which quantifies the exact cross-chunk activation covariance term $2\,\mathrm{Tr}(\Delta W_1 X_1^\top X_2 \Delta W_2^\top)$ lost when fixed row/col chunks are scored independently.

## [Hyper-Representations](2021_Schurholt_Self_Supervised_Hyper_Representations_Weights.pdf)
- **Title:** *Hyper-Representations: Self-Supervised Representation Learning on Neural Network Weights for Model Characteristic Prediction*
- **Authors & Venue:** Konstantin Schürholt et al. (NeurIPS 2021) · arXiv: `2110.15288` · `5.148 MiB`
- **2-Sentence Takeaway:** Hyper-Representations trains a self-supervised weight-space autoencoder with reconstruction and contrastive losses over populations of trained checkpoints. The learned bottleneck embeddings predict test accuracy, hyperparameters, and generalization gaps without evaluating the models on data.
- **How It Connects to MUAT:** Provides the foundational weight-autoencoder baseline whose cross-lineage gauge fragility (`Suite W2` `OBS-021`, `Suite W4` `OBS-022`, and `M6-01` `Exp #2B`) motivated MUAT's shift from `Regime S` raw-weight synthesis to gauge-canonicalized `Regime E` local-frame behavioral compilation.

## [DWSNet](2023_Navon_DWSNet_Equivariant_Architectures_Deep_Weight_Spaces.pdf)
- **Title:** *Equivariant Architectures for Learning in Deep Weight Spaces*
- **Authors & Venue:** Aviv Navon et al. (ICML 2023) · arXiv: `2301.12780` · `5.047 MiB`
- **2-Sentence Takeaway:** DWSNet characterizes the exact hidden-neuron permutation symmetry group of MLP weight spaces and derives all linear layers equivariant to simultaneous row/column permutations across adjacent weight matrices. Incorporating permutation equivariance dramatically improves sample efficiency on INR classification and weight-space editing tasks.
- **How It Connects to MUAT:** Motivates `Prior-Inc-4` and Wave-2 `#16` (`BalancedReLUGaugeInvarianceVsRawWeightFragilityStmt`) + Wave-5 `#65`, testing how permutation-only weight metanets behave when subjected to continuous non-permutation symmetries (positive ReLU diagonal rescalings $D \succ 0$ and attention $Q/K$ rotations).

## [NFN (Neural Functional Networks)](2023_Zhou_NFN_Permutation_Equivariant_Neural_Functionals.pdf)
- **Title:** *Permutation Equivariant Neural Functionals*
- **Authors & Venue:** Allan Zhou et al. (NeurIPS 2023) · arXiv: `2302.14040` · `4.943 MiB`
- **2-Sentence Takeaway:** Neural Functional Networks (NFNs) build permutation-equivariant functionals over CNN and MLP weights for predicting generalization, editing Implicit Neural Representations, and processing weight trajectories. By respecting neuron-index symmetries, NFNs avoid the combinatorial data augmentation needed by standard MLPs or Transformers on flattened weights.
- **How It Connects to MUAT:** Informs `m2_tokenization_gauge`'s coupled-neuron and balanced-gauge canonicalization layers, contrasting weight-equivariant functionals against MUAT's architecture-agnostic behavioral atlas (`M6-01` `Exp #3`).

## [GMN (Graph Metanetworks)](2024_Lim_GMN_Graph_Metanetworks_Diverse_Architectures.pdf)
- **Title:** *Graph Metanetworks for Processing Diverse Neural Architectures*
- **Authors & Venue:** Derek Lim et al. (ICLR 2024) · arXiv: `2312.04501` · `3.777 MiB`
- **2-Sentence Takeaway:** Graph Metanetworks represent arbitrary computation graphs—including Transformers, CNNs, ResNets, and normalization layers—as parameter graphs where nodes are neurons and edges carry weights. Message passing on this computation graph yields a single metanetwork that is provably permutation equivariant across heterogeneous layer topologies.
- **How It Connects to MUAT:** Inspires `m2_tokenization_gauge`'s balanced rescaling-invariant weight-graph representation (`Suite P4` & `Suite W4`, `0.0` ReLU gauge drift vs. `4.96–7.36` for raw SVD) and `Prior-Inc-4`'s continuous-gauge stress tests.

## [Neural Networks are Graphs!](2024_Kofinas_Graph_Neural_Networks_Equivariant_Representations.pdf)
- **Title:** *Graph Neural Networks for Learning Equivariant Representations of Neural Networks*
- **Authors & Venue:** Miltiadis Kofinas et al. (ICLR 2024) · arXiv: `2403.12143` · `1.229 MiB`
- **2-Sentence Takeaway:** Kofinas et al. model neural networks directly as edge-attributed graphs and apply expressive relational GNNs/Transformers with relative structural encodings over neuron nodes and weight edges. This unifies weight-space prediction and weight editing across MLPs, CNNs, and attention blocks without hand-crafting separate equivariant layers for each architecture.
- **How It Connects to MUAT:** Complements GMN in `m2_tokenization_gauge` (`Prior-Inc-1` & `Prior-Inc-4`), highlighting why graph-permutation equivariance still requires continuous balanced-norm ($A A^\top = B^\top B$) or activation-frame (`Wave-3` `#22`) canonicalization when continuous gauges are active.

## [Git Re-Basin](2023_Ainsworth_Git_Re_Basin_Merging_Modulo_Permutations.pdf)
- **Title:** *Git Re-Basin: Merging Models modulo Permutation Symmetries*
- **Authors & Venue:** Samuel K. Ainsworth et al. (ICLR 2023) · arXiv: `2209.04836` · `1.819 MiB`
- **2-Sentence Takeaway:** Git Re-Basin aligns independently trained neural networks by solving linear assignment problems (via activation matching or weight matching) to permute hidden units into a shared loss basin. Once permutation symmetries are factored out, independently trained models often exhibit near-zero linear interpolation barriers.
- **How It Connects to MUAT:** Directly tested as an explicit baseline in `M6-01` `Exp #2B` (`29.04%` on untaught disjoint factor arithmetic vs. `88.98%` `MUAT z24` and `93.99%` `MUAT z6`), demonstrating where discrete neuron permutation matching fails under continuous representation rotations and prefix routing.

## [Theta (Weight Space Labs)](2026_WeightSpaceLabs_Theta_Technical_Summary.md)
- **Title:** *Theta: Weight-Space Foundation Models for Neural Checkpoints and Adapter Zoos*
- **Authors & Venue:** Weight Space Labs (Ryan Xu et al.) (Weight Space Labs (2026, Technical Summary Snapshot)) · arXiv: `N/A (Technical Summary Snapshot)` · `0.0024 MiB`
- **2-Sentence Takeaway:** Theta treats trained neural network checkpoints and LoRA adapter populations as a native data modality, tokenizing weight tensors across model zoos to inspect, edit, and transfer capabilities directly in parameter space. By amortizing across large populations of checkpoints, weight-space foundation models aim to make model diagnostics and instant adaptation a single forward pass.
- **How It Connects to MUAT:** Directly motivates MUAT's `Prior-Inc-1..5` modular architecture (`model_zoo/muat_lib/`) and Wave-5 Theorems `#61..#65`, proving why fixed-chunk weight tokenization needs activation-covariance $H$-norm losses, balanced LoRA canonicalization ($B^\top B = A A^\top$), and local-frame `Regime E` compilation.
