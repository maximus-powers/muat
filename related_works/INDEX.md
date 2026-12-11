# MUAT Related Works & Field Reading Guide (`M1–M8` Co-Located PDF Library)

Curated library of **29 verified official arXiv PDFs** (`118.9 MiB` total, every PDF `< 25 MB`, `0` duplicated binaries) plus **1 technical summary snapshot** (`Theta`), co-located directly inside each `M1–M8` module under `model_zoo/muat_lib/m*_*/related_works/` alongside [citations.bib](citations.bib).

| Module | Co-Located Folder | Papers |
|---|---|---|
| **M1** | [`model_zoo/muat_lib/m1_sensing/related_works/`](../model_zoo/muat_lib/m1_sensing/related_works/README.md) | ProbeX, MVProbe, DSProbe / R-DSProbe, ProbeGen (Deep Linear Probe Generators), ProbeLog (Functional Logit-Matching Model Search), CKA (Centered Kernel Alignment) |
| **M2** | [`model_zoo/muat_lib/m2_tokenization_gauge/related_works/`](../model_zoo/muat_lib/m2_tokenization_gauge/related_works/README.md) | SANE, Hyper-Representations, DWSNet, NFN (Neural Functional Networks), GMN (Graph Metanetworks), Neural Networks are Graphs!, Git Re-Basin, Theta (Weight Space Labs) |
| **M3** | [`model_zoo/muat_lib/m3_behavioral_atlas/related_works/`](../model_zoo/muat_lib/m3_behavioral_atlas/related_works/README.md) | Platonic Representation Hypothesis, Revisiting Model Stitching, Patchscopes, Representation Engineering (RepE), Grokking |
| **M4** | [`model_zoo/muat_lib/m4_pre_edit_mri/related_works/`](../model_zoo/muat_lib/m4_pre_edit_mri/related_works/README.md) | ROME (Causal Tracing & Rank-One Model Editing) |
| **M5** | [`model_zoo/muat_lib/m5_compilation_engine/related_works/`](../model_zoo/muat_lib/m5_compilation_engine/related_works/README.md) | MEMIT, AlphaEdit, Text-to-LoRA, HyperNetworks, p-diff (Neural Network Diffusion) |
| **M6** | [`model_zoo/muat_lib/m6_multi_edit_composition/related_works/`](../model_zoo/muat_lib/m6_multi_edit_composition/related_works/README.md) | Task Arithmetic, TIES-Merging |
| **M7** | [`model_zoo/muat_lib/m7_cross_tree_bridge/related_works/`](../model_zoo/muat_lib/m7_cross_tree_bridge/related_works/README.md) | Cross-links ProbeX, MVProbe, DSProbe, Model Stitching, Platonic Rep & Git Re-Basin (`0` duplicate PDFs) |
| **M8** | [`model_zoo/muat_lib/m8_scaling_metrology/related_works/`](../model_zoo/muat_lib/m8_scaling_metrology/related_works/README.md) | Kaplan Neural Scaling Laws, Chinchilla Compute-Optimal Scaling, muP (Maximal Update Parametrization) |

---

## M1 · Sensing & Weight/Functional Probing (`m1_sensing`)

### [ProbeX](../model_zoo/muat_lib/m1_sensing/related_works/2025_Horwitz_ProbeX_Linear_Probing_Weight_Space.pdf)
- **Full Title:** *Learning on Model Weights using Tree Experts*
- **Authors:** Eliahu Horwitz, Bar Cavia, Jonathan Kahana, Yedid Hoshen (CVPR 2025)
- **arXiv / Source:** `2410.13569` · Local file: [`model_zoo/muat_lib/m1_sensing/related_works/2025_Horwitz_ProbeX_Linear_Probing_Weight_Space.pdf`](../model_zoo/muat_lib/m1_sensing/related_works/2025_Horwitz_ProbeX_Linear_Probing_Weight_Space.pdf) (`9.041 MiB`, SHA-256 `b369c25ba6de...`) · BibTeX: `horwitz2025probex`
- **Plain-English Takeaway:** ProbeX extracts functional descriptors from black-box or pre-trained neural networks by sending learned probing vectors directly through weight matrices without running full dataset inference. Across large model trees fine-tuned from a shared base checkpoint, simple linear weight probes accurately predict downstream model attributes and task labels.
- **How It Connects to MUAT:** Forms the primary weight-probing baseline in `m1_sensing` (`Prior-Inc-2`) and motivates Wave-5 Theorem `#62` (`ProbeRankEckartYoungAndAnchorBridgeStmt`), which proves both $r$-coordinate subset energy truncation and why unaligned orthogonal hidden rotations break weight-only probes across independent training trees unless repaired by $k$ behavioral anchors.

### [MVProbe](../model_zoo/muat_lib/m1_sensing/related_works/2026_Heo_MVProbe_Multi_View_Probing_Weight_Space.pdf)
- **Full Title:** *What Linear Probes Miss: Multi-View Probing for Weight-Space Learning*
- **Authors:** Eunwoo Heo, Kyeongkook Seo, Jaejun Yoo (ICML 2026)
- **arXiv / Source:** `2605.23410` · Local file: [`model_zoo/muat_lib/m1_sensing/related_works/2026_Heo_MVProbe_Multi_View_Probing_Weight_Space.pdf`](../model_zoo/muat_lib/m1_sensing/related_works/2026_Heo_MVProbe_Multi_View_Probing_Weight_Space.pdf) (`2.685 MiB`, SHA-256 `33f2c62af1f8...`) · BibTeX: `heo2026mvprobe`
- **Plain-English Takeaway:** MVProbe shows that single linear right-probes of weight matrices miss higher-order singular-spectrum and cross-view interactions between input and output subspaces. Combining complementary multi-view weight and Gram projections substantially improves weight-space property prediction on fine-tuned adapter zoos.
- **How It Connects to MUAT:** Implemented directly in `m1_sensing.extract_probex_mvprobe_dsprobe_views` (`Prior-Inc-2`) to benchmark multi-view weight+Gram sensing against MUAT's keyed behavioral probability packets (`Suite W1`) across same-tree vs. cross-tree subject cohorts.

### [DSProbe / R-DSProbe](../model_zoo/muat_lib/m1_sensing/related_works/2026_Shin_DSProbe_Displacement_Probing_Weight_Space.pdf)
- **Full Title:** *The Reference Matters: Displacement Probing for Weight-Space Learning*
- **Authors:** Haechan Shin, Hoonki Lee, Jungwoon Kang, Wooyeol Baek, Sangyeob Kim et al. (2026)
- **arXiv / Source:** `2611.33998` · Local file: [`model_zoo/muat_lib/m1_sensing/related_works/2026_Shin_DSProbe_Displacement_Probing_Weight_Space.pdf`](../model_zoo/muat_lib/m1_sensing/related_works/2026_Shin_DSProbe_Displacement_Probing_Weight_Space.pdf) (`1.245 MiB`, SHA-256 `42beb2397b8f...`) · BibTeX: `shin2026dsprobe`
- **Plain-English Takeaway:** DSProbe demonstrates that probing raw fine-tuned weights mixes task-specific updates with large pre-trained base-checkpoint norms, whereas probing the weight displacement $(W - W_{\mathrm{ref}})U$ relative to the shared root isolates the edited signal. Reference-aware displacement probing boosts signal-to-noise across LoRA and fine-tuned trees.
- **How It Connects to MUAT:** Directly parallels MUAT's `Regime E` source-anchored delta formulation ($\theta_{\mathrm{src}} + \Delta\theta$, Wave-2 `#14` `SourceAnchoredDeltaVsSignatureSynthesisFiberStmt`) and is benchmarked as the `displacement_probe` view inside `m1_sensing` (`Prior-Inc-2`).

### [ProbeGen (Deep Linear Probe Generators)](../model_zoo/muat_lib/m1_sensing/related_works/2025_Kahana_Hoshen_ProbeGen_Deep_Linear_Probe_Generators.pdf)
- **Full Title:** *Deep Linear Probe Generators for Weight Space Learning*
- **Authors:** Jonathan Kahana, Eliahu Horwitz, Imri Shuval, Yedid Hoshen (ICLR 2025)
- **arXiv / Source:** `2410.10811` · Local file: [`model_zoo/muat_lib/m1_sensing/related_works/2025_Kahana_Hoshen_ProbeGen_Deep_Linear_Probe_Generators.pdf`](../model_zoo/muat_lib/m1_sensing/related_works/2025_Kahana_Hoshen_ProbeGen_Deep_Linear_Probe_Generators.pdf) (`2.661 MiB`, SHA-256 `ed937ff05151...`) · BibTeX: `kahana2025probegen`
- **Plain-English Takeaway:** ProbeGen shows that unstructured learned weight probes overfit high-dimensional neuron permutation symmetries, and replaces them with a shared deep linear generator module that synthesizes structured low-FLOP probes across layers. Structured probe generation sharply reduces parameter count, compute, and overfitting when predicting model attributes from weights.
- **How It Connects to MUAT:** Connects Hoshen lab's weight-probing framework to `m1_sensing` (`Prior-Inc-2`), showing how structured probe subspaces mirror MUAT's keyed behavioral probe packets (`P_enc_192` and `diag32`) when extracting low-dimensional model descriptors.

### [ProbeLog (Functional Logit-Matching Model Search)](../model_zoo/muat_lib/m1_sensing/related_works/2025_Kahana_Hoshen_ProbeLog_Zero_Shot_Model_Search_from_Weights.pdf)
- **Full Title:** *Can this Model Also Recognize Dogs? Zero-Shot Model Search from Weights*
- **Authors:** Jonathan Kahana, Or Nathan, Eliahu Horwitz, Yedid Hoshen (TMLR 2025)
- **arXiv / Source:** `2502.09619` · Local file: [`model_zoo/muat_lib/m1_sensing/related_works/2025_Kahana_Hoshen_ProbeLog_Zero_Shot_Model_Search_from_Weights.pdf`](../model_zoo/muat_lib/m1_sensing/related_works/2025_Kahana_Hoshen_ProbeLog_Zero_Shot_Model_Search_from_Weights.pdf) (`4.201 MiB`, SHA-256 `58728d105684...`) · BibTeX: `kahana2025probelog`
- **Plain-English Takeaway:** ProbeLog embeds classification and vision-language models into a shared functional descriptor space by probing weights to predict synthetic/reference logit responses, enabling zero-shot text-to-model retrieval across large model repositories. Matching functional logit signatures bridges weight-space probing directly to input-output behavioral semantics.
- **How It Connects to MUAT:** Provides the direct Hoshen-lab functional-probing counterpart to MUAT's keyed prompt-packet sensing (`m1_sensing`, Wave-4 `#26` `KeyedPanelRecoveryUnkeyedAmbiguityAndUnseenMassMinimaxStmt`), where canonical keyed probability panels identify behavioral coordinates across MLP, GRU, and Transformer subjects.

### [CKA (Centered Kernel Alignment)](../model_zoo/muat_lib/m1_sensing/related_works/2019_Kornblith_CKA_Similarity_of_Neural_Network_Representations.pdf)
- **Full Title:** *Similarity of Neural Network Representations Revisited*
- **Authors:** Simon Kornblith, Mohammad Norouzi, Honglak Lee, Geoffrey Hinton (ICML 2019)
- **arXiv / Source:** `1905.00414` · Local file: [`model_zoo/muat_lib/m1_sensing/related_works/2019_Kornblith_CKA_Similarity_of_Neural_Network_Representations.pdf`](../model_zoo/muat_lib/m1_sensing/related_works/2019_Kornblith_CKA_Similarity_of_Neural_Network_Representations.pdf) (`1.92 MiB`, SHA-256 `ed7da67c8a73...`) · BibTeX: `kornblith2019cka`
- **Plain-English Takeaway:** Centered Kernel Alignment (CKA) measures representation similarity between layers of different widths or random seeds via normalized Hilbert-Schmidt inner products of centered activation Gram matrices. Unlike CCA, linear CKA is invariant to orthogonal transformations and isotropic scaling while reliably matching corresponding layers across seeds.
- **How It Connects to MUAT:** Serves as the passive Gram baseline in `M6-02A` `Suite P4` (`0.0761` MAE vs. `0.0359` for MUAT Active Causal Lottery) and motivates Wave-2 Theorem `#17` (`PassiveCleanGramIsometricHydraBlindnessStmt`), proving passive clean Gram matrices cannot distinguish isometric Hydra routing mechanisms that active knockouts separate.

---

## M2 · Weight Tokenization, Equivariant Metanets & Gauge Canonicalization (`m2_tokenization_gauge`)

### [SANE](../model_zoo/muat_lib/m2_tokenization_gauge/related_works/2024_Schurholt_SANE_Scalable_Versatile_Weight_Space_Learning.pdf)
- **Full Title:** *Towards Scalable and Versatile Weight Space Learning*
- **Authors:** Konstantin Schürholt, Michael W. Mahoney, Damian Borth (ICML 2024)
- **arXiv / Source:** `2406.09997` · Local file: [`model_zoo/muat_lib/m2_tokenization_gauge/related_works/2024_Schurholt_SANE_Scalable_Versatile_Weight_Space_Learning.pdf`](../model_zoo/muat_lib/m2_tokenization_gauge/related_works/2024_Schurholt_SANE_Scalable_Versatile_Weight_Space_Learning.pdf) (`2.392 MiB`, SHA-256 `fb61a31819d7...`) · BibTeX: `schurholt2024sane`
- **Plain-English Takeaway:** SANE slices arbitrarily sized neural network weight tensors into fixed-width sequential weight tokens annotated with layer and position embeddings, training a masked/contrastive hyper-transformer over large model zoos. These sequential token representations support both zero-shot weight-property prediction and warm-started weight generation across architectures.
- **How It Connects to MUAT:** Benchmarked directly in `m2_tokenization_gauge.tokenize_weight_matrix` (`Prior-Inc-1`) and analyzed by Wave-5 Theorem `#61` (`ChunkSplittingCovarianceLossStmt`), which quantifies the exact cross-chunk activation covariance term $2\,\mathrm{Tr}(\Delta W_1 X_1^\top X_2 \Delta W_2^\top)$ lost when fixed row/col chunks are scored independently.

### [Hyper-Representations](../model_zoo/muat_lib/m2_tokenization_gauge/related_works/2021_Schurholt_Self_Supervised_Hyper_Representations_Weights.pdf)
- **Full Title:** *Hyper-Representations: Self-Supervised Representation Learning on Neural Network Weights for Model Characteristic Prediction*
- **Authors:** Konstantin Schürholt, Dimche Kostadinov, Damian Borth (NeurIPS 2021)
- **arXiv / Source:** `2110.15288` · Local file: [`model_zoo/muat_lib/m2_tokenization_gauge/related_works/2021_Schurholt_Self_Supervised_Hyper_Representations_Weights.pdf`](../model_zoo/muat_lib/m2_tokenization_gauge/related_works/2021_Schurholt_Self_Supervised_Hyper_Representations_Weights.pdf) (`5.148 MiB`, SHA-256 `6376a56c03c8...`) · BibTeX: `schurholt2021hyperrep`
- **Plain-English Takeaway:** Hyper-Representations trains a self-supervised weight-space autoencoder with reconstruction and contrastive losses over populations of trained checkpoints. The learned bottleneck embeddings predict test accuracy, hyperparameters, and generalization gaps without evaluating the models on data.
- **How It Connects to MUAT:** Provides the foundational weight-autoencoder baseline whose cross-lineage gauge fragility (`Suite W2` `OBS-021`, `Suite W4` `OBS-022`, and `M6-01` `Exp #2B`) motivated MUAT's shift from `Regime S` raw-weight synthesis to gauge-canonicalized `Regime E` local-frame behavioral compilation.

### [DWSNet](../model_zoo/muat_lib/m2_tokenization_gauge/related_works/2023_Navon_DWSNet_Equivariant_Architectures_Deep_Weight_Spaces.pdf)
- **Full Title:** *Equivariant Architectures for Learning in Deep Weight Spaces*
- **Authors:** Aviv Navon, Aviv Shamsian, Idan Achituve, Ethan Fetaya, Gal Chechik et al. (ICML 2023)
- **arXiv / Source:** `2301.12780` · Local file: [`model_zoo/muat_lib/m2_tokenization_gauge/related_works/2023_Navon_DWSNet_Equivariant_Architectures_Deep_Weight_Spaces.pdf`](../model_zoo/muat_lib/m2_tokenization_gauge/related_works/2023_Navon_DWSNet_Equivariant_Architectures_Deep_Weight_Spaces.pdf) (`5.047 MiB`, SHA-256 `a685648be137...`) · BibTeX: `navon2023dwsnet`
- **Plain-English Takeaway:** DWSNet characterizes the exact hidden-neuron permutation symmetry group of MLP weight spaces and derives all linear layers equivariant to simultaneous row/column permutations across adjacent weight matrices. Incorporating permutation equivariance dramatically improves sample efficiency on INR classification and weight-space editing tasks.
- **How It Connects to MUAT:** Motivates `Prior-Inc-4` and Wave-2 `#16` (`BalancedReLUGaugeInvarianceVsRawWeightFragilityStmt`) + Wave-5 `#65`, testing how permutation-only weight metanets behave when subjected to continuous non-permutation symmetries (positive ReLU diagonal rescalings $D \succ 0$ and attention $Q/K$ rotations).

### [NFN (Neural Functional Networks)](../model_zoo/muat_lib/m2_tokenization_gauge/related_works/2023_Zhou_NFN_Permutation_Equivariant_Neural_Functionals.pdf)
- **Full Title:** *Permutation Equivariant Neural Functionals*
- **Authors:** Allan Zhou, Kaien Yang, Kaylee Burns, Adriano Cardace, Yiding Jiang et al. (NeurIPS 2023)
- **arXiv / Source:** `2302.14040` · Local file: [`model_zoo/muat_lib/m2_tokenization_gauge/related_works/2023_Zhou_NFN_Permutation_Equivariant_Neural_Functionals.pdf`](../model_zoo/muat_lib/m2_tokenization_gauge/related_works/2023_Zhou_NFN_Permutation_Equivariant_Neural_Functionals.pdf) (`4.943 MiB`, SHA-256 `068640b6b12e...`) · BibTeX: `zhou2023nfn`
- **Plain-English Takeaway:** Neural Functional Networks (NFNs) build permutation-equivariant functionals over CNN and MLP weights for predicting generalization, editing Implicit Neural Representations, and processing weight trajectories. By respecting neuron-index symmetries, NFNs avoid the combinatorial data augmentation needed by standard MLPs or Transformers on flattened weights.
- **How It Connects to MUAT:** Informs `m2_tokenization_gauge`'s coupled-neuron and balanced-gauge canonicalization layers, contrasting weight-equivariant functionals against MUAT's architecture-agnostic behavioral atlas (`M6-01` `Exp #3`).

### [GMN (Graph Metanetworks)](../model_zoo/muat_lib/m2_tokenization_gauge/related_works/2024_Lim_GMN_Graph_Metanetworks_Diverse_Architectures.pdf)
- **Full Title:** *Graph Metanetworks for Processing Diverse Neural Architectures*
- **Authors:** Derek Lim, Haggai Maron, Marc T. Law, Jonathan Lorraine, James Lucas (ICLR 2024)
- **arXiv / Source:** `2312.04501` · Local file: [`model_zoo/muat_lib/m2_tokenization_gauge/related_works/2024_Lim_GMN_Graph_Metanetworks_Diverse_Architectures.pdf`](../model_zoo/muat_lib/m2_tokenization_gauge/related_works/2024_Lim_GMN_Graph_Metanetworks_Diverse_Architectures.pdf) (`3.777 MiB`, SHA-256 `bde36c9e7480...`) · BibTeX: `lim2024gmn`
- **Plain-English Takeaway:** Graph Metanetworks represent arbitrary computation graphs—including Transformers, CNNs, ResNets, and normalization layers—as parameter graphs where nodes are neurons and edges carry weights. Message passing on this computation graph yields a single metanetwork that is provably permutation equivariant across heterogeneous layer topologies.
- **How It Connects to MUAT:** Inspires `m2_tokenization_gauge`'s balanced rescaling-invariant weight-graph representation (`Suite P4` & `Suite W4`, `0.0` ReLU gauge drift vs. `4.96–7.36` for raw SVD) and `Prior-Inc-4`'s continuous-gauge stress tests.

### [Neural Networks are Graphs!](../model_zoo/muat_lib/m2_tokenization_gauge/related_works/2024_Kofinas_Graph_Neural_Networks_Equivariant_Representations.pdf)
- **Full Title:** *Graph Neural Networks for Learning Equivariant Representations of Neural Networks*
- **Authors:** Miltiadis Kofinas, Boris Knyazev, Yan Zhang, Yunlu Chen, Gertjan J. Burghouts et al. (ICLR 2024)
- **arXiv / Source:** `2403.12143` · Local file: [`model_zoo/muat_lib/m2_tokenization_gauge/related_works/2024_Kofinas_Graph_Neural_Networks_Equivariant_Representations.pdf`](../model_zoo/muat_lib/m2_tokenization_gauge/related_works/2024_Kofinas_Graph_Neural_Networks_Equivariant_Representations.pdf) (`1.229 MiB`, SHA-256 `8ce264a7e66b...`) · BibTeX: `kofinas2024nngraphs`
- **Plain-English Takeaway:** Kofinas et al. model neural networks directly as edge-attributed graphs and apply expressive relational GNNs/Transformers with relative structural encodings over neuron nodes and weight edges. This unifies weight-space prediction and weight editing across MLPs, CNNs, and attention blocks without hand-crafting separate equivariant layers for each architecture.
- **How It Connects to MUAT:** Complements GMN in `m2_tokenization_gauge` (`Prior-Inc-1` & `Prior-Inc-4`), highlighting why graph-permutation equivariance still requires continuous balanced-norm ($A A^\top = B^\top B$) or activation-frame (`Wave-3` `#22`) canonicalization when continuous gauges are active.

### [Git Re-Basin](../model_zoo/muat_lib/m2_tokenization_gauge/related_works/2023_Ainsworth_Git_Re_Basin_Merging_Modulo_Permutations.pdf)
- **Full Title:** *Git Re-Basin: Merging Models modulo Permutation Symmetries*
- **Authors:** Samuel K. Ainsworth, Jonathan Hayase, Siddhartha Srinivasa (ICLR 2023)
- **arXiv / Source:** `2209.04836` · Local file: [`model_zoo/muat_lib/m2_tokenization_gauge/related_works/2023_Ainsworth_Git_Re_Basin_Merging_Modulo_Permutations.pdf`](../model_zoo/muat_lib/m2_tokenization_gauge/related_works/2023_Ainsworth_Git_Re_Basin_Merging_Modulo_Permutations.pdf) (`1.819 MiB`, SHA-256 `2d8350e70134...`) · BibTeX: `ainsworth2023gitrebasin`
- **Plain-English Takeaway:** Git Re-Basin aligns independently trained neural networks by solving linear assignment problems (via activation matching or weight matching) to permute hidden units into a shared loss basin. Once permutation symmetries are factored out, independently trained models often exhibit near-zero linear interpolation barriers.
- **How It Connects to MUAT:** Directly tested as an explicit baseline in `M6-01` `Exp #2B` (`29.04%` on untaught disjoint factor arithmetic vs. `88.98%` `MUAT z24` and `93.99%` `MUAT z6`), demonstrating where discrete neuron permutation matching fails under continuous representation rotations and prefix routing.

### [Theta (Weight Space Labs)](../model_zoo/muat_lib/m2_tokenization_gauge/related_works/2026_WeightSpaceLabs_Theta_Technical_Summary.md)
- **Full Title:** *Theta: Weight-Space Foundation Models for Neural Checkpoints and Adapter Zoos*
- **Authors:** Weight Space Labs (Ryan Xu et al.) (Weight Space Labs (2026, Technical Summary Snapshot))
- **arXiv / Source:** `N/A (Technical Summary Snapshot)` · Local file: [`model_zoo/muat_lib/m2_tokenization_gauge/related_works/2026_WeightSpaceLabs_Theta_Technical_Summary.md`](../model_zoo/muat_lib/m2_tokenization_gauge/related_works/2026_WeightSpaceLabs_Theta_Technical_Summary.md) (`0.0024 MiB`, SHA-256 `2f7cb1287db1...`) · BibTeX: `weights2026theta`
- **Plain-English Takeaway:** Theta treats trained neural network checkpoints and LoRA adapter populations as a native data modality, tokenizing weight tensors across model zoos to inspect, edit, and transfer capabilities directly in parameter space. By amortizing across large populations of checkpoints, weight-space foundation models aim to make model diagnostics and instant adaptation a single forward pass.
- **How It Connects to MUAT:** Directly motivates MUAT's `Prior-Inc-1..5` modular architecture (`model_zoo/muat_lib/`) and Wave-5 Theorems `#61..#65`, proving why fixed-chunk weight tokenization needs activation-covariance $H$-norm losses, balanced LoRA canonicalization ($B^\top B = A A^\top$), and local-frame `Regime E` compilation.

---

## M3 · Behavioral Atlas, Representation Alignment & Grokking (`m3_behavioral_atlas`)

### [Platonic Representation Hypothesis](../model_zoo/muat_lib/m3_behavioral_atlas/related_works/2024_Huh_Platonic_Representation_Hypothesis.pdf)
- **Full Title:** *The Platonic Representation Hypothesis*
- **Authors:** Minyoung Huh, Brian Cheung, Tongzhou Wang, Phillip Isola (ICML 2024)
- **arXiv / Source:** `2405.07987` · Local file: [`model_zoo/muat_lib/m3_behavioral_atlas/related_works/2024_Huh_Platonic_Representation_Hypothesis.pdf`](../model_zoo/muat_lib/m3_behavioral_atlas/related_works/2024_Huh_Platonic_Representation_Hypothesis.pdf) (`3.117 MiB`, SHA-256 `fa9b7cc99c1e...`) · BibTeX: `huh2024platonic`
- **Plain-English Takeaway:** Huh et al. show empirically that as vision and language models scale in capacity and task competence, their internal kernel geometries converge toward a shared statistical representation of reality regardless of architecture or modality. Stronger models align more closely with one another than weaker models do, suggesting a low-dimensional task-induced behavioral manifold.
- **How It Connects to MUAT:** Provides conceptual grounding for MUAT's cross-architecture Behavioral Atlas (`m3_behavioral_atlas` and `M6-01` `Exp #3`, where `192`-query behavioral coordinates translate policies across `MLP <-> GRU <-> Transformer` at `97.62%` macro accuracy despite completely incompatible weight spaces).

### [Revisiting Model Stitching](../model_zoo/muat_lib/m3_behavioral_atlas/related_works/2021_Bansal_Revisiting_Model_Stitching_Representations.pdf)
- **Full Title:** *Revisiting Model Stitching to Compare Neural Representations*
- **Authors:** Yamini Bansal, Preetum Nakkiran, Boaz Barak (NeurIPS 2021)
- **arXiv / Source:** `2106.07682` · Local file: [`model_zoo/muat_lib/m3_behavioral_atlas/related_works/2021_Bansal_Revisiting_Model_Stitching_Representations.pdf`](../model_zoo/muat_lib/m3_behavioral_atlas/related_works/2021_Bansal_Revisiting_Model_Stitching_Representations.pdf) (`2.766 MiB`, SHA-256 `2b80c242e920...`) · BibTeX: `bansal2021stitching`
- **Plain-English Takeaway:** Model stitching connects the bottom layers of one trained network to the top layers of another via a simple learned affine 'stitching' layer, revealing strong functional equivalence across different seeds, widths, and training objectives even when CKA scores differ. Good models learn linearly interchangeable intermediate features up to a low-cost linear bridge.
- **How It Connects to MUAT:** Directly motivates both `m3_behavioral_atlas` (linear/polynomial behavioral charts) and `m7_cross_tree_bridge` (`Wave-5` Theorem `#62`, where $k$ paired anchor activations fit an exact orthogonal Procrustes or ridge stitching bridge between independent training trees).

### [Patchscopes](../model_zoo/muat_lib/m3_behavioral_atlas/related_works/2024_Ghandeharioun_Patchscopes_Inspecting_Hidden_Representations.pdf)
- **Full Title:** *Patchscopes: A Unifying Framework for Inspecting Hidden Representations of Language Models*
- **Authors:** Asma Ghandeharioun, Avi Caciularu, Adam Pearce, Lucas Dixon, Mor Geva (ICML 2024)
- **arXiv / Source:** `2401.06102` · Local file: [`model_zoo/muat_lib/m3_behavioral_atlas/related_works/2024_Ghandeharioun_Patchscopes_Inspecting_Hidden_Representations.pdf`](../model_zoo/muat_lib/m3_behavioral_atlas/related_works/2024_Ghandeharioun_Patchscopes_Inspecting_Hidden_Representations.pdf) (`1.9 MiB`, SHA-256 `e6a418bc435c...`) · BibTeX: `ghandeharioun2024patchscopes`
- **Plain-English Takeaway:** Patchscopes decodes a hidden activation vector from a source model by patching it into a crafted natural-language inspection prompt inside a target (or larger) language model. This unifies probing, logit lens, and causal intervention into an expressive behavioral readout of what attributes are encoded at any layer and token.
- **How It Connects to MUAT:** Connects hidden-state readouts to external behavioral prompts in `m3_behavioral_atlas`, complementing MUAT's keyed response panels and active Order-1/2 causal knockout sketches (`Core-Inc-1`).

### [Representation Engineering (RepE)](../model_zoo/muat_lib/m3_behavioral_atlas/related_works/2023_Zou_Representation_Engineering_Top_Down_Transparency.pdf)
- **Full Title:** *Representation Engineering: A Top-Down Approach to AI Transparency*
- **Authors:** Andy Zou, Long Phan, Sarah Chen, James Campbell, Phillip Guo et al. (arXiv 2023)
- **arXiv / Source:** `2310.01405` · Local file: [`model_zoo/muat_lib/m3_behavioral_atlas/related_works/2023_Zou_Representation_Engineering_Top_Down_Transparency.pdf`](../model_zoo/muat_lib/m3_behavioral_atlas/related_works/2023_Zou_Representation_Engineering_Top_Down_Transparency.pdf) (`10.167 MiB`, SHA-256 `5cd54799f795...`) · BibTeX: `zou2023repeng`
- **Plain-English Takeaway:** Representation Engineering takes a population-level, top-down approach to interpretability by extracting linear concept directions (via PCA/contrastive prompt pairs on hidden states) to monitor and steer high-level behaviors like honesty, harmlessness, and truthfulness. Simple linear reading and steering vectors control complex model policies without full fine-tuning.
- **How It Connects to MUAT:** Connects MUAT's legacy `model_zoo/representation_engineering/` module to `m3_behavioral_atlas` and `C1-E` (`0be48da`, continuous dose-response slope `1.0039`), elevating activation steering into calibrated, sibling-preserving closed-form weight updates (`m5_compilation_engine`).

### [Grokking](../model_zoo/muat_lib/m3_behavioral_atlas/related_works/2022_Power_Grokking_Generalization_Beyond_Overfitting.pdf)
- **Full Title:** *Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets*
- **Authors:** Alethea Power, Yuri Burda, Harri Edwards, Igor Babuschkin, Vedant Misra (arXiv 2022)
- **arXiv / Source:** `2201.02177` · Local file: [`model_zoo/muat_lib/m3_behavioral_atlas/related_works/2022_Power_Grokking_Generalization_Beyond_Overfitting.pdf`](../model_zoo/muat_lib/m3_behavioral_atlas/related_works/2022_Power_Grokking_Generalization_Beyond_Overfitting.pdf) (`1.703 MiB`, SHA-256 `305dbd1256e1...`) · BibTeX: `power2022grokking`
- **Plain-English Takeaway:** Power et al. discover 'grokking' on algorithmic modular-arithmetic tasks: neural networks initially memorize the training table completely while validation accuracy stagnates near chance, then abruptly transition to 100% out-of-distribution generalization after extended optimization with weight decay.
- **How It Connects to MUAT:** Directly explains and predicted our `S1 -> S1-R` teacher breakthrough (`OBS-020` -> `Stage A` `eaf93999...` & `v1.2` `26/26` cold pilot pass `869ad95e...`): doubling raw-token exposure (`4,992` updates) with `wd = 1e-2` transitioned `~34K` Transformers and GRUs from out-of-family mod-3 failure (`49.3%` TF) to `100.0%` (`26/26`) unseen-family rule generalization.

---

## M4 · Pre-Edit MRI & Causal Subspace Diagnostics (`m4_pre_edit_mri`)

### [ROME (Causal Tracing & Rank-One Model Editing)](../model_zoo/muat_lib/m4_pre_edit_mri/related_works/2022_Meng_ROME_Locating_and_Editing_Factual_Associations_GPT.pdf)
- **Full Title:** *Locating and Editing Factual Associations in GPT*
- **Authors:** Kevin Meng, David Bau, Alex Andonian, Yonatan Belinkov (NeurIPS 2022)
- **arXiv / Source:** `2202.05262` · Local file: [`model_zoo/muat_lib/m4_pre_edit_mri/related_works/2022_Meng_ROME_Locating_and_Editing_Factual_Associations_GPT.pdf`](../model_zoo/muat_lib/m4_pre_edit_mri/related_works/2022_Meng_ROME_Locating_and_Editing_Factual_Associations_GPT.pdf) (`7.88 MiB`, SHA-256 `d7c17f896cca...`) · BibTeX: `meng2022rome`
- **Plain-English Takeaway:** ROME introduces Causal Tracing—corrupting subject tokens and restoring individual hidden states—to localize factual recall to mid-layer MLP down-projection modules acting as linear associative memories. Using this localization, ROME performs a closed-form rank-one key-value weight update that inserts a new fact while minimizing drift on background covariance.
- **How It Connects to MUAT:** Provides the direct causal-localization foundation for `m4_pre_edit_mri` (`run_pre_edit_mri`: measuring target-vs-protected subspace cosines $\cos\theta$, nullspace headroom $d - p$, and residual span rank BEFORE writing weights) and `Core-Inc-1` causal knockout sketches.

---

## M5 · Weight Compilation Engine, Nullspace Editing & HyperNetworks (`m5_compilation_engine`)

### [MEMIT](../model_zoo/muat_lib/m5_compilation_engine/related_works/2023_Meng_MEMIT_Mass_Editing_Memory_in_a_Transformer.pdf)
- **Full Title:** *Mass-Editing Memory in a Transformer*
- **Authors:** Kevin Meng, Arnab Sen Sharma, Alex Andonian, Yonatan Belinkov, David Bau (ICLR 2023)
- **arXiv / Source:** `2210.07229` · Local file: [`model_zoo/muat_lib/m5_compilation_engine/related_works/2023_Meng_MEMIT_Mass_Editing_Memory_in_a_Transformer.pdf`](../model_zoo/muat_lib/m5_compilation_engine/related_works/2023_Meng_MEMIT_Mass_Editing_Memory_in_a_Transformer.pdf) (`2.689 MiB`, SHA-256 `d7c0c76e55db...`) · BibTeX: `meng2023memit`
- **Plain-English Takeaway:** MEMIT generalizes ROME from single rank-one edits to thousands of simultaneous factual updates by distributing residual target shifts across multiple critical MLP layers via a normal-equation covariance solve. Spreading updates across layers prevents single-matrix norm explosion and preserves fluency far beyond single-edit methods.
- **How It Connects to MUAT:** Parallels `m5_compilation_engine`'s closed-form ridge normal equations (`solve_dual_gram_ridge_head`, which uses the `0.28125 MiB` `192 x 192` FP64 dual Gram $(H H^\top + \lambda I)$ proven equivalent at arbitrary width $d$ by Wave-5 Theorem `#64` `WidthInvariantSpectralDampingStmt`).

### [AlphaEdit](../model_zoo/muat_lib/m5_compilation_engine/related_works/2025_Fang_AlphaEdit_Null_Space_Constrained_Knowledge_Editing.pdf)
- **Full Title:** *AlphaEdit: Null-Space Constrained Knowledge Editing for Language Models*
- **Authors:** Junfeng Fang, Houcheng Jiang, Kun Wang, Yunshan Ma, Shi Jie et al. (ICLR 2025)
- **arXiv / Source:** `2410.02355` · Local file: [`model_zoo/muat_lib/m5_compilation_engine/related_works/2025_Fang_AlphaEdit_Null_Space_Constrained_Knowledge_Editing.pdf`](../model_zoo/muat_lib/m5_compilation_engine/related_works/2025_Fang_AlphaEdit_Null_Space_Constrained_Knowledge_Editing.pdf) (`16.594 MiB`, SHA-256 `1b99c31b28f5...`) · BibTeX: `fang2025alphaedit`
- **Plain-English Takeaway:** AlphaEdit projects weight updates directly onto the nullspace of preserved knowledge activations before solving the target editing objective, guaranteeing zero first-order perturbation on protected anchor keys without expensive covariance inversion at every step. This dramatically reduces catastrophic forgetting during sequential lifelong model editing.
- **How It Connects to MUAT:** Implemented head-to-head in `m5_compilation_engine.solve_alphaedit_nullspace_update` (`Prior-Inc-3`) and formalized by Wave-5 Theorem `#63` (`AlphaEditNullspaceCapacityWallStmt`), which proves both exact $(M P) H_{\mathrm{prot}} = 0$ invariance and the sharp $p + B > d$ hard-nullspace capacity wall where damped dual-Gram ridge gracefully trades tiny protected drift for target feasibility.

### [Text-to-LoRA](../model_zoo/muat_lib/m5_compilation_engine/related_works/2025_SakanaAI_Text_to_LoRA_Instant_Transformer_Adaption.pdf)
- **Full Title:** *Text-to-LoRA: Instant Transformer Adaption*
- **Authors:** Rujikorn Charakorn, Edoardo Cetin, Yujin Tang, Robert Tjarko Lange (Sakana AI (2025))
- **arXiv / Source:** `2506.06105` · Local file: [`model_zoo/muat_lib/m5_compilation_engine/related_works/2025_SakanaAI_Text_to_LoRA_Instant_Transformer_Adaption.pdf`](../model_zoo/muat_lib/m5_compilation_engine/related_works/2025_SakanaAI_Text_to_LoRA_Instant_Transformer_Adaption.pdf) (`1.032 MiB`, SHA-256 `cba7d7674db8...`) · BibTeX: `charakorn2025texttolora`
- **Plain-English Takeaway:** Text-to-LoRA trains a hypernetwork conditioned on natural-language task descriptions to emit ready-to-use LoRA adapter weights for an LLM in a single forward pass, bypassing per-task gradient fine-tuning. Training the hypernetwork via end-to-end task loss outperforms matching raw pre-trained LoRA factor tensors whose internal basis gauge varies across adapters.
- **How It Connects to MUAT:** Directly motivates `Prior-Inc-4` and Wave-5 Theorem `#65` (`ResidualSpanRankAndBalancedLoRAGaugeStmt`), proving both the $\mathrm{rank}(\Delta Y_{\mathrm{req}}) \le r$ LoRA expressivity bound and the exact $1 + (s_l - 1)^2/(4 s_l)$ factor-averaging distortion eliminated by MUAT's sign-anchored balanced SVD gauge ($B^\top B = A A^\top = \Sigma$).

### [HyperNetworks](../model_zoo/muat_lib/m5_compilation_engine/related_works/2017_Ha_Dai_Le_HyperNetworks.pdf)
- **Full Title:** *HyperNetworks*
- **Authors:** David Ha, Andrew Dai, Quoc V. Le (ICLR 2017)
- **arXiv / Source:** `1609.09106` · Local file: [`model_zoo/muat_lib/m5_compilation_engine/related_works/2017_Ha_Dai_Le_HyperNetworks.pdf`](../model_zoo/muat_lib/m5_compilation_engine/related_works/2017_Ha_Dai_Le_HyperNetworks.pdf) (`2.981 MiB`, SHA-256 `cc7057fe9b03...`) · BibTeX: `ha2017hypernetworks`
- **Plain-English Takeaway:** HyperNetworks introduce a smaller auxiliary network that generates the weight matrices of a larger target network (such as a deep CNN or recurrent network) from low-dimensional layer/step embeddings. Parameterizing weight generation through low-dimensional embeddings enables dynamic weight sharing and compact conditional adaptation.
- **How It Connects to MUAT:** Represents the classical `Regime S` / global hyperdecoder paradigm tested in `Suite P2`, `Suite W2` (`OBS-021`), and Astra's `10`-cell FP32 memory inventory (`950.6 MiB` global rank-24 hyperdecoder at `10M` vs. `11.0 KiB` for MUAT's closed-form local-frame head delta).

### [p-diff (Neural Network Diffusion)](../model_zoo/muat_lib/m5_compilation_engine/related_works/2024_Wang_p_diff_Neural_Network_Diffusion.pdf)
- **Full Title:** *Neural Network Diffusion*
- **Authors:** Kai Wang, Dongwen Tang, Boya Zeng, Yida Yin, Zhaopan Xu et al. (arXiv 2024)
- **arXiv / Source:** `2402.13144` · Local file: [`model_zoo/muat_lib/m5_compilation_engine/related_works/2024_Wang_p_diff_Neural_Network_Diffusion.pdf`](../model_zoo/muat_lib/m5_compilation_engine/related_works/2024_Wang_p_diff_Neural_Network_Diffusion.pdf) (`2.28 MiB`, SHA-256 `5a617fcc7074...`) · BibTeX: `wang2024pdiff`
- **Plain-English Takeaway:** Neural Network Diffusion (p-diff) trains a latent diffusion model over autoencoder-compressed subsets of fine-tuned network parameters (such as normalization or low-dimensional layers) to synthesize high-performing weights from random noise. Restricting diffusion to a narrow, aligned checkpoint lineage avoids the gauge explosion of full-network weight synthesis.
- **How It Connects to MUAT:** Corroborates MUAT's empirical `Regime S` vs. `Regime E` boundary (`OBS-021`, `OBS-022`): weight generation succeeds inside a single aligned checkpoint frame or readout subspace, whereas cross-lineage full-weight synthesis collapses without local activation-frame grounding.

---

## M6 · Multi-Edit Composition & Model Merging (`m6_multi_edit_composition`)

### [Task Arithmetic](../model_zoo/muat_lib/m6_multi_edit_composition/related_works/2023_Ilharco_Editing_Models_with_Task_Arithmetic.pdf)
- **Full Title:** *Editing Models with Task Arithmetic*
- **Authors:** Gabriel Ilharco, Marco Tulio Ribeiro, Mitchell Wortsman, Suchin Gururangan, Ludwig Schmidt et al. (ICLR 2023)
- **arXiv / Source:** `2212.04089` · Local file: [`model_zoo/muat_lib/m6_multi_edit_composition/related_works/2023_Ilharco_Editing_Models_with_Task_Arithmetic.pdf`](../model_zoo/muat_lib/m6_multi_edit_composition/related_works/2023_Ilharco_Editing_Models_with_Task_Arithmetic.pdf) (`7.404 MiB`, SHA-256 `6d8bb9f18b58...`) · BibTeX: `ilharco2023taskarithmetic`
- **Plain-English Takeaway:** Task Arithmetic defines 'task vectors' as the weight-space difference $\tau_t = \theta_t - \theta_{\mathrm{pre}}$ between fine-tuned and pre-trained models, showing that adding, negating, or scaling task vectors composes, forgets, or transfers capabilities when models share a single pre-trained initialization. Multi-task performance degrades when task vectors have high parameter interference or come from distinct seeds.
- **How It Connects to MUAT:** Forms the linear multi-edit baseline in `m6_multi_edit_composition` (`M6-01` `Exp #1` & `Exp #2B`, `C1-E` continuous within-wing scaling slope `1.0064`), while motivating source-denominator `g9` sibling retention (`Wave-4` `#24`) and sequential nullspace/ridge composition (`Prior-Inc-3`).

### [TIES-Merging](../model_zoo/muat_lib/m6_multi_edit_composition/related_works/2023_Yadav_TIES_Merging_Resolving_Interference.pdf)
- **Full Title:** *TIES-Merging: Resolving Interference When Merging Models*
- **Authors:** Prateek Yadav, Derek Tam, Leshem Choshen, Colin Raffel, Mohit Bansal (NeurIPS 2023)
- **arXiv / Source:** `2306.01708` · Local file: [`model_zoo/muat_lib/m6_multi_edit_composition/related_works/2023_Yadav_TIES_Merging_Resolving_Interference.pdf`](../model_zoo/muat_lib/m6_multi_edit_composition/related_works/2023_Yadav_TIES_Merging_Resolving_Interference.pdf) (`1.125 MiB`, SHA-256 `828742490193...`) · BibTeX: `yadav2023ties`
- **Plain-English Takeaway:** TIES-Merging identifies two primary causes of quality loss when adding multiple task vectors: redundant small-magnitude parameter noise and sign conflicts across tasks on the same coordinate. Trimming low-magnitude deltas, electing a dominant sign per parameter, and disjointly averaging agreeing coordinates substantially boosts multi-task merging accuracy.
- **How It Connects to MUAT:** Complements `m6_multi_edit_composition` and Wave-5 `#65` (`ResidualSpanRankAndBalancedLoRAGaugeStmt`), contrasting heuristic coordinate-wise sign election in parameter space against MUAT's activation-space orthogonal/ridge composition and sign-anchored balanced LoRA merging.

---

## M7 · Cross-Tree & Cross-Architecture Anchor-Bridge (`m7_cross_tree_bridge`)

See [`../model_zoo/muat_lib/m7_cross_tree_bridge/related_works/README.md`](../model_zoo/muat_lib/m7_cross_tree_bridge/related_works/README.md) (`0` duplicate PDF binaries; links directly to ProbeX/MVProbe/DSProbe in `m1_sensing`, Git Re-Basin in `m2_tokenization_gauge`, and Model Stitching / Platonic Representation Hypothesis in `m3_behavioral_atlas`, paired with MUAT Wave-5 Theorem `#62` `ProbeRankEckartYoungAndAnchorBridgeStmt`).

---

## M8 · Scaling Laws, Compute-Optimal Metrology & Width Transfer (`m8_scaling_metrology`)

### [Kaplan Neural Scaling Laws](../model_zoo/muat_lib/m8_scaling_metrology/related_works/2020_Kaplan_Scaling_Laws_for_Neural_Language_Models.pdf)
- **Full Title:** *Scaling Laws for Neural Language Models*
- **Authors:** Jared Kaplan, Sam McCandlish, Tom Henighan, Tom B. Brown, Benjamin Chess et al. (arXiv 2020)
- **arXiv / Source:** `2001.08361` · Local file: [`model_zoo/muat_lib/m8_scaling_metrology/related_works/2020_Kaplan_Scaling_Laws_for_Neural_Language_Models.pdf`](../model_zoo/muat_lib/m8_scaling_metrology/related_works/2020_Kaplan_Scaling_Laws_for_Neural_Language_Models.pdf) (`2.378 MiB`, SHA-256 `a41bd7877fd1...`) · BibTeX: `kaplan2020scaling`
- **Plain-English Takeaway:** Kaplan et al. demonstrate that cross-entropy test loss of autoregressive Transformers follows smooth power laws over several orders of magnitude in non-embedding parameter count $N$, dataset size $D$, and compute $C$ whenever the other two factors are not bottlenecks. Small-scale power-law exponents reliably forecast large-scale regime behavior and irreducible floors.
- **How It Connects to MUAT:** Anchors `m8_scaling_metrology` and `SCALING_LAW_MEASUREMENT_CONTRACT.md`, motivating our log-log forward-KL / excess-Brier decomposition across subject baseline capacity ($N_{\mathrm{subject}}$), probe query budget ($m, R$), target edit excess KL, and protected drift up `S1-R -> S6 (<= 10M)`.

### [Chinchilla Compute-Optimal Scaling](../model_zoo/muat_lib/m8_scaling_metrology/related_works/2022_Hoffmann_Chinchilla_Training_Compute_Optimal_LLMs.pdf)
- **Full Title:** *Training Compute-Optimal Large Language Models*
- **Authors:** Jordan Hoffmann, Sebastian Borgeaud, Arthur Mensch, Elena Buchatskaya, Trevor Cai et al. (NeurIPS 2022)
- **arXiv / Source:** `2203.15556` · Local file: [`model_zoo/muat_lib/m8_scaling_metrology/related_works/2022_Hoffmann_Chinchilla_Training_Compute_Optimal_LLMs.pdf`](../model_zoo/muat_lib/m8_scaling_metrology/related_works/2022_Hoffmann_Chinchilla_Training_Compute_Optimal_LLMs.pdf) (`5.726 MiB`, SHA-256 `3fd3632a8ef4...`) · BibTeX: `hoffmann2022chinchilla`
- **Plain-English Takeaway:** Chinchilla fits parametric isoFLOP and joint loss surfaces $L(N, D) = E + A N^{-\alpha} + B D^{-\beta}$, showing that prior LLMs were severely under-trained and that parameters $N$ and training tokens $D$ should scale in roughly equal proportion under a fixed compute budget. Accounting for full cosine-schedule horizon and total token exposure is essential to avoid biased scaling-exponent estimates.
- **How It Connects to MUAT:** Directly informs both our `S1-R` equal-exposure teacher controls (`A0..A9` decoupling family count from total token exposure `15.28M` vs. `30.55M`) and `m8_scaling_metrology`'s all-in iso-cost amortization crossover $T^*$ (charging offline teacher calibration + per-edit solver FLOPs/GPU-ms/USD).

### [muP (Maximal Update Parametrization)](../model_zoo/muat_lib/m8_scaling_metrology/related_works/2022_Yang_Tensor_Programs_V_muP_Zero_Shot_Width_Transfer.pdf)
- **Full Title:** *Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer*
- **Authors:** Greg Yang, Edward J. Hu, Igor Babuschkin, Szymon Sidor, Xiaodong Liu et al. (arXiv 2022)
- **arXiv / Source:** `2203.03466` · Local file: [`model_zoo/muat_lib/m8_scaling_metrology/related_works/2022_Yang_Tensor_Programs_V_muP_Zero_Shot_Width_Transfer.pdf`](../model_zoo/muat_lib/m8_scaling_metrology/related_works/2022_Yang_Tensor_Programs_V_muP_Zero_Shot_Width_Transfer.pdf) (`3.048 MiB`, SHA-256 `62d1d70dac7d...`) · BibTeX: `yang2022mup`
- **Plain-English Takeaway:** Tensor Programs V ($\mu$P) derives the unique width-scaling parameterization of initialization variances, layer multipliers, and learning rates under which feature learning remains nontrivial in the infinite-width limit and optimal hyperparameters transfer zero-shot from small proxies to massive models. Unscaled standard parameterizations silently distort effective update magnitudes across widths.
- **How It Connects to MUAT:** Directly inspires Astra's 2x width-clone ridge falsifier (`ap-N9pvvJmNJUSTe9vSCV5vfD`), `Suite W6`, and Wave-5 Theorem `#64` (`WidthInvariantSpectralDampingStmt`), proving that fixed ridge $\lambda_0$ drifts under width cloning whereas scaling feature damping as $k\lambda_0$ (with fixed bias ridge $\lambda_b$) preserves the exact logit-shift operator across widths.
