# M1 · Sensing & Weight/Functional Probing (`m1_sensing`) — Co-Located Related Works

## [ProbeX](2025_Horwitz_ProbeX_Linear_Probing_Weight_Space.pdf)
- **Title:** *Learning on Model Weights using Tree Experts*
- **Authors & Venue:** Eliahu Horwitz et al. (CVPR 2025) · arXiv: `2410.13569` · `9.041 MiB`
- **2-Sentence Takeaway:** ProbeX extracts functional descriptors from black-box or pre-trained neural networks by sending learned probing vectors directly through weight matrices without running full dataset inference. Across large model trees fine-tuned from a shared base checkpoint, simple linear weight probes accurately predict downstream model attributes and task labels.
- **How It Connects to MUAT:** Forms the primary weight-probing baseline in `m1_sensing` (`Prior-Inc-2`) and motivates Wave-5 Theorem `#62` (`ProbeRankEckartYoungAndAnchorBridgeStmt`), which proves both $r$-coordinate subset energy truncation and why unaligned orthogonal hidden rotations break weight-only probes across independent training trees unless repaired by $k$ behavioral anchors.

## [MVProbe](2026_Heo_MVProbe_Multi_View_Probing_Weight_Space.pdf)
- **Title:** *What Linear Probes Miss: Multi-View Probing for Weight-Space Learning*
- **Authors & Venue:** Eunwoo Heo et al. (ICML 2026) · arXiv: `2605.23410` · `2.685 MiB`
- **2-Sentence Takeaway:** MVProbe shows that single linear right-probes of weight matrices miss higher-order singular-spectrum and cross-view interactions between input and output subspaces. Combining complementary multi-view weight and Gram projections substantially improves weight-space property prediction on fine-tuned adapter zoos.
- **How It Connects to MUAT:** Implemented directly in `m1_sensing.extract_probex_mvprobe_dsprobe_views` (`Prior-Inc-2`) to benchmark multi-view weight+Gram sensing against MUAT's keyed behavioral probability packets (`Suite W1`) across same-tree vs. cross-tree subject cohorts.

## [DSProbe / R-DSProbe](2026_Shin_DSProbe_Displacement_Probing_Weight_Space.pdf)
- **Title:** *The Reference Matters: Displacement Probing for Weight-Space Learning*
- **Authors & Venue:** Haechan Shin et al. (2026) · arXiv: `2611.33998` · `1.245 MiB`
- **2-Sentence Takeaway:** DSProbe demonstrates that probing raw fine-tuned weights mixes task-specific updates with large pre-trained base-checkpoint norms, whereas probing the weight displacement $(W - W_{\mathrm{ref}})U$ relative to the shared root isolates the edited signal. Reference-aware displacement probing boosts signal-to-noise across LoRA and fine-tuned trees.
- **How It Connects to MUAT:** Directly parallels MUAT's `Regime E` source-anchored delta formulation ($\theta_{\mathrm{src}} + \Delta\theta$, Wave-2 `#14` `SourceAnchoredDeltaVsSignatureSynthesisFiberStmt`) and is benchmarked as the `displacement_probe` view inside `m1_sensing` (`Prior-Inc-2`).

## [ProbeGen (Deep Linear Probe Generators)](2025_Kahana_Hoshen_ProbeGen_Deep_Linear_Probe_Generators.pdf)
- **Title:** *Deep Linear Probe Generators for Weight Space Learning*
- **Authors & Venue:** Jonathan Kahana et al. (ICLR 2025) · arXiv: `2410.10811` · `2.661 MiB`
- **2-Sentence Takeaway:** ProbeGen shows that unstructured learned weight probes overfit high-dimensional neuron permutation symmetries, and replaces them with a shared deep linear generator module that synthesizes structured low-FLOP probes across layers. Structured probe generation sharply reduces parameter count, compute, and overfitting when predicting model attributes from weights.
- **How It Connects to MUAT:** Connects Hoshen lab's weight-probing framework to `m1_sensing` (`Prior-Inc-2`), showing how structured probe subspaces mirror MUAT's keyed behavioral probe packets (`P_enc_192` and `diag32`) when extracting low-dimensional model descriptors.

## [ProbeLog (Functional Logit-Matching Model Search)](2025_Kahana_Hoshen_ProbeLog_Zero_Shot_Model_Search_from_Weights.pdf)
- **Title:** *Can this Model Also Recognize Dogs? Zero-Shot Model Search from Weights*
- **Authors & Venue:** Jonathan Kahana et al. (TMLR 2025) · arXiv: `2502.09619` · `4.201 MiB`
- **2-Sentence Takeaway:** ProbeLog embeds classification and vision-language models into a shared functional descriptor space by probing weights to predict synthetic/reference logit responses, enabling zero-shot text-to-model retrieval across large model repositories. Matching functional logit signatures bridges weight-space probing directly to input-output behavioral semantics.
- **How It Connects to MUAT:** Provides the direct Hoshen-lab functional-probing counterpart to MUAT's keyed prompt-packet sensing (`m1_sensing`, Wave-4 `#26` `KeyedPanelRecoveryUnkeyedAmbiguityAndUnseenMassMinimaxStmt`), where canonical keyed probability panels identify behavioral coordinates across MLP, GRU, and Transformer subjects.

## [CKA (Centered Kernel Alignment)](2019_Kornblith_CKA_Similarity_of_Neural_Network_Representations.pdf)
- **Title:** *Similarity of Neural Network Representations Revisited*
- **Authors & Venue:** Simon Kornblith et al. (ICML 2019) · arXiv: `1905.00414` · `1.92 MiB`
- **2-Sentence Takeaway:** Centered Kernel Alignment (CKA) measures representation similarity between layers of different widths or random seeds via normalized Hilbert-Schmidt inner products of centered activation Gram matrices. Unlike CCA, linear CKA is invariant to orthogonal transformations and isotropic scaling while reliably matching corresponding layers across seeds.
- **How It Connects to MUAT:** Serves as the passive Gram baseline in `M6-02A` `Suite P4` (`0.0761` MAE vs. `0.0359` for MUAT Active Causal Lottery) and motivates Wave-2 Theorem `#17` (`PassiveCleanGramIsometricHydraBlindnessStmt`), proving passive clean Gram matrices cannot distinguish isometric Hydra routing mechanisms that active knockouts separate.
