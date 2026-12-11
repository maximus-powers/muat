# M5 · Weight Compilation Engine, Nullspace Editing & HyperNetworks (`m5_compilation_engine`) — Co-Located Related Works

## [MEMIT](2023_Meng_MEMIT_Mass_Editing_Memory_in_a_Transformer.pdf)
- **Title:** *Mass-Editing Memory in a Transformer*
- **Authors & Venue:** Kevin Meng et al. (ICLR 2023) · arXiv: `2210.07229` · `2.689 MiB`
- **2-Sentence Takeaway:** MEMIT generalizes ROME from single rank-one edits to thousands of simultaneous factual updates by distributing residual target shifts across multiple critical MLP layers via a normal-equation covariance solve. Spreading updates across layers prevents single-matrix norm explosion and preserves fluency far beyond single-edit methods.
- **How It Connects to MUAT:** Parallels `m5_compilation_engine`'s closed-form ridge normal equations (`solve_dual_gram_ridge_head`, which uses the `0.28125 MiB` `192 x 192` FP64 dual Gram $(H H^\top + \lambda I)$ proven equivalent at arbitrary width $d$ by Wave-5 Theorem `#64` `WidthInvariantSpectralDampingStmt`).

## [AlphaEdit](2025_Fang_AlphaEdit_Null_Space_Constrained_Knowledge_Editing.pdf)
- **Title:** *AlphaEdit: Null-Space Constrained Knowledge Editing for Language Models*
- **Authors & Venue:** Junfeng Fang et al. (ICLR 2025) · arXiv: `2410.02355` · `16.594 MiB`
- **2-Sentence Takeaway:** AlphaEdit projects weight updates directly onto the nullspace of preserved knowledge activations before solving the target editing objective, guaranteeing zero first-order perturbation on protected anchor keys without expensive covariance inversion at every step. This dramatically reduces catastrophic forgetting during sequential lifelong model editing.
- **How It Connects to MUAT:** Implemented head-to-head in `m5_compilation_engine.solve_alphaedit_nullspace_update` (`Prior-Inc-3`) and formalized by Wave-5 Theorem `#63` (`AlphaEditNullspaceCapacityWallStmt`), which proves both exact $(M P) H_{\mathrm{prot}} = 0$ invariance and the sharp $p + B > d$ hard-nullspace capacity wall where damped dual-Gram ridge gracefully trades tiny protected drift for target feasibility.

## [Text-to-LoRA](2025_SakanaAI_Text_to_LoRA_Instant_Transformer_Adaption.pdf)
- **Title:** *Text-to-LoRA: Instant Transformer Adaption*
- **Authors & Venue:** Rujikorn Charakorn et al. (Sakana AI (2025)) · arXiv: `2506.06105` · `1.032 MiB`
- **2-Sentence Takeaway:** Text-to-LoRA trains a hypernetwork conditioned on natural-language task descriptions to emit ready-to-use LoRA adapter weights for an LLM in a single forward pass, bypassing per-task gradient fine-tuning. Training the hypernetwork via end-to-end task loss outperforms matching raw pre-trained LoRA factor tensors whose internal basis gauge varies across adapters.
- **How It Connects to MUAT:** Directly motivates `Prior-Inc-4` and Wave-5 Theorem `#65` (`ResidualSpanRankAndBalancedLoRAGaugeStmt`), proving both the $\mathrm{rank}(\Delta Y_{\mathrm{req}}) \le r$ LoRA expressivity bound and the exact $1 + (s_l - 1)^2/(4 s_l)$ factor-averaging distortion eliminated by MUAT's sign-anchored balanced SVD gauge ($B^\top B = A A^\top = \Sigma$).

## [HyperNetworks](2017_Ha_Dai_Le_HyperNetworks.pdf)
- **Title:** *HyperNetworks*
- **Authors & Venue:** David Ha et al. (ICLR 2017) · arXiv: `1609.09106` · `2.981 MiB`
- **2-Sentence Takeaway:** HyperNetworks introduce a smaller auxiliary network that generates the weight matrices of a larger target network (such as a deep CNN or recurrent network) from low-dimensional layer/step embeddings. Parameterizing weight generation through low-dimensional embeddings enables dynamic weight sharing and compact conditional adaptation.
- **How It Connects to MUAT:** Represents the classical `Regime S` / global hyperdecoder paradigm tested in `Suite P2`, `Suite W2` (`OBS-021`), and Astra's `10`-cell FP32 memory inventory (`950.6 MiB` global rank-24 hyperdecoder at `10M` vs. `11.0 KiB` for MUAT's closed-form local-frame head delta).

## [p-diff (Neural Network Diffusion)](2024_Wang_p_diff_Neural_Network_Diffusion.pdf)
- **Title:** *Neural Network Diffusion*
- **Authors & Venue:** Kai Wang et al. (arXiv 2024) · arXiv: `2402.13144` · `2.28 MiB`
- **2-Sentence Takeaway:** Neural Network Diffusion (p-diff) trains a latent diffusion model over autoencoder-compressed subsets of fine-tuned network parameters (such as normalization or low-dimensional layers) to synthesize high-performing weights from random noise. Restricting diffusion to a narrow, aligned checkpoint lineage avoids the gauge explosion of full-network weight synthesis.
- **How It Connects to MUAT:** Corroborates MUAT's empirical `Regime S` vs. `Regime E` boundary (`OBS-021`, `OBS-022`): weight generation succeeds inside a single aligned checkpoint frame or readout subspace, whereas cross-lineage full-weight synthesis collapses without local activation-frame grounding.
