# M6 · Multi-Edit Composition & Model Merging (`m6_multi_edit_composition`) — Co-Located Related Works

## [Task Arithmetic](2023_Ilharco_Editing_Models_with_Task_Arithmetic.pdf)
- **Title:** *Editing Models with Task Arithmetic*
- **Authors & Venue:** Gabriel Ilharco et al. (ICLR 2023) · arXiv: `2212.04089` · `7.404 MiB`
- **2-Sentence Takeaway:** Task Arithmetic defines 'task vectors' as the weight-space difference $\tau_t = \theta_t - \theta_{\mathrm{pre}}$ between fine-tuned and pre-trained models, showing that adding, negating, or scaling task vectors composes, forgets, or transfers capabilities when models share a single pre-trained initialization. Multi-task performance degrades when task vectors have high parameter interference or come from distinct seeds.
- **How It Connects to MUAT:** Forms the linear multi-edit baseline in `m6_multi_edit_composition` (`M6-01` `Exp #1` & `Exp #2B`, `C1-E` continuous within-wing scaling slope `1.0064`), while motivating source-denominator `g9` sibling retention (`Wave-4` `#24`) and sequential nullspace/ridge composition (`Prior-Inc-3`).

## [TIES-Merging](2023_Yadav_TIES_Merging_Resolving_Interference.pdf)
- **Title:** *TIES-Merging: Resolving Interference When Merging Models*
- **Authors & Venue:** Prateek Yadav et al. (NeurIPS 2023) · arXiv: `2306.01708` · `1.125 MiB`
- **2-Sentence Takeaway:** TIES-Merging identifies two primary causes of quality loss when adding multiple task vectors: redundant small-magnitude parameter noise and sign conflicts across tasks on the same coordinate. Trimming low-magnitude deltas, electing a dominant sign per parameter, and disjointly averaging agreeing coordinates substantially boosts multi-task merging accuracy.
- **How It Connects to MUAT:** Complements `m6_multi_edit_composition` and Wave-5 `#65` (`ResidualSpanRankAndBalancedLoRAGaugeStmt`), contrasting heuristic coordinate-wise sign election in parameter space against MUAT's activation-space orthogonal/ridge composition and sign-anchored balanced LoRA merging.
