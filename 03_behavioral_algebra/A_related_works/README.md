# Which operations survive a change of model family?

A revealed preference compares outcomes under a specified choice set. A panel of such comparisons induces behavioral equivalence only on the recorded questions. A linear opinion pool averages aligned probabilities, while a logarithmic pool normalizes a weighted geometric mean. Both operate on functions. A single receiver must still learn the pooled responses.



[Contrastive Decoding, Li et al. (2023)](https://arxiv.org/abs/2210.15097) subtracts amateur from expert log probabilities among plausible continuations. Both models participate at inference. [Task Arithmetic, Ilharco et al. (2023)](https://arxiv.org/abs/2212.04089) adds or subtracts fine-tuning deltas. [TIES, Yadav et al. (2023)](https://arxiv.org/abs/2306.01708) trims small deltas and resolves conflicting signs. [Model Soups](https://arxiv.org/abs/2203.05482) averages compatible fine-tunes. [ADAPT](https://arxiv.org/abs/2608.22854) transfers a distillation delta across post-trained variants as an initialization.

These weight operations require corresponding tensor entries. A shared initialization lineage and tokenizer supply the usual alignment for whole language models. Independently trained units may be permuted, and equal row indices may denote different tokens. [Git Re-Basin](https://arxiv.org/abs/2209.04836) addresses some hidden permutations. It supplies no vocabulary correspondence.

[AlphaEdit](https://arxiv.org/abs/2410.02355) constrains updates using the nullspace of preserved keys. For a bank with key columns $C$, a soft Tikhonov alternative to hard nullspace projection right-multiplies an update by $I-C(C^\top C+\lambda I)^{-1}C^\top$ for $\lambda>0$. This attenuates directions continuously and allows leakage. Test [retention](../../04_weight_decoding/A_related_works/README.md) on independent keys and unrelated tasks.

For population steering, define tokenizer-agnostic coordinates by prompt bytes, continuation spans, boundaries and a common scoring rule. Two token sequences can decode to the same bytes. A single tokenization can therefore miss part of an event's probability. [Phan, Khisti and Ullrich](https://arxiv.org/abs/2512.14954) study cross-tokenizer likelihood scoring. For a fixed list of alternatives, compose centered log probabilities and normalize the result with softmax. Freeze the panel target $z^\star$ and compile it into one standalone receiver. Three hypotheses follow.

- **Subspace Pareto specialist synthesis.** Partition the profile into task subspaces. For each, take the validation winner only if it clears a competence margin. Check the combined receiver against floors on protected tasks. Compare each task against the best single model, a same-backbone merge and an aligned logit ensemble. A higher average can conceal a dominated solution.
- **Cross-scale secant extrapolation.** On an equally spaced log-size grid, extrapolate from $A,B$ to $z_B+(\gamma-1)(z_B-z_A)$ with $\gamma>1$. Use a third smaller model to estimate curvature from successive validation secants. Clamp $\gamma$ to limit the estimated quadratic correction. This diagnostic cannot bound unknown higher derivatives. Compare with normalized $p_B^{1/\tau}$. Temperature can change confidence while preserving rank.
- **Cross-family behavioral analogy and subtraction.** Transfer a contrast as $z_C+(z_B-z_A)$ or remove it as $z_C-(z_B-z_A)$. Shuffle the paired spans and reverse the contrast. Score the intended change and collateral drift separately. A valid arithmetic expression may lie outside the receiver's attainable behaviors.


## Scaling trajectories

A scaling law for aggregate loss leaves individual preferences undetermined. A secant treats changes in aligned responses as a local vector field along the observed size trajectory. The [secant bound](../B_theory/README.md) requires alignment with the unknown remaining displacement. The [held-out comparison](../E_empirical_large_experiments/cross_family_llm_synthesis/results/heldout.json) tests a validation-based forecast against temperature scaling.

## Baselines and boundary tests

These are reproduction specifications. Each comparison starts with the published checkpoints, data split, metric and budget. Record the code revision and checkpoint hashes before running the baseline. The SHA-256 values identify the local reading copies.

### [Task arithmetic](2023_Ilharco_Task_Arithmetic.pdf)

[arXiv 2212.04089v3](https://arxiv.org/abs/2212.04089v3) | SHA-256 `6d8bb9f18b58f6cafae018139746afc90023be5dc18586b665863db5028c4191`

Subtract a shared initialization from each fine-tuned checkpoint and add scaled signed differences back to the base.

- **Baseline.** Use the eight CLIP image tasks with a common ViT-B/32 base. Compare summed task vectors with individual models on normalized accuracy.
- **MUAT test.** Compose the corresponding response differences and compare task gains and control-task drift when donors no longer share a base.

### [TIES-Merging](2023_Yadav_TIES_Merging.pdf)

[arXiv 2306.01708v2](https://arxiv.org/abs/2306.01708v2) | SHA-256 `828742490193a58a3be52c339318f341e7eafced2ffa919d8e45e0ffeebaeb6f`

Trim small deltas, elect a sign per coordinate and average only agreeing entries.

- **Baseline.** Merge the paper's ViT-B/32 specialists at fixed retained density. Report mean task accuracy against simple averaging and task arithmetic.
- **MUAT test.** Move sign election to aligned response coordinates and ablate trimming and sign filtering separately.

### [DARE](2024_Yu_DARE_Super_Mario.pdf)

[arXiv 2311.03099v3](https://arxiv.org/abs/2311.03099v3) | SHA-256 `f300e38562a512df838c88a731ccb846bbddbf086df98ed358d174ba9220f395`

Independently drop fine-tuning deltas with probability p and divide survivors by 1 - p to preserve the expected update.

- **Baseline.** Sweep the drop rate on WizardMath-13B and measure GSM8K accuracy with and without rescaling at each density.
- **MUAT test.** Compare update variance with response variance over masks. Test where unbiased weights cease to preserve behavior.

The source PDF exceeded 40 MB (original SHA-256 `2072d68a55aa86280b47f55523781a17e70029aecf9bef23dc6e6b22ab6c175f`). Lossless JPEG entropy recoding preserved decoded pixels and extracted text.

### [DELLA-Merging](2024_Deep_DELLA_Merging.pdf)

[arXiv 2406.11617v1](https://arxiv.org/abs/2406.11617v1) | SHA-256 `215481a399781e94508c91b43389e1381a8e513b75058549a00fc8997f839430`

Rank magnitudes within rows, drop small changes more often and rescale by survival probability before resolving sign conflicts.

- **Baseline.** Merge homologous instruction, math and code models. Match DARE density and report AlpacaEval, GSM8K and MBPP separately.
- **MUAT test.** Replace magnitude ranks with probe sensitivity ranks, holding sparsity, sign rules and random seeds fixed.

### [Model Stock](2024_Jang_Model_Stock.pdf)

[arXiv 2403.19522v2](https://arxiv.org/abs/2403.19522v2) | SHA-256 `babebd14a8d47f9dd7d6b906e0e04c1490cc0901220c8a02350c96dffc1af28d`

Use the angle between two fine-tuning displacements to interpolate their midpoint toward the pretrained weights layer by layer.

- **Baseline.** Start two CLIP fine-tunes from the same checkpoint. Compare ImageNet top-1 and mean accuracy on five shifts with uniform averaging.
- **MUAT test.** Estimate the angle in shared response space. Measure sensitivity to nearly parallel updates and unrelated bases.

### [FuseLLM](2024_Wan_FuseLLM.pdf)

[arXiv 2401.10491v2](https://arxiv.org/abs/2401.10491v2) | SHA-256 `abb2af0f65b8c1d03dc2abba57f3952308d805cf7c3ee44ab7d3e5522c2b915e`

Align token distributions across vocabularies and combine teacher predictions using cross-entropy against the observed text.

- **Baseline.** Use Llama-2, MPT and OpenLLaMA with the MinCE rule. Compare target perplexity and reasoning accuracy with continued training at the same token budget.
- **MUAT test.** Hold text and compute fixed while replacing token alignment with common byte spans. Track errors at tokenizer boundaries.

### [FuseChat](2024_Wan_FuseChat.pdf)

[arXiv 2408.07990v1](https://arxiv.org/abs/2408.07990v1) | SHA-256 `9fdebc96a550289f1a86aeb2145edd638f14d3540beaaa5c8b897915dac19bb8`

Align tokens by co-occurrence, distill model pairs into a common architecture, then weight merges by parameter movement.

- **Baseline.** Recreate the six-source chat fusion into a 7B receiver and compare MT-Bench and AlpacaEval 2.0 against the pairwise students.
- **MUAT test.** Compare one behavioral target with pairwise distillation plus merging under equal training budgets. Check rare dialogue skills separately.

### [Evolutionary model merging](2025_Akiba_Evolutionary_Model_Merging.pdf)

[arXiv 2403.13187v2](https://arxiv.org/abs/2403.13187v2) | SHA-256 `a47b5814b2039b7d8311ba4a642720032f2ccdf3fef5e91c8204b052b72e75b8`

Evolutionary search optimizes parameter mixing coefficients or the order of model layers against task fitness.

- **Baseline.** Repeat the Japanese math experiment with the published parent models and search budget. Report Japanese MGSM accuracy for parameter and layer search.
- **MUAT test.** Search over behavioral mixtures at the same evaluation cost. Reserve unseen problems to measure selection bias.

## How the comparison uses prior work

[HNSW](https://arxiv.org/abs/1603.09320) supplies the graph search implemented by [FAISS](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes). [Hubness](https://www.jmlr.org/papers/v11/radovanovic10a.html) concerns how frequently individual points appear as neighbors. The [power-law atlas](../D_reproduced_medium_experiments/non_diluting_pareto_consensus_under_wild_pollution/results/heldout_report.md) measures that skew and compares raw search with a bundle of centering, deduplication, adaptive expansion and raw cosine reranking. The comparison cannot isolate centering alone.

## When should a specialist contribute?

Static task arithmetic gives every token the same mixture. The following comparisons change where or how the mixture is chosen.

- [MergeKit](2024_Goddard_MergeKit.pdf), Goddard et al. (EMNLP 2024). The `mergekit-moe` baseline assembles whole feed-forward networks after training. Compare its prompt-based gate with a fixed sum. [arXiv 2403.13257](https://arxiv.org/abs/2403.13257) | SHA-256 `f2525e013243da2f56ad3c3d24c1d065e68188a6171d4bc3925e1b4d6d450d53`
- [PHATGOOSE](2024_Muqeeth_PHATGOOSE.pdf), Muqeeth, Liu, Liu and Raffel ([ICML 2024](https://proceedings.mlr.press/v235/muqeeth24a.html)). Each specialist learns a post-hoc gate for tokenwise adapter selection. An activation-centroid cosine gate isolates a simpler alternative without fitting those gates. [arXiv 2402.05859](https://arxiv.org/abs/2402.05859) | SHA-256 `b91118a2b5d9e82eae05a3130abad77123e4a9a499d1c5284b09d40caac3d343`
- [Branch-Train-MiX](2024_Sukhbaatar_Branch_Train_MiX.pdf), Sukhbaatar et al. (COLM 2024). BTX trains branches separately, combines their FFNs and continues training the mixture. Charge the joint training budget separately. [arXiv 2403.07816](https://arxiv.org/abs/2403.07816) | SHA-256 `d62a19a34b4c1073c61c10d708b52b08f1f47172a965e893eaee7b6581efd195`

The proposed [compilation comparison](../../04_weight_decoding/A_related_works/README.md#how-small-can-a-routed-edit-be) routes gauge-aligned, curvature-weighted residual atoms. Test whether pass-through null sinks protect unrelated prose at matched expert width, depth and token budget. A shuffled gate controls for incidental specialization.
