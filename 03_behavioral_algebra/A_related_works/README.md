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

A scaling law for aggregate loss leaves individual preferences undetermined. A secant treats changes in aligned responses as a local vector field along the observed size trajectory. The [secant bound](../B_theory/README.md) requires alignment with the unknown remaining displacement. The [held-out comparison](../E_empirical_large_experiments/cross_family_llm_synthesis/results/heldout.md) tests a validation-based forecast against temperature scaling.

## How the comparison uses prior work

[HNSW](https://arxiv.org/abs/1603.09320) supplies the graph search implemented by [FAISS](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes). [Hubness](https://www.jmlr.org/papers/v11/radovanovic10a.html) concerns how frequently individual points appear as neighbors. The [power-law atlas](../D_reproduced_medium_experiments/non_diluting_pareto_consensus_under_wild_pollution/results/heldout_report.md) measures that skew and compares raw search with a bundle of centering, deduplication, adaptive expansion and raw cosine reranking. The comparison cannot isolate centering alone.
