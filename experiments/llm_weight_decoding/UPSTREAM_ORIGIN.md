# Upstream origin of the baseline algorithms

The merging baselines, the probe baseline and the weight-statistics baseline
in this directory are clean-room re-implementations written from the
published algorithm descriptions. No source code was copied from the
reference repositories listed below, so their licenses do not apply to these
files; the links are given so reviewers can compare behavior. Please cite
the original papers when using these baselines.

## Full-rank merging baselines (`baselines.py`)

| Method | Paper | Reference code |
|---|---|---|
| Task Arithmetic | Ilharco, Ribeiro, Wortsman, Gururangan, Schmidt, Hajishirzi, Farhadi. *Editing Models with Task Arithmetic.* ICLR 2023. arXiv:2212.04089 | https://github.com/mlfoundations/task_vectors |
| TIES-Merging | Yadav, Tam, Choshen, Raffel, Bansal. *TIES-Merging: Resolving Interference When Merging Models.* NeurIPS 2023. arXiv:2306.01708 | https://github.com/prateeksr/ties-merging |
| DARE | Yu, Yu, Yu, Huang, Li. *Language Models are Super Mario: Absorbing Abilities from Homologous Models as a Free Lunch.* ICML 2024. arXiv:2311.03099 | https://github.com/yule-BUAA/MergeLM |
| RegMean | Jin, Ren, Preotiuc-Pietro, Cheng. *Dataless Knowledge Fusion by Merging Weights of Language Models.* ICLR 2023. arXiv:2212.09849 | https://github.com/bloomberg/dataless-model-merging |

Algorithms as implemented, per tensor, with `delta_k = W_k - W0`:

* **Task Arithmetic:** `lam * sum_k delta_k`.
* **TIES-Merging:** keep the top `density` fraction of each `delta_k` by
  magnitude; elect the sign of `sum_k trimmed_k` per entry; average the
  trimmed entries whose sign agrees with the elected sign (entries with no
  agreeing value, including a zero elected sign, stay zero); multiply by
  `lam`.
* **DARE:** zero each entry with probability `p`, rescale survivors by
  `1 / (1 - p)`. DARE-TIES applies DARE to each delta and then TIES.
* **RegMean:** for a linear layer `y = W x` with input second moment `G_k`
  of model `k` on the same prompts,
  `W* = (sum_k W_k G~_k) (sum_k G~_k)^{-1}`, with
  `G~ = alpha * G + (1 - alpha) * diag(G)` (the paper's off-diagonal
  scaling). Non-linear tensors (RMSNorm scales, biases) are averaged, as in
  the paper. The solve is an FP64 Cholesky with a relative jitter of 1e-6.

All four run without any rank truncation. Their hyper-parameters are chosen
on dev items only (14 configurations in total, see `baseline_grid`).

## Weight-space probe baselines (`capability.py`)

* **ProbeX:** Horwitz, Cavia, Kahana, Hoshen. *Learning on Model Weights using Tree
  Experts.* CVPR 2025. arXiv:2410.13569. Implemented as learned probes `U`
  applied to one weight matrix, `head(relu(V^T (W U)))`, trained with AdamW;
  weight decay is chosen by the same leave-one-lineage-out search used for
  every ridge family.
* **Weight statistics:** Unterthiner, Keysers, Gelly, Bousquet, Tolstikhin.
  *Predicting Neural Network Accuracy from Weights.* arXiv:2002.11448.
  Implemented as mean, standard deviation and five quantiles of each weight
  matrix and of its delta at one layer.
* **DSProbe** is not reproduced here: no reference specification was
  available to check an implementation against, so its slot is left out of
  the comparison rather than approximated.

## Other published components

* Simplex projection: Duchi, Shalev-Shwartz, Singer, Chandra. *Efficient
  Projections onto the l1-Ball for Learning in High Dimensions.* ICML 2008.
* The ten panel benchmarks are loaded from their public Hugging Face
  releases (LiveCodeBench, HumanEval, MBPP, MATH-500, TheoremQA, GSM8K,
  BIG-Bench Hard, IFEval, MMLU-Pro, ARC-Challenge) under their own licenses;
  IFEval is scored with the instruction registry shipped in
  EleutherAI's `lm-evaluation-harness`.
