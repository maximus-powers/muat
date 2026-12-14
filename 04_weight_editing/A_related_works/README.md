# Localizing and editing factual associations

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

## Which change was responsible?

[EvoEdit](https://arxiv.org/abs/2510.13851) adapts protected directions over successive edits. To evaluate an adaptive refresh signal, match the number of refreshes and vary their timing across several orders of the same requests.

[Ok and Lee](https://arxiv.org/abs/2611.22055) delete individual rows in an explicit fact table. Distinguish removing one stored update from refitting the remaining requests, which can redistribute their contributions. Test the intended change, consequences on related facts and damage to unrelated responses separately. [Goworek et al.](https://arxiv.org/abs/2611.21449) motivate layout controls and [Hennara et al.](https://arxiv.org/abs/2611.39858) motivate private outcome tests that separate a change of readout from a change of skill.

## A discriminating experiment

For the measured linearization $J$, the pullback form has kernel exactly $\ker J$. A direction can be invisible to the selected measurements even with trivial gauge symmetry. Preserving the bank therefore needs an independent behavioral check. [Pullback kernel and counterexample](../../01_foundations/B_theory/ClassicalGeometry/Pullback.lean) · [Rank-one inverse formula](../../01_foundations/B_theory/ClassicalGeometry/Kernel.lean)

Freeze an estimation bank and keep an independent preservation bank, paraphrases and logically dependent questions. Replay the same edit sequence in multiple orders at the same rank and regularization. Compare frozen covariance, refreshed covariance and a batch refit. Measure solver residual, update norm, actual held-out drift and prior edit retention by lag and domain. Pooling across domains can hide the cost of preserving a less represented group.

## Local reading copies

- [Locating and Editing Factual Associations in GPT](2022_Meng_ROME_Locating_and_Editing_Factual_Associations_GPT.pdf)
- [AlphaEdit: Null-Space Constrained Knowledge Editing for Language Models](2025_Fang_AlphaEdit_Null_Space_Constrained_Knowledge_Editing.pdf)

The [archived PDF](2024_Cohen_Ripple_Effects.pdf) is the unmodified paper by Roi Cohen, Eden Biran, Ori Yoran, Amir Globerson, Mor Geva (2024), *Evaluating the Ripple Effects of Knowledge Editing in Language Models*, Transactions of the Association for Computational Linguistics. [Publication record](https://aclanthology.org/2024.tacl-1.16/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
