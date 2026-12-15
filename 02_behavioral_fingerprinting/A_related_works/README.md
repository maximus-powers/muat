# Which observations identify a model?

Two subjects can agree on every item in a probe bank and disagree on the next input. A useful fingerprint names the behaviors it should distinguish, the information it reads (outputs, activations or parameters), and its query cost. The author’s original research plan screened signatures with inexpensive label classification before attempting model modification. The ProbeX reproduction provides a weight-based comparator. [Original plan](https://github.com/maximus-powers/muat/blob/b8d7d52/readme.md) · [ProbeX reproduction](../D_reproduced_medium_experiments/probex/)

## Mathematical foundations and statistical design

- J. Kiefer, J. Wolfowitz (1960). *The Equivalence of Two Extremum Problems*. Canadian Journal of Mathematics. For a specified regression design, the equivalence theorem connects maximizing the information determinant with minimizing worst-case prediction variance. State the feature and noise models before choosing that criterion. [Source](https://doi.org/10.4153/CJM-1960-030-4)
- Dana Angluin (1987). *Learning Regular Sets from Queries and Counterexamples*. Information and Computation. The learner can ask membership queries and receive counterexamples to proposed automata. A benchmark usually lacks that equivalence oracle. Compare active and fixed query policies with identical feedback. [Source](https://doi.org/10.1016/0890-5401(87)90052-6)
- Peter H. Schönemann (1966). *A Generalized Solution of the Orthogonal Procrustes Problem*. Psychometrika. Orthogonal alignment fits a change of coordinates to paired observations. Fit on training anchors and measure distance on independent matched pairs. [Source](https://doi.org/10.1007/BF02289451)
- Cynthia Dwork, Vitaly Feldman, Moritz Hardt, Toniann Pitassi, Omer Reingold, Aaron Roth (2015). *The Reusable Holdout: Preserving Validity in Adaptive Data Analysis*. Science. Adaptive reuse of a holdout changes its inferential role. Keep probe selection and model selection independent of the final test. [Source](https://doi.org/10.1126/science.aaa9375)

## Modern representation geometry and probing

- Simon Kornblith, Mohammad Norouzi, Honglak Lee, Geoffrey Hinton (2019). *Similarity of Neural Network Representations Revisited*. ICML. CKA compares centered similarity matrices on the same examples. Specify the kernel and the transformations the comparison should preserve. [Source](https://proceedings.mlr.press/v97/kornblith19a.html)
- Alex H. Williams, Erin Kunz, Simon Kornblith, Scott W. Linderman (2021). *Generalized Shape Metrics on Neural Representations*. NeurIPS. The allowed coordinate transformations determine the geometry of representational comparison. Choose the group before observing which distance best predicts the labels. [Source](https://papers.neurips.cc/paper_files/paper/2021/hash/252a3dbaeb32e7690242ad3b556e626b-Abstract.html)
- Luca Moschella, Valentino Maiorca, Marco Fumero, Antonio Norelli, Francesco Locatello, Emanuele Rodolà (2023). *Relative Representations Enable Zero-Shot Latent Space Communication*. ICLR. Relative coordinates express examples by similarity to shared anchors. Permuting anchor correspondences gives a negative control. [Source](https://arxiv.org/abs/2209.15430)
- Eliahu Horwitz, Bar Cavia, Jonathan Kahana, Yedid Hoshen (2025). *Learning on Model Weights using Tree Experts*. CVPR. ProbeX learns from models sharing a trained ancestor. Hold out entire lineages as well as fine-tunes to distinguish within-family interpolation from transfer. [Source](https://openaccess.thecvf.com/content/CVPR2025/html/Horwitz_Learning_on_Model_Weights_using_Tree_Experts_CVPR_2025_paper.html)
- Jonathan Kahana, Eliahu Horwitz, Imri Shuval, Yedid Hoshen (2025). *Deep Linear Probe Generators for Weight Space Learning*. ICLR. A deep linear generator shares parameters across probes. Compare independent probes with the same parameter and evaluation budgets. [Source](https://proceedings.iclr.cc/paper_files/paper/2025/hash/2aab8a76c7e761b66eccaca0927787de-Abstract-Conference.html)
- Jonathan Kahana, Or Nathan, Eliahu Horwitz, Yedid Hoshen (2025). *Can this Model Also Recognize Dogs? Zero-Shot Model Search from Weights*. arXiv:2502.09619. ProbeLog retrieves candidate models by concept. Measure ranking on held-out queries independently of whole-model classification. [Source](https://arxiv.org/abs/2502.09619)
- Eunwoo Heo, Kyeongkook Seo, Jaejun Yoo (2026). *What Linear Probes Miss: Multi-View Probing for Weight-Space Learning*. ICML. Multiple views access different weight responses. Add each view at a fixed total budget, then repeat with one view withheld. [Source](https://proceedings.mlr.press/v306/heo26a.html)
- Haechan Shin, Hoonki Lee, Jungwoon Kang, Wooyeol Baek, Sangyeob Kim, Jongyoo Kim (2026). *The Reference Matters: Displacement Probing for Weight-Space Learning*. arXiv:2611.33998. Displacement probes depend on a reference checkpoint. Compare the true ancestor, an unrelated matched ancestor and the raw weights. [Source](https://arxiv.org/abs/2611.33998)
- Yangjun Ruan, Chris J. Maddison, Tatsunori Hashimoto (2024). *Observational Scaling Laws and the Predictability of Language Model Performance*. NeurIPS. Correlations among benchmark scores predict additional capabilities. Report errors separately for held-out families and tasks. [Source](https://proceedings.neurips.cc/paper_files/paper/2024/hash/1cded4f97cf5f01a284c574110b7e3b9-Abstract-Conference.html)
- Felipe Maia Polo, Lucas Weber, Leshem Choshen, Yuekai Sun, Gongjun Xu, Mikhail Yurochkin (2024). *tinyBenchmarks: Evaluating LLMs with Fewer Examples*. ICML. Curated subsets estimate full benchmark scores. Compare curated, random and adaptively chosen subsets at equal item budgets. [Source](https://proceedings.mlr.press/v235/maia-polo24a.html)

## Cross-disciplinary comparisons

- Nikolaus Kriegeskorte, Marieke Mur, Peter Bandettini (2008). *Representational Similarity Analysis – Connecting the Branches of Systems Neuroscience*. Frontiers in Systems Neuroscience. Representational dissimilarity matrices compare responses to shared stimuli across systems. The stimulus bank and response metric determine what can be compared. [Source](https://doi.org/10.3389/neuro.06.004.2008)
- James V. Haxby, J. Swaroop Guntupalli, Andrew C. Connolly, Yaroslav O. Halchenko, Bryan R. Conroy, M. Ida Gobbini, Michael Hanke, Peter J. Ramadge (2011). *A Common, High-Dimensional Model of the Representational Space in Human Ventral Temporal Cortex*. Neuron. Hyperalignment aligns individuals using responses to a shared stimulus sequence. Fit the alignment on one set of inputs and test on another. [Source](https://doi.org/10.1016/j.neuron.2011.08.026)
- Hsin-Yuan Huang, Richard Kueng, John Preskill (2020). *Predicting Many Properties of a Quantum System from Very Few Measurements*. Nature Physics. Classical shadows estimate prespecified observables from randomized quantum measurements. Their error bounds depend on the measurement channel and shadow norm. The experimental analogy is testing how many held-out summaries a fixed fingerprint can support. [Source](https://doi.org/10.1038/s41567-020-0932-7)

## Fingerprints and the cost of observing a model

[Harb et al.](https://arxiv.org/abs/2002.11833) learn states whose action distributions identify useful policy features. [Herrmann et al.](https://proceedings.mlr.press/v235/herrmann24a.html) compare fixed and interactive queries to recurrent networks and train a shared emulator. Test both on the same unseen subjects, with a fixed query budget and a separate imitation panel.

[Sarangi et al.](https://arxiv.org/abs/2609.33901) separate identifying an analytic function from recovering parameters with all-layer activations. The latter uses assumptions on injectivity, coordinates and rank. Record whether the panel returns labels, logits, hidden activations or matrix responses.

For the atlas, compare [EmbedLLM](https://arxiv.org/abs/2410.02223), [LOCUS](https://arxiv.org/abs/2601.21082) and [BULLPEN](https://arxiv.org/abs/2610.41375) on the same family split. Count model calls and generated tokens and disclose which methods see correct answers. Freeze the choice of panel before testing on a new family.

## A discriminating experiment

For distance-valued anchors, an anchor within $h$ of a subject and panel discrepancy at most $\delta$ imply a subject distance at most $\delta+2h$. Applying this bound to a learned fingerprint requires a distance interpretation and a coverage estimate. [Finite-probe theorem and sharp example](../../01_foundations/B_theory/ClassicalGeometry/Probes.lean)

Freeze the capability labels and lineage split. Use independent examples for probe fitting, calibration and final evaluation. Compare random, coverage-based, design-based and adaptive selection at equal subject forward passes, including selection-time queries. Alongside average accuracy, report the largest held-out behavioral gap between pairs with indistinguishable signatures. Repeat under function-preserving hidden-unit permutations and different quantizations with the output-label correspondence fixed.

## Local reading copies

- [Similarity of Neural Network Representations Revisited](2019_Kornblith_CKA_Similarity_of_Neural_Network_Representations.pdf)
- [Learning on Model Weights using Tree Experts](2025_Horwitz_ProbeX_Linear_Probing_Weight_Space.pdf)
- [Deep Linear Probe Generators for Weight Space Learning](2025_Kahana_Hoshen_ProbeGen_Deep_Linear_Probe_Generators.pdf)
- [Can this Model Also Recognize Dogs? Zero-Shot Model Search from Weights](2025_Kahana_Hoshen_ProbeLog_Zero_Shot_Model_Search_from_Weights.pdf)
- [What Linear Probes Miss: Multi-View Probing for Weight-Space Learning](2026_Heo_MVProbe_Multi_View_Probing_Weight_Space.pdf)
- [The Reference Matters: Displacement Probing for Weight-Space Learning](2026_Shin_DSProbe_Displacement_Probing_Weight_Space.pdf)

The [archived PDF](2024_Maia_Polo_tinyBenchmarks.pdf) is the unmodified paper by Felipe Maia Polo, Lucas Weber, Leshem Choshen, Yuekai Sun, Gongjun Xu, Mikhail Yurochkin (2024), *tinyBenchmarks: Evaluating LLMs with Fewer Examples*, ICML. [Publication record](https://proceedings.mlr.press/v235/maia-polo24a.html) · [PMLR publication agreement](https://proceedings.mlr.press/pmlr-license-agreement.html) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
