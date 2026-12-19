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

- Nikolaus Kriegeskorte, Marieke Mur, Peter Bandettini (2008). *Representational Similarity Analysis - Connecting the Branches of Systems Neuroscience*. Frontiers in Systems Neuroscience. Representational dissimilarity matrices compare responses to shared stimuli across systems. The stimulus bank and response metric determine what can be compared. [Source](https://doi.org/10.3389/neuro.06.004.2008)
- James V. Haxby, J. Swaroop Guntupalli, Andrew C. Connolly, Yaroslav O. Halchenko, Bryan R. Conroy, M. Ida Gobbini, Michael Hanke, Peter J. Ramadge (2011). *A Common, High-Dimensional Model of the Representational Space in Human Ventral Temporal Cortex*. Neuron. Hyperalignment aligns individuals using responses to a shared stimulus sequence. Fit the alignment on one set of inputs and test on another. [Source](https://doi.org/10.1016/j.neuron.2011.08.026)
- Hsin-Yuan Huang, Richard Kueng, John Preskill (2020). *Predicting Many Properties of a Quantum System from Very Few Measurements*. Nature Physics. Classical shadows estimate prespecified observables from randomized quantum measurements. Their error bounds depend on the measurement channel and shadow norm. The experimental analogy is testing how many held-out summaries a fixed fingerprint can support. [Source](https://doi.org/10.1038/s41567-020-0932-7)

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

## Baselines and boundary tests

These are reproduction specifications. Each comparison starts with the published checkpoints, data split, metric and budget. Record the code revision and checkpoint hashes before running the baseline. The SHA-256 values identify the local reading copies.

### [Relative representations](2023_Moschella_Relative_Representations_Zero_Shot_Communication.pdf)

[arXiv 2209.15430v2](https://arxiv.org/abs/2209.15430v2) | SHA-256 `6839e3aca87074db62cff6e1735d0defc01977ba2733c4ad76ce2c6032c109ed`

Represent each example by its cosine similarities to an ordered set of anchors. The coordinates survive a common orthogonal rotation.

- **Baseline.** Stitch separately trained MNIST autoencoders through shared anchors and measure reconstruction error against the original pairs.
- **MUAT test.** Break anchor correspondence, then vary anchor rank. Measure how much reconstruction survives each change.

### [The Platonic Representation Hypothesis](2024_Huh_Platonic_Representation_Hypothesis.pdf)

[arXiv 2405.07987v5](https://arxiv.org/abs/2405.07987v5) | SHA-256 `fa9b7cc99c1e852960733b2ac89069bf448b2451bd198b4fc2d93aedb533e858`

Neighborhood overlap compares geometry without equating feature dimensions.

- **Baseline.** On 1,024 paired WIT images and captions, measure mutual nearest-neighbor alignment at k = 10 across vision and text encoders.
- **MUAT test.** Compare intact pairs with shuffled captions. Test whether agreement predicts downstream transfer after controlling for model size.

### [Canonical order and contamination](2024_Oren_Proving_Test_Set_Contamination_Black_Box_LMs.pdf)

[arXiv 2310.17623v2](https://arxiv.org/abs/2310.17623v2) | SHA-256 `e2cdde8d5aeadeae140997ecfe7cace02750a465bf860e1f6c0f5efe66cca57c`

Exchangeability makes the rank of the original joint log likelihood among shuffled orders a test statistic.

- **Baseline.** Use the basic permutation test on clean and deliberately repeated canaries with fixed separators. Count ties in the upper tail and report false alarms by duplication count.
- **MUAT test.** Check cyclic and unrestricted permutations separately. Natural order effects can invalidate exchangeability even without memorization.

### [Min-K% Prob](2024_Shi_Detecting_Pretraining_Data_Min_K_Prob.pdf)

[arXiv 2310.16789v3](https://arxiv.org/abs/2310.16789v3) | SHA-256 `23beb04974cad703b56d13739b4e83a0a9c51c6a04b2b414c786451964626f0a`

Average the lowest fraction of conditional token log probabilities. A higher lower tail can indicate prior exposure.

- **Baseline.** Use the WikiMIA time split and report AUROC by length with k fixed at 20 percent, alongside mean log likelihood.
- **MUAT test.** Pair verbatim items with renamed code twins. Calibrate both the tail score and likelihood gap on independent clean controls.

### [Sigmoid Loss for Language Image Pre-Training](2023_Zhai_SigLIP_Sigmoid_Loss_Language_Image_PreTraining.pdf)

Zhai et al., ICCV 2023 | [arXiv 2303.15343v4](https://arxiv.org/abs/2303.15343v4) | SHA-256 `2efade8de3baeffe9eba759aab9f510ea8f8ac3c365f02f0da75d9baf9ffa2db`

SigLIP trains image and text encoders with a sigmoid loss on individual matched and mismatched pairs. A chart and two captions that differ by one number give a signed score gap. A common offset cancels in the gap, and a shared orthogonal change of basis preserves the inner products.

- **Baseline.** Reproduce zero-shot image classification with the published encoders and prompts. Keep both towers fixed.
- **MUAT test.** Use the two towers as a two-view Rosetta anchor. Match a vision-only encoder's image Gram matrix to the image chart and compare its projected neighborhood with the text chart. Shuffle the image partners while keeping the text probes fixed.

### [Qwen2-Audio Technical Report](2024_Chu_Qwen2_Audio_Technical_Report.pdf)

Chu et al., 2024 | [arXiv 2407.10759v1](https://arxiv.org/abs/2407.10759v1) | SHA-256 `4ddac6d6b779f567efffb06144a4a9030e8524168ca54e504e26c81767758826`

Qwen2-Audio can generate text from spoken instructions and answer questions about audio. Read the same two captions aloud and score the answer alternatives given each recording. The transcript connects this audio-language pair to the text probes used with SigLIP.

- **Baseline.** Reproduce the report's audio analysis evaluation on AIR-Bench with the published instruction format.
- **MUAT test.** Add a deduction about the changed number as a third view where the checkpoint supports it. Fit maps $W_c$ so that centered responses $x_c W_c$ agree on overlapping anchors in $Z_{\mathrm{omni}}$. A speech-only checkpoint enters through the audio chart. Compare held-out retrieval and round-trip error against shuffled audio partners. Weak overlap or missing directions can leave the alignment unidentified.

## How the comparison uses prior work

[Token healing](https://guidance.readthedocs.io/en/latest/example_notebooks/tutorials/token_healing.html) motivates backing up across a boundary. The [split test](../C_controlled_small_experiments/tokenizer_quantization_invariance_and_scale_meter/results/heldout_report.md) subtracts two canonical path scores. Centering cancels the shared denominator. Only the finite pilot enumerates segmentations.

[LLM.int8()](https://arxiv.org/abs/2208.07339) separates outlier computation. The study uses rowwise rounding instead. Its block codebook draws on [QLoRA's NF4](https://arxiv.org/abs/2305.14314). Both twins run after dequantization. The [participation ratio](https://ganguli-gang.stanford.edu/pdf/17.theory.measurement.pdf) measures spectral concentration. [Sparse autoencoders](https://arxiv.org/abs/2309.08600) learn a dictionary. Neither yields ground-truth feature counts on these checkpoints.

## Which parts of the response are causal?

Changing a word in a prompt can change the answer. Can a small set of
connections recover that change? Can a few coordinates in a hidden state
transfer it to another prompt? Mueller et al. ask these questions separately
in [MIB](2025_Mueller_MIB_Mechanistic_Interpretability_Benchmark.pdf)
([paper](https://arxiv.org/abs/2504.13151),
[benchmark and track revisions](https://github.com/aaronmueller/MIB/tree/b69dabe9899251d4a8fe90789afa4d655afc84c7), Apache 2.0).

- **Track 1, circuit localization.** Rank components or connections. At
  each retained fraction, compare the circuit's mean margin with the full
  and fully patched margins. Integrate normalized recovery (CPR) and its
  absolute distance from one (CMD). An overshoot can raise both.
- **Track 2, causal variable localization.** Fit a feature map, interchange
  the selected coordinates between paired states and measure the predicted
  counterfactual answer. Our [behavioral Jacobian](../behavioral-fingerprinting/src/behavioral_fingerprinting/mib_featurizer.py)
  fits training differences. Iwasawa-QR fixes the column signs. Whitening
  changes the metric before QR. A random frame and permuted pairs test
  whether the alignment carries information beyond dimension alone.

Arora et al. learn one ordering across budgets in
[Matryoshka Attribution](2026_Arora_Matryoshka_Attribution_MAttr.pdf)
([paper](https://arxiv.org/abs/2609.25518),
[circuit code](https://github.com/aryamanarora/matryoshka-attribution/tree/af82b2eef145dd3e66c793a413352d6931a152d7),
[parameter code](https://github.com/aryamanarora/matryoshka-attribution-parameters/tree/cd30b47bd0aa76902908e6ea5d1a15bc7569ab09)).
MAttr samples a budget $k$ at each training step. A shared threshold makes
the differentiable sigmoid gates sum to $k$. Differentiating that constraint
couples the gates. The final ranking gives nested hard selections.

Our [second-order comparison](../behavioral-fingerprinting/src/behavioral_fingerprinting/matryoshka_circuit_attributor.py)
uses a damped training Jacobian Gram matrix. Cholesky factorization gives
the inverse curvature. Each Optimal Brain Surgeon (OBS) deletion compensates
the surviving coordinates and updates their inverse by a Schur complement.
Reversing the deletion order gives nested prefixes without mask training.
Exactness concerns each greedy step of the local quadratic. Test the resulting
prefixes with the same interventions, split, budgets and score as MAttr.
