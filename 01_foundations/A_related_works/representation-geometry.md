# Modern representation geometry, 2019–2026

## What a similarity score identifies

Centered kernel alignment compares centered example-by-example Gram matrices. Williams and colleagues build distances on representations modulo chosen transformations. Klabunde and colleagues survey functional and representational measures and their invariances. Specify which transformations a score ignores, which examples fit the correspondence, and which independent examples evaluate it. Compare scores after an exact orthogonal reparameterization, anisotropic scaling, and shuffling sample identities.

- Simon Kornblith, Mohammad Norouzi, Honglak Lee, and Geoffrey Hinton (2019). [Similarity of Neural Network Representations Revisited](https://proceedings.mlr.press/v97/kornblith19a.html). *ICML*.
- Alex H. Williams, Erin Kunz, Simon Kornblith, and Scott W. Linderman (2021). [Generalized Shape Metrics on Neural Representations](https://pubmed.ncbi.nlm.nih.gov/38170102/). *NeurIPS*.
- Max Klabunde, Tobias Schumacher, Markus Strohmaier, and Florian Lemmerich (2025). [Similarity of Neural Network Models: A Survey of Functional and Representational Measures](https://doi.org/10.1145/3728458). *ACM Computing Surveys*.

## Linear structure and subspace hypotheses

Park, Choe, and Veitch distinguish representing concepts as linear directions from choosing an inner product for measuring their relationships. Marks and Tegmark study truth-related directions for true and false statements. Elhage and colleagues show how sparse features share coordinates in a controlled toy model. Fit a direction on one concept family, evaluate it on held-out families, then measure intervention specificity under a change of basis. A predictive direction can affect unrelated attributes.

- Kiho Park, Yo Joong Choe, and Victor Veitch (2024). [The Linear Representation Hypothesis and the Geometry of Large Language Models](https://proceedings.mlr.press/v235/park24c.html). *ICML*.
- Samuel Marks and Max Tegmark (2024). [The Geometry of Truth: Emergent Linear Structure in Large Language Model Representations of True/False Datasets](https://proceedings.colm.cc/paper_files/paper/2024/hash/32ebb6b560ee58abbdae834e5f37cb5d-Abstract-Conference.html). *COLM*.
- Nelson Elhage, Tristan Hume, Catherine Olsson, Nicholas Schiefer, Tom Henighan, Shauna Kravec, Zac Hatfield-Dodds, Robert Lasenby, Dawn Drain, Carol Chen, Roger Grosse, Sam McCandlish, Jared Kaplan, Dario Amodei, Martin Wattenberg, and Christopher Olah (2022). [Toy Models of Superposition](https://arxiv.org/abs/2209.10652). *arXiv:2209.10652*.

The Platonic Representation Hypothesis concerns convergence of learned representations. The Universal Weight Subspace Hypothesis concerns concentration in parameter space. Test them separately: estimate representation similarity on new examples and projection error onto a training-only weight subspace on new models. Pair both with realized output error and a matched random subspace. Repeat after a function-preserving permutation. A conditional theorem about projection residuals supplies neither a universal low-dimensional subspace nor a shared representation across architectures.

- Minyoung Huh, Brian Cheung, Tongzhou Wang, and Phillip Isola (2024). [Position: The Platonic Representation Hypothesis](https://proceedings.mlr.press/v235/huh24a.html). *ICML*.
- Prakhar Kaushik, Shravan Chaudhari, Ankit Vaidya, Rama Chellappa, and Alan Yuille (2025). [The Universal Weight Subspace Hypothesis](https://arxiv.org/abs/2512.05117). *arXiv:2512.05117*.

## Anchors, translation, and spectral correspondence

Relative representations encode examples by their similarities to shared anchors. Maiorca and colleagues fit transformations from semantic correspondences. Fumero and colleagues use spectral functional maps. The anchors, function bases, inner products, and allowed transformations determine what each method can identify. Fit the bridge on paired anchors, evaluate distance distortion and downstream error on new examples, then repeat with shuffled anchors, a Procrustes fit, and a random receiver. Compare within-family and cross-family results separately. Cross-modality comparisons require an explicit shared task or pairing.

- Luca Moschella, Valentino Maiorca, Marco Fumero, Antonio Norelli, Francesco Locatello, and Emanuele Rodolà (2023). [Relative Representations Enable Zero-Shot Latent Space Communication](https://arxiv.org/abs/2209.15430). *ICLR*.
- Valentino Maiorca, Luca Moschella, Antonio Norelli, Marco Fumero, Francesco Locatello, and Emanuele Rodolà (2023). [Latent Space Translation via Semantic Alignment](https://proceedings.nips.cc/paper_files/paper/2023/hash/ad5fa03c906ca15905144ca3fbf2a768-Abstract-Conference.html). *NeurIPS*.
- Marco Fumero, Marco Pegoraro, Valentino Maiorca, Francesco Locatello, and Emanuele Rodolà (2024). [Latent Functional Maps: a spectral framework for representation alignment](https://proceedings.neurips.cc/paper_files/paper/2024/hash/79be41d858841037987964e3f5caf76d-Abstract-Conference.html). *NeurIPS*.

Smith, Mannering, and Marcu show why stitching accuracy can mislead: a flexible adapter may recover task structure even when representations differ. Achara and colleagues study multi-way alignment, where good pairwise fits need not yield a common coordinate system. Compare three maps around a cycle on held-out examples and report the cycle residual alongside the pairwise residuals. Restrict adapter capacity and include a receiver trained from the same anchors alone.

- Damian Smith, Harvey Mannering, and Antonia Marcu (2025). [Functional Alignment Can Mislead: Examining Model Stitching](https://proceedings.mlr.press/v267/smith25a.html). *ICML*.
- Akshit Achara, Tatiana Gaintseva, Matéo Mahaut, Pritish Chakraborty, Viktor Stenby Johansson, Melih Barsbey, Emanuele Rodolà, and Donato Crisostomi (2026). [Multi-Way Representation Alignment](https://proceedings.mlr.press/v306/achara26a.html). *ICML*.

## Permutations and low-loss paths

Entezari and colleagues examine permutation symmetries in linear mode connectivity. Ainsworth, Hayase, and Srinivasa align units before merging weights. An exact permutation of a single network preserves its realized function. A low-loss segment between independently trained networks after alignment is an empirical observation. Compare a planted permutation, an unaligned interpolation, and an aligned interpolation on the same path grid. Record both path loss and held-out behavioral distances.

- Rahim Entezari, Hanie Sedghi, Olga Saukh, and Behnam Neyshabur (2022). [The Role of Permutation Invariance in Linear Mode Connectivity of Neural Networks](https://openreview.net/forum?id=dNigytemkL). *ICLR*.
- Samuel K. Ainsworth, Jonathan Hayase, and Siddhartha Srinivasa (2023). [Git Re-Basin: Merging Models modulo Permutation Symmetries](https://openreview.net/forum?id=CQsmMYmlP5T). *ICLR*.
