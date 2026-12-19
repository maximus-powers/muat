# Foundations reading guide

Two parameter vectors can realize the same function. Two different functions can also agree on every input in a finite test set. The first observation asks which coordinate changes preserve behavior. The second asks how much behavior the measurements can distinguish.

| Question | Reading path |
| --- | --- |
| Can a planned experiment deliver executable weights? | [From a measurement to executable weights](weight-synthesis.md) links optimal recovery, operator learning, nonlinear widths and canonicalization to specific controls and the closest projection result. |
| What can an approximation theorem promise about an operator that emits weights? | [Classical mathematical foundations](classical-foundations.md), from function spaces and gauge quotients to adaptive sensors and finite-probe error. |
| What can we compare in different coordinates? | [Modern representation geometry, 2019-2026](representation-geometry.md), from centered kernels and relative anchors to spectral alignment, weight subspaces, and held-out stitching controls. |
| Which sciences also face partial identification? | [Interdisciplinary connections](interdisciplinary-connections.md), from dynamical systems and gauge theory to neural population geometry, neutral fibers, and predictive states. |

The [formal foundations](../B_theory/) supply hypotheses for each mathematical claim. Follow the measurements through [behavioral fingerprinting](../../02_behavioral_fingerprinting/A_related_works/README.md), [behavioral algebra](../../03_behavioral_algebra/A_related_works/README.md), and [weight decoding and editing](../../04_weight_decoding/A_related_works/README.md).

## External probes, extension and interpolation

| Source | Mathematical role in this repository |
| --- | --- |
| [Mac Lane, *Categories for the Working Mathematician* (1971)](https://doi.org/10.1007/978-1-4612-9839-7) | Yoneda identifies natural transformations by evaluation at the identity. For $J:\mathcal P\to\mathcal C$, the restricted Yoneda functor $N_J=J^*\circ y$, where $J^*F=F\circ J^{\mathrm{op}}$, is faithful exactly when the objects $JP$ jointly separate parallel arrows of $\mathcal C$. |
| [Lawvere, *Metric spaces, generalized logic, and closed categories* (1973)](https://tac.mta.ca/tac/reprints/articles/1/tr1abs.html) and [Kelly, *Basic Concepts of Enriched Category Theory* (1982)](https://tac.mta.ca/tac/reprints/articles/10/tr10abs.html) | Enriched representables motivate the distance formulas. For scalar Lipschitz observables on symmetric pseudometric spaces the finite formulas are pointwise lower and upper extensions. The Lean module proves their concrete extremal properties. |
| [McShane, *Extension of range of functions* (1934)](https://doi.org/10.1090/S0002-9904-1934-05978-0) and [Whitney, *Analytic extensions of differentiable functions defined in closed sets* (1934)](https://doi.org/10.2307/1989708) | McShane gives the scalar Lipschitz extension; Whitney's related extension construction appears in the footnote on page 63. The two extremal extensions give attainable endpoints for every consistent finite dataset. Their half-gap is the exact pointwise minimax error, which can be smaller than the fill-distance bound. |
| [Kimeldorf and Wahba, *Some results on Tchebycheffian spline functions* (1971)](https://doi.org/10.1016/0022-247X(71)90184-3) | In the finite linear measurement problem, a fitting vector in the span of the measurement rows is the unique minimum-norm fit. This is a linear representer calculation and requires consistency of the selected solution. |

## Earlier reading in this repository

Commit `42fefc1` (1 December 2025) brought together **Fast Model Editing at Scale**, **Learning to Learn with Generative Models of Neural Network Checkpoints**, **Model Zoos**, **How to Use and Interpret Activation Patching**, **HyperNetworks**, and **Self-Supervised Representation Learning on Neural Network Weights for Model Characteristic Prediction**. The [archived PDFs](../../docs/related_works/) also include Zou and colleagues on representation engineering and Park, Choe, and Veitch on linear representations. Together they pose three questions: what a probe measures, how checkpoint populations are sampled, and whether an intervention actually changes behavior.

The [original learning guide](../../Representation%20Engineering%20Learning%20Guide.md) places interventions beside observational measures. The [weight-space and activation-steering notes](../../docs/literature_weight_space_activation_steering_notes.md) connect hypernetworks, task vectors, and aligned merging. The [repository introduction](../../readme.md), [research log](../../research-log.md), and [co-located bibliography](../../related_works/INDEX.md) preserve the development of these ideas. [The Behavioral Fingerprint](../../05_papers/paper1_muat/main.pdf) gives the corresponding theorem statements.

## Local copies

- [Git Re-Basin, existing archive](2023_Ainsworth_Git_Re_Basin_Merging_Modulo_Permutations.pdf). Samuel K. Ainsworth, Jonathan Hayase, and Siddhartha Srinivasa (ICLR 2023). [Publication record](https://openreview.net/forum?id=CQsmMYmlP5T).
- [Neural Operator, publisher PDF](2023_Kovachki_Neural_Operator.pdf). © 2023 Nikola Kovachki, Zongyi Li, Burigede Liu, Kamyar Azizzadenesheli, Kaushik Bhattacharya, Andrew Stuart, and Anima Anandkumar. Unmodified JMLR 24(89), 97 pages. The license appears on page 1. SHA-256 `1120cf00b75d2fef61a6aa34831def4a84d10e7838339c5bfedb9eca459c7da2`. [Source and attribution](https://www.jmlr.org/papers/v24/21-1524.html) · [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).
