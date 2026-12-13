# Cross-disciplinary connections

## Identifying systems from observed trajectories

Willems characterizes a system through its admissible trajectories. Ho and Kalman reconstruct a finite-dimensional linear realization from input/output data under rank and realization assumptions. Kalman's filtering result estimates a state under a stochastic model. Takens' delay embedding gives conditions under which sufficiently many time observations recover state geometry for generic observation maps. These are different identification problems.

Choose a linear system with a known unobservable subspace. Change input and output channels independently, measure Hankel rank and the largest undetected change in state under a fixed norm bound, and compare static panels with delayed observations at matched cost. This tests whether a probe design closes a known gap.

- Jan C. Willems (1991). [Paradigms and puzzles in the theory of dynamical systems](https://doi.org/10.1109/9.73561). *IEEE Transactions on Automatic Control 36*.
- B. L. Ho and R. E. Kalman (1966). [Effective construction of linear state-variable models from input/output functions](https://doi.org/10.1524/auto.1966.14.112.545). *Regelungstechnik 14*, 545–548.
- R. E. Kalman (1960). [A New Approach to Linear Filtering and Prediction Problems](https://doi.org/10.1115/1.3662552). *Journal of Basic Engineering*.
- Floris Takens (1981). [Detecting strange attractors in turbulence](https://doi.org/10.1007/bfb0091924). *Lecture Notes in Mathematics*.

## Gauge freedom, singular directions, and effective parameters

Gauge theory admits multiple descriptions of the same physical state. Bundle theory makes precise the conditions for a principal bundle and a global section. Neural parameter actions can have nontrivial stabilizers or varying orbit types. A smooth principal-bundle model of the quotient requires additional hypotheses.

For a differentiable observation map with derivative J and a positive definite output inner product, the pullback quadratic form vanishes on exactly ker J. Tangents to differentiable symmetry orbits lie in this kernel. Equality requires an additional identification argument: a finite panel can miss genuine changes of function. Amari's information geometry supplies distribution-dependent local metrics. Watanabe studies nonidentifiable singular statistical models. A Fisher metric or chosen probe Gram matrix needs further assumptions to control global behavioral distance.

- C. N. Yang, R. L. Mills (1954). [Conservation of Isotopic Spin and Isotopic Gauge Invariance](https://doi.org/10.1103/physrev.96.191). *Physical Review*.
- Norman Steenrod (1951). [The Topology of Fibre Bundles](https://press.princeton.edu/books/paperback/9780691005485/the-topology-of-fibre-bundles). *Princeton University Press*.
- Shun-ichi Amari (1985). [Differential-Geometrical Methods in Statistics](https://doi.org/10.1007/978-1-4612-5056-2). *Springer, Lecture Notes in Statistics 28*.
- Shun-ichi Amari (1998). [Natural Gradient Works Efficiently in Learning](https://doi.org/10.1162/089976698300017746). *Neural Computation*.
- Sumio Watanabe (2009). [Algebraic Geometry and Statistical Learning Theory](https://doi.org/10.1017/cbo9780511800474). *Cambridge University Press*.

Machta and colleagues study models whose predictions constrain some parameter combinations more tightly than others. Wilson's renormalization group describes changes in effective descriptions with physical scale. A small probe-Jacobian singular value suggests a measurement to repeat; a renormalization law requires an explicit transformation and scaling relation. Compare a known gauge tangent with a nongauge perturbation that is weakly observed. Vary the panel, perturbation size, and noise to distinguish intrinsic from measurement-dependent effects.

- Benjamin B. Machta, Ricky Chachra, Mark K. Transtrum, James P. Sethna (2013). [Parameter Space Compression Underlies Emergent Theories and Predictive Models](https://doi.org/10.1126/science.1238723). *Science*.
- Kenneth G. Wilson (1971). [Renormalization Group and Critical Phenomena. I. Renormalization Group and the Kadanoff Scaling Picture](https://doi.org/10.1103/physrevb.4.3174). *Physical Review B*.

## Neuroscience and population geometry

Representational similarity analysis compares dissimilarity patterns for the same conditions. Hyperalignment maps responses into a common high-dimensional space. Gallego and colleagues distinguish population activity from the lower-dimensional trajectories associated with movement and study stability across recordings. Their counterparts for neural networks are shared stimuli, fits to paired conditions, and sensitivity to unit sampling. A geometric match at the level of pairwise dissimilarities need not specify a common readout or intervention.

Split stimuli before fitting. Report dissimilarity correlation on new stimuli, error of cross-model readout transfer, and a shuffled-condition control. Recompute after subsampling units to distinguish a coordinate effect from a change in task-conditioned geometry.

- Nikolaus Kriegeskorte, Marieke Mur, and Peter A. Bandettini (2008). [Representational similarity analysis: connecting the branches of systems neuroscience](https://doi.org/10.3389/neuro.06.004.2008). *Frontiers in Systems Neuroscience 2*.
- James V. Haxby, J. Swaroop Guntupalli, Andrew C. Connolly, Yaroslav O. Halchenko, Bryan R. Conroy, M. Ida Gobbini, Michael Hanke, Peter J. Ramadge (2011). [A Common, High-Dimensional Model of the Representational Space in Human Ventral Temporal Cortex](https://doi.org/10.1016/j.neuron.2011.08.026). *Neuron*.
- Juan A. Gallego, Matthew G. Perich, Lee E. Miller, Sara A. Solla (2017). [Neural Manifolds for the Control of Movement](https://doi.org/10.1016/j.neuron.2017.05.025). *Neuron*.
- Juan A. Gallego, Matthew G. Perich, Raeed H. Chowdhury, Sara A. Solla, Lee E. Miller (2020). [Long-term stability of cortical population dynamics underlying consistent behavior](https://doi.org/10.1038/s41593-019-0555-4). *Nature Neuroscience*.

## Neutral fibers and predictive equivalence

Schuster and colleagues analyze a many-to-one map from sequences to shapes. Wagner studies robustness and evolvability across scales. The analogy concerns the adjacency graph induced on a fiber. Equal observations need not imply membership in a single group orbit or connection by a path inside the fiber. On a finite synthetic parameter graph, count components of each equal-output fiber and compare them with the orbits of a known symmetry. Specify the adjacency before making a connectivity claim.

- Peter Schuster, Walter Fontana, Peter F. Stadler, and Ivo L. Hofacker (1994). [From sequences to shapes and back: a case study in RNA secondary structures](https://doi.org/10.1098/rspb.1994.0040). *Proceedings of the Royal Society B 255*.
- Andreas Wagner (2005). [Robustness and Evolvability in Living Systems](https://press.princeton.edu/books/paperback/9780691134048/robustness-and-evolvability-in-living-systems). *Princeton University Press*.

Crutchfield and Young relate complexity to predictive structure. Ashby studies what a black box reveals to an observer and the variety a regulator must distinguish. Shannon separates information recovered through a channel from the number of input symbols. Solomonoff places a prior over computable explanations of strings. Evaluate subjects with identical observed prefixes on future observations and report the largest divergence inside each observational class. Any extrapolation relies on assumptions about continuations or their prior.

- James P. Crutchfield, Karl Young (1989). [Inferring statistical complexity](https://doi.org/10.1103/physrevlett.63.105). *Physical Review Letters*.
- W. Ross Ashby (1956). [An Introduction to Cybernetics](https://www.ashby.info/Ashby-Introduction-to-Cybernetics.pdf). *Chapman & Hall*.
- C. E. Shannon (1948). [A Mathematical Theory of Communication](https://doi.org/10.1002/j.1538-7305.1948.tb01338.x). *Bell System Technical Journal*.
- R.J. Solomonoff (1964). [A formal theory of inductive inference. Part I](https://doi.org/10.1016/s0019-9958%2864%2990223-2). *Information and Control*.

## Tasks, mechanisms, and dictionaries

Marr distinguishes the computational problem, its representation and algorithm, and its physical implementation. Quine's radical translation thought experiment asks how much observed agreement determines a translation scheme. Name the shared operation before fitting a cross-architecture dictionary. Keep several alignments that fit training anchors equally well, then construct a held-out relation or intervention on which they disagree. This philosophical analogy motivates a test; it supplies no numerical transfer bound.

- David Marr (1982). [Vision: A Computational Investigation into the Human Representation and Processing of Visual Information](https://mitpress.mit.edu/9780262288989/vision/). *W. H. Freeman, subsequently reissued by MIT Press*.
- W. V. Quine (1960). [Word and Object](https://mitpress.mit.edu/9780262170017/word-and-object/). *MIT Press*.
