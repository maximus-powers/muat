# Classical mathematical foundations

## From function approximation to receiving weights

Cybenko and Hornik, Stinchcombe, and White ask which functions a neural realization class can approximate. Chen and Chen treat continuous nonlinear operators whose inputs are themselves functions. DeepONet pairs samples of the input function with the point where the output is evaluated. Kovachki and colleagues study operators between function spaces, including approximation across discretizations. [HyperDeepONet, §3.3](https://arxiv.org/pdf/2312.15949) interprets these branch outputs as final-layer weights. See [weight synthesis](weight-synthesis.md) for what changes when a receiver requires a continuous factorization.

For MUAT, specify the observation map, receiving architecture, admissible parameter set, and error measured **after realization**. A uniformly accurate scalar evaluator of the target operator need not supply a single admissible parameter vector that realizes its output at every point. Producing such a vector depends on the target family and the constructive hypotheses of the theorem. Conversely, composing a network-valued output with its realization supplies an evaluator. A continuous selection of receiving parameters requires its own argument.

- G. Cybenko (1989). [Approximation by superpositions of a sigmoidal function](https://doi.org/10.1007/bf02551274). *Mathematics of Control, Signals, and Systems*.
- Kurt Hornik, Maxwell Stinchcombe, Halbert White (1989). [Multilayer feedforward networks are universal approximators](https://doi.org/10.1016/0893-6080%2889%2990020-8). *Neural Networks*.
- Tianping Chen, Hong Chen (1995). [Universal approximation to nonlinear operators by neural networks with arbitrary activation functions and its application to dynamical systems](https://doi.org/10.1109/72.392253). *IEEE Transactions on Neural Networks*.
- Lu Lu, Pengzhan Jin, Guofei Pang, Zhongqiang Zhang, George Em Karniadakis (2021). [Learning nonlinear operators via DeepONet based on the universal approximation theorem of operators](https://doi.org/10.1038/s42256-021-00302-5). *Nature Machine Intelligence*.
- Nikola Kovachki, Zongyi Li, Burigede Liu, Kamyar Azizzadenesheli, Kaushik Bhattacharya, Andrew Stuart, and Anima Anandkumar (2023). [Neural Operator: Learning Maps Between Function Spaces With Applications to PDEs](https://www.jmlr.org/papers/v24/21-1524.html). *Journal of Machine Learning Research 24(89)*.

## Faithful actions, equivalence, and observations

Cayley's regular representation recovers a group element from its action on the group by evaluation at the identity. The Yoneda lemma recovers an object up to isomorphism from its representable functor and morphisms from all test objects, with naturality. Lawvere's enriched viewpoint gives a metric instance. In a symmetric metric space, the supremum over all landmarks of the absolute difference of their distances to two points equals the distance between the points. The triangle inequality gives the upper bound, and choosing one endpoint as landmark attains it. On a finite ε-net, a landmark within ε of one endpoint gives a lower bound of d(x,y) − 2ε on the largest landmark-distance difference. This quantifies the price of incomplete coverage. Arbitrary neural probes need their own coverage or separation argument. [Statement of the Yoneda lemma](https://stacks.math.columbia.edu/tag/001P).

A function-preserving action makes each parameter orbit lie inside an equal-function fiber. Equality of these relations is an architecture-specific identifiability statement. Compare a known symmetry transformation with an independently constructed equal-output parameterization before interpreting a parameter residual as a behavioral difference.

- Arthur Cayley (1854). [On the theory of groups, as depending on the symbolic equation θⁿ = 1](https://doi.org/10.1080/14786445408647421). *Philosophical Magazine, series 4, 7*.
- Nobuo Yoneda (1954). [On the homology theory of modules](https://stacks.math.columbia.edu/bibliography/Yoneda-homology). *Journal of the Faculty of Science, University of Tokyo, Section I 7*.
- F. William Lawvere (1973). [Metric spaces, generalized logic, and closed categories](https://doi.org/10.1007/BF02924844). *Rendiconti del Seminario Matematico e Fisico di Milano 43*.
- Robert Hecht-Nielsen (1990). [On the algebraic structure of feedforward network weight spaces](https://doi.org/10.1016/b978-0-444-88400-8.50019-4). *Advanced Neural Computers*.
- Héctor J. Sussmann (1992). [Uniqueness of the weights for minimal feedforward nets with a given input-output map](https://doi.org/10.1016/s0893-6080%2805%2980037-1). *Neural Networks*.

## Coverage, collisions, and partial observation

If two real-valued L-Lipschitz functions agree on an ε-net, their values elsewhere differ by at most 2Lε. Insert a landmark within ε and bound each of the two changes. For subjects with identical observations and target distance Δ, a deterministic predictor based on those observations incurs error at least Δ/2 on one subject, by the triangle inequality. A small average validation error can conceal a large fiber. Covering entropy records how many landmarks suffice at a given resolution. Compare worst-case residuals with covering radius and noise separately.

- A. N. Kolmogorov and V. M. Tikhomirov (1959). [ε-entropy and ε-capacity of sets in function spaces](https://www.mathnet.ru/eng/rm7289). *Uspekhi Matematicheskikh Nauk 14(2)*.

The RKHS reproducing property makes a point evaluation an inner product against a kernel section. In suitable regularized interpolation problems, data constrain the span of observed sections, and the minimum-norm solution lies in that span. Record the kernel, regularizer, Gram spectrum, and rank. Duplicated kernel sections can leave the fitted function well specified while its coefficients are nonunique.

- N. Aronszajn (1950). [Theory of reproducing kernels](https://doi.org/10.1090/s0002-9947-1950-0051437-7). *Transactions of the American Mathematical Society*.
- George Kimeldorf, Grace Wahba (1971). [Some results on Tchebycheffian spline functions](https://doi.org/10.1016/0022-247x%2871%2990184-3). *Journal of Mathematical Analysis and Applications*.

## Probe selection depends on the observation model

| Design | Required structure | Equal-cost comparison |
| --- | --- | --- |
| Optimal design | Information matrix, regression family, noise model | Compare a design maximizing log determinant to uniform coverage. Inspect the smallest eigenvalue and worst held-out error. |
| Compressed sensing | Sparsity or compressibility and a suitable measurement operator | Vary sparsity, coherence, and measurement count independently. Include a dense control family. |
| Query learning | An oracle with specified membership and equivalence queries | Compare fixed and adaptive panels under equal calls and equal access to counterexamples. |
| Property testing | A promise on distance from a property and a query model | Separate detecting a violation from recovering a whole subject. Vary distance from the promise boundary. |
| Quantum shadows | A measurement ensemble, observable class, target accuracy and confidence | Compare shared random probes against task-specific probes in the classical setting. Quantum copy-complexity bounds require their own measurement model. |

- J. Kiefer, J. Wolfowitz (1960). [The Equivalence of Two Extremum Problems](https://doi.org/10.4153/cjm-1960-030-4). *Canadian Journal of Mathematics*.
- Emmanuel J. Candès and Terence Tao (2006). [Near-Optimal Signal Recovery From Random Projections: Universal Encoding Strategies?](https://doi.org/10.1109/tit.2006.885507). *IEEE Transactions on Information Theory*.
- D.L. Donoho (2006). [Compressed sensing](https://doi.org/10.1109/tit.2006.871582). *IEEE Transactions on Information Theory*.
- Dana Angluin (1987). [Learning regular sets from queries and counterexamples](https://doi.org/10.1016/0890-5401%2887%2990052-6). *Information and Computation*.
- Oded Goldreich, Shari Goldwasser, Dana Ron (1998). [Property testing and its connection to learning and approximation](https://doi.org/10.1145/285055.285060). *Journal of the ACM*.
- Scott Aaronson (2018). [Shadow tomography of quantum states](https://doi.org/10.1145/3188745.3188802). *Proceedings of the 50th Annual ACM SIGACT Symposium on Theory of Computing*.
- Hsin-Yuan Huang, Richard Kueng, John Preskill (2020). [Predicting many properties of a quantum system from very few measurements](https://doi.org/10.1038/s41567-020-0932-7). *Nature Physics*.

## Rank truncation, gauge choices, and metric spaces

Eckart and Young identify the best rank-constrained approximation in Frobenius norm. Mirsky extends the analysis to unitarily invariant norms. Orthogonal Procrustes fits an isometry to paired coordinates. Wedin's perturbation bounds explain why recovering a singular subspace can depend strongly on a spectral gap. At a repeated singular value, an orthogonal basis of the block may rotate arbitrarily. Invariance under column sign flips alone cannot establish invariance under such rotations.

Gromov–Hausdorff distance compares compact metric spaces through distortion or common embeddings. Gromov–Wasserstein comparison adds probability measures and uses couplings of pairwise distances. A residual on paired landmarks, a worst-case distortion, and an average coupling cost answer different questions. Perturb a small fraction of landmarks in a synthetic pair, then report labeled alignment error, largest distortion of that correspondence, and coupling mass assigned to outliers.

- Carl Eckart, Gale Young (1936). [The Approximation of One Matrix by Another of Lower Rank](https://doi.org/10.1007/bf02288367). *Psychometrika*.
- L. Mirsky (1960). [Symmetric gauge functions and unitarily invariant norms](https://doi.org/10.1093/qmath/11.1.50). *The Quarterly Journal of Mathematics*.
- Peter H. Schönemann (1966). [A Generalized Solution of the Orthogonal Procrustes Problem](https://doi.org/10.1007/bf02289451). *Psychometrika*.
- Per-Åke Wedin (1972). [Perturbation bounds in connection with singular value decomposition](https://doi.org/10.1007/bf01932678). *BIT*.
- Mikhael Gromov (1981). [Structures métriques pour les variétés riemanniennes](https://books.google.com/books?id=TxN0QgAACAAJ). *CEDIC/Fernand Nathan*.
- Facundo Mémoli (2011). [Gromov–Wasserstein Distances and the Metric Approach to Object Matching](https://doi.org/10.1007/s10208-011-9093-5). *Foundations of Computational Mathematics*.
