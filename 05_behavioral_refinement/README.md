# Behavioral refinement

Can a generator write a better next block by running the blocks it has already written? A receiver can match a subject on every probe and still miss its preferences on a new input. The test is whether feedback improves those predictions at the same parameter budget.

[Behavioral fingerprinting](../02_behavioral_fingerprinting/A_related_works/README.md) asks which subject differences a panel $P$ reveals. [Weight decoding](../03_weight_decoding/A_related_works/README.md) turns a reading into executable weights. [Weight editing](../04_weight_editing/A_related_works/README.md) specifies what should change and what must survive. Here the decoder writes one residual block at a time. A common output head makes each prefix a runnable model.

## What the generator sees

Let $z^\star$ be the requested responses on $P$, copied from one subject or composed from several. Run the first $k$ blocks on the panel. The discrepancy $\Delta y^{(k)}=z^\star-y_k(P)$ records what the receiver still misses. Its hidden states on fixed anchors $P_{\mathrm{anchor}}\subseteq P$ record how it produced those answers. The generator uses both the written weights and this behavioral feedback.

$$
W_{k+1}=\mathcal R_\phi(z^\star,\Delta y^{(k)},W_{1:k},h_k(P_{\mathrm{anchor}})),
\qquad h_{k+1}(x)=h_k(x)+F_{W_{k+1}}(h_k(x)).
$$

During training, supervise every prefix $k=1,\ldots,K$ against reference responses on fresh unlabeled inputs $x\in X_{\mathrm{fit}}\setminus P$. Keep these responses out of the generator's conditioning inputs. At deployment the chosen prefix runs on new inputs without the subjects or generator. A smaller panel discrepancy can coexist with larger errors on unseen inputs.

[The Behavioral Fingerprint, Sections 2 and 3](../05_papers/paper1_muat/main.pdf) separates observation, representation and continuous weight selection. For compact metric task families with continuous observations into a metric space and continuous targets in a real normed behavior space, the finite mixture criterion characterizes when a family of continuous receivers can reach the observation error as an infimum. It requires continuous weight choices to arbitrary uniform accuracy over every finite mixture simplex. Training a finite sequence of blocks supplies no such guarantee.

## Seven controls for a refinement claim

1. **Keep inputs separate.** Split probes $P$, fit queries $X_{\mathrm{fit}}$, validation and test queries $X_{\mathrm{test}}$ by identity and content. Freeze selection, stopping and scoring on validation. Score once on $X_{\mathrm{test}}\setminus P$.
2. **Match parameter counts at every depth.** For each $K$, compare with a one-shot parallel generator that writes all $K$ blocks from the same target. Match trainable parameters, receiver size, prefix losses and training budget. Remove weight history and behavioral feedback separately.
3. **Match search compute.** Compare candidate block beam search of width $B$ and depth $K$ with deeper greedy decoding at width one and $K'=BK$ for equal-cost proposals. Count actual FLOPs, including scoring and replay, and adjust the greedy budget if costs differ.
4. **Gate subject competence.** Set a minimum task score on independent screening data before admitting a subject. Report exclusions by family and task. Copying a weak subject faithfully can still yield poor task performance.
5. **Check whose behavior survived.** Report within-model row-standardized profile $R^2$ alongside raw error. Standardize each model's profile across items and flag constant rows. Swap fingerprints between competent siblings trained on the same task. On items where they disagree, measure whether predictions follow the supplied sibling.
6. **Test the standalone Super-Subject.** Run the synthesized receiver alone against the best validation-selected single model, a compatible same-backbone merge and a logit ensemble on aligned outcomes. The ensemble serves as a practical upper benchmark because it can consult every contributor. It gives no mathematical upper bound. Report per-task regressions and inference cost.
7. **Control for confidence.** For cross-scale secant extrapolation, tune temperature scaling of the larger model on the same validation data. Report ranking changes and calibration alongside task scores. Sharpening alone preserves the ordering.

## Where to start

From the repository root, install the editable package with `python -m pip install -e 05_behavioral_refinement/behavioral-refinement`. Import `behavioral_refinement` in experiments.

| Location | Question |
| --- | --- |
| [Related work](A_related_works/README.md) | Which results transfer to this feedback rule? |
| `B_theory/` | Under which assumptions does a residual step reduce error? |
| `behavioral-refinement/` | How are blocks generated and prefixes evaluated? |
| `C_controlled_small_experiments/` | Can one isolated mechanism explain a gain or failure? |
| `D_reproduced_medium_experiments/` | Does one substitution improve a reproduced baseline at fixed budget? |
| `E_empirical_large_experiments/` | Do effects persist across held-out subjects, families and scales? |
| [Human guide](human-media/README.md) and [figure guide](human-media/visualizations/README.md) | How should a reader interpret a prefix curve or a failed transfer? |

## Controlled small experiments

Each study scored a frozen choice once. The [earlier small-scale results](../docs/muat_small_scale_evidence_report.md) motivate these controls.

| Study | Held-out result | Scope |
| --- | --- | --- |
| [Planted resolution tree](C_controlled_small_experiments/planted_resolution_tree/) | Dual interaction -0.003334 MSE, paired 95% CI [-0.005840, -0.001019] | 32 teachers, one fit seed, unequal enabled capacities |
| [Query pools](C_controlled_small_experiments/query_pool_decoupling/) | Disjoint minus reuse +0.009295 nats, interval [-0.003424, 0.022270] | Eight overlapping CIFAR-100 tasks, no clear gain at 256 probes |
| [Specialists and depth](C_controlled_small_experiments/specialist_pareto_and_secant/) | Dual regressed on 16 of 16 domain-cohort pairs. Raw gamma 2 KL was 0.851343 versus 0.183378 for unchanged 4L | Four cohorts and four depth seeds. Orbit evidence uses probes only |

From the repository root, run `python -m tooling.prescale_readiness replay --verify` to check the saved records and recompute contrasts without weights. Keep the original start receipts with the results.
