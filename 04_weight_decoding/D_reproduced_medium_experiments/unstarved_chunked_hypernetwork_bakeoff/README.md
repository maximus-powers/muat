# Can fresh supervision improve weight generation from fixed probes?

The decoder sees only a fixed panel of teacher responses. During fitting we can ask a second question: which mistakes should produce gradients? On eight CIFAR-100 tasks, changing the loss inputs improved assignment from 3/8 to 8/8. It left label accuracy near chance. In a separate synthetic language study, analytic readout correction gave the lowest validation KL. Stage 2 remains sealed.

## CIFAR-100 reproduction bridge

The [earlier image study](../../E_empirical_large_experiments/from_scratch_hillclimb_v2/) used 256 probes for the entire loss. Its selected GroupNorm generator reached 36.54% accuracy and 0.83521 KL on new classes in familiar layouts. The [RPG study](../recurrent_parameter_generation/results/heldout.md) recorded 1.559581 KL across all 10,000 official images for behavioral diffusion. These are historical held-out results from different protocols. Neither is a validation target.

We reproduced the [adapted RPG protocol](../recurrent_parameter_generation/README.md), using the [pinned Apache-2.0 implementation](../recurrent_parameter_generation/UPSTREAM_PROVENANCE.json) at 65da1ebb750456e10a2629a85d2de57ac567c5c1. The published binary CIFAR-10 ViT experiment and the earlier GroupNorm training campaign were outside this comparison. The 36.54% study supplies the probe-only intervention. The common benchmark is the RPG adaptation's ten-way 64-feature GELU classifier. The [full records](results/bridge.json) include exact draw scores and assignment costs.

| Development arm | Archived KL | Replay KL | In-task accuracy | Mean fingerprint KL | Shuffled KL | Correct assignment |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RPG noise MSE | 1.015413 | 1.016115 | 11.41% | - | - | 3, 1 of 8 |
| RPG behavioral KL | 1.458488 | 1.459590 | 10.92% | - | - | 3, 1 of 8 |
| Perceiver, probe-only | - | 0.919765 | 10.33% | 0.975204 | 0.948037 | 3/8 |
| Perceiver, fresh | - | 0.898958 | 10.25% | 0.965812 | 0.937813 | 8/8 |

The two RPG checkpoints, split and feature cache passed SHA-256 checks. Teacher training used the original seed 312 and competence screens. Rebuilt validation teachers differed slightly from archived screen scores. The cause is unresolved. After observing a 0.001102 replay discrepancy, we retained the discrepancy and set a 0.005 drift alarm for subsequent runs. The RPG rows average the two original DDIM seeds. RPG also uses checkpoint supervision and a different response encoding. Only the two Perceiver rows isolate the loss inputs.

Both Perceivers had 1,380,234 parameters and emitted all 4,810 receiver scalars. Each saw the same 128 training and eight validation tasks, initialization, 512 updates, eight tasks per update and 128 loss queries per task. Both used the same 256 fixed input-logit pairs for conditioning. Sampling indices address either those probes or a disjoint 4,096-image fit pool. Both use forward KL and a rolled negative with margin 0.03 and coefficient 0.25. The repeated panel uses fewer unique teacher calls. KL averages all 2,000 validation images per task. Accuracy uses only the task's classes. Mean fresh minus probe KL was -0.020807 (descriptive paired 95% interval [-0.043802, 0.003121]). The fresh shuffled control reached 11.08% accuracy. Identification and label performance disagree here.

### Which rank changed?

At the first fit subject's generated receiver, we differentiated the nine log odds relative to slot ten. Three copies of the 256 probes give rank 2,304, while 768 distinct fit images give 4,745 in both arms at relative singular cutoff 0.0001. The last layer has 65 common-logit directions invisible to softmax. See the [cutoff sweep](results/rank.json). This measures local receiver sensitivity. It does not establish a rank bound for the nonlinear generator or explain the earlier accuracy ceiling by itself.

A counterexample in [the tests](tests/test_controls.py) uses two linear teachers with coefficients (1,2) and (1,-2). Reading only the first coordinate gives identical fingerprints. Extra supervision can reveal conflicting labels on the second coordinate, but a deterministic decoder still receives the same input. In [sensor selection](https://arxiv.org/abs/1712.06511), changing the observation operator changes what can be identified. Here the observation operator stays fixed.

In [Paper 1](../../../05_papers/paper1_muat/), Appendix B Proposition \ref{prop:subspace} assumes a fixed linear image of dimension below the ambient dimension. Section \ref{sec:sizing} Theorem \ref{thm:size} separates a linear ball problem's invisible directions, output span and code dimension. Section \ref{sec:quadratic} Theorem \ref{thm:three} and Theorem \ref{thm:readings} concern quadratic factors and additional readings. Section \ref{sec:edit} Proposition \ref{prop:copy-edit} compares copying and editing with two noisy readings. These results motivate distinct controls. Their exact errors do not transfer to this Transformer.

## Dense Transformer validation

Every trunk has 12,849,664 scalars in four pre-norm blocks with width 512, eight rotary attention heads, SwiGLU width 1,408 and final RMSNorm. All teachers share a separately seeded frozen 128 by 512 tied ASCII embedding. Three independent starts (203, 607, 907) each receive 256 dense SGD steps. Each development teacher receives another 40 dense steps from one base, with independent examples, momentum 0.9 and learning rate 0.045. A batch has 16 sequences of 48 predictions. [Teacher records](results/teachers.json) bind the exact base, domains, losses and checkpoints.

These are templated next-character tasks in arithmetic, Python, SQL, logic, state tracking and prose, with six additional two-domain mixtures. Mixtures interleave single-domain records. Role-specific IDs give disjoint sequences through an invertible eight-digit prefix. Templates and short substrings recur. Specialization splits records, not templates or base identities. Math plus SQL as a specialization is reserved. No reserved teachers or evaluation records were generated. The [protocol](protocol.json) fixes the 64/16/16 split and scoring rule. Evidence here concerns synthetic distributions and three shared bases.

| Validation arm | KL | Mean KL | Shuffled KL | Agreement | Assignment |
| --- | ---: | ---: | ---: | ---: | ---: |
| PerceiverChunkedHypernet | 0.034132 | 0.112321 | 0.161992 | 76.14% | 14/16 |
| AutoregressiveDepthHypernet | 0.033827 | 0.118215 | 0.144161 | 76.56% | 14/16 |
| GraphTokenHypernet | 0.033775 | 0.116409 | 0.153934 | 76.08% | 12/16 |
| HybridTrunk-AnalyticReadout | 0.023402 | 0.102531 | 0.166977 | 84.41% | 16/16 |
| Perceiver with lexical update | 0.032873 | 0.109625 | 0.138514 | 75.98% | 14/16 |

Each generator starts without a teacher checkpoint. A trainable dense universal prior plus rank-eight conditional updates generates 196 chunks of 128 by 512 across Q, K, V, O, gate, up and down. Nonlinear heads also update every RMSNorm scale. The [Perceiver](https://arxiv.org/abs/2107.14795) queries encoded token-response pairs by depth, module and chunk. The depth model feeds the first 12 live probe activations through preceding generated layers. The graph model passes messages between architecture neighbors before emission. [GHN-3](https://github.com/SamsungSAILMontreal/ghn3) and [SANE](https://arxiv.org/abs/2406.09997) motivate graph and weight tokens. This is a controlled local baseline.

The three trunks each have 13,644,736 learned parameters. They use the same 512 paired updates, 1,536 tokens per teacher per step, initialization, seed 53, fingerprints and negatives. Half the sequences come from the general mixture and half from the top 16 of 36 domain candidates by symmetric teacher KL. Average disagreement rises from 0.491 to 0.693. A 0.02 hinge with coefficient 0.25 penalizes a swapped student that matches its partner's domain targets too well. Appendix \ref{app:probes} and Section \ref{sec:working} motivate block replay via [rematerialized sharding](../../weight-decoding/src/weight_decoding/rematerialized_sharding.py).

The common dense student products cost about 2 x 12.845M x 1,536 operations per forward per teacher, before backward and replay. Live depth adds three 12-token blocks (about 0.59% of those forward products), graph propagation adds about 4.9M operations. Budgets match on the dominant products and training examples. Exact FLOPs and time differ. The [training traces](results/validation.json) retain times, parameters, controls and per-teacher values.

The hybrid reuses the lowest-KL frozen-embedding trunk, GraphToken. It adds a ridge correction to the final output map only, relaxing readout tying while keeping input embeddings fixed. It uses six additional probe sequences held out of the encoder, with penalty 512 and no gradient steps. Against GraphToken the change was -0.010373 [-0.013133, -0.007725]. Giving GraphToken all twelve sequences directly after selection scored [0.034026](results/expanded_panel.json). The separate rank-four tied lexical ablation added 166,400 parameters and changed Perceiver KL by -0.001259 [-0.003932, 0.001186]. Only the first four arms were eligible.

Assignment minimizes the full teacher-by-student KL matrix over bijections. We count fixed points and use the exact random-label upper tail, with p = 1 for nonunique optima. A unique perfect match gives 1/K!, here 1/16! for the hybrid and 1/8! for fresh CIFAR. Shared bases and overlapping classes limit exchangeability. Intervals use 10,000 teacher resamples with seed 181 and are descriptive after selection. [The freeze](results/dev_freeze_manifest.json) records the selected model and all checkpoint hashes.

## Reproduction and seal

Use the editable workspace at the versions recorded in the freeze, the pinned CIFAR development resources and an isolated empty study state directory. From this directory run the following to rebuild development. Use a separate checkout and volume copy to preserve the original evidence.

~~~sh
export OMP_NUM_THREADS=2
python bridge.py
python diagnostics.py
python teachers.py
python bakeoff.py --pilot
python bakeoff.py
python panel_control.py
python freeze.py
~~~

The [small trunk pilot](results/pilot.json) used seed 42, 16 general steps in role 9. The [generator pilot](results/generator_pilot.json) used eight updates per arm. The [CPU scratch receipt](results/commit_probe.json) records independent mounted function calls for write, read, cleanup and absence verification. No sandbox issued a commit.

Verify locally with the following commands. The synthetic replay runs in a temporary directory without Git. The development verifier uses only Python's standard library.

~~~sh
ruff check .
ruff format --check .
mypy --strict .
pytest -q
sha256sum -c SHA256SUMS
sha256sum -c stage2_scorer/SHA256SUMS_STAGE2
python -S score_frozen.py
~~~

The [mounted scorer](stage2_scorer/evaluate_heldout.py) requires the exact SHA-256 of its binding and a separate human authorization reference. Its CPU-only preflight uses a unique scratch file. Before reservation, the GPU function rechecks the freeze, package source and model digests and requires a successful scratch round trip. A successful dictionary insertion is irreversible for this protocol. The exclusive file lock is committed before any reserved examples are made. Never retry a partial claim. A fresh reader verifies the three committed JSON files before local report generation. After authorized scoring, use `python -S score_frozen.py replay --verify` to recompute the summary, assignment and report.
