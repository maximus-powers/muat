# Do two more sweeps improve predictions on fresh inputs?

The [planted study](../planted_resolution_tree/README.md) found an interaction between feedback and weight history with unequal active capacities. Here the primary comparison holds the atoms, reads, ridge, first sweep, observations and storage fixed. It asks what two additional passes buy. A lower error on the probes alone would leave the question open.

This is a synthetic solver study using the editable [behavioral-refinement](../../behavioral-refinement/) 0.2.0 package and its raw split validator at `8ee4dbdccabed2c06251aa8778d342e2c83357dc`. The [reading guide](../../A_related_works/README.md) relates greedy approximation to learned generators. These analytical schedules do not reproduce a trained diffusion generator. No language-model transfer follows from this experiment.

Read the [validation results](results/validation.md), [70 cell records](results/compatibility_matrix.json), [protocol](configs/study_config.json) and [manifest](results/dev_freeze_manifest.json) together. Test scoring requires a separate decision. The only operation in [score_frozen.py](score_frozen.py) is verification.

## Which observations reach the receiver?

All inputs have 32 coordinates and all outputs have eight. The target domain has coordinate zero in [0.25, 1.25) and unit normal coordinates 1 through 15. The protected coordinates 16 through 31 have standard deviation 0.25 there. Collateral inputs reverse the sign of coordinate zero, shrink coordinates 1 through 15 to standard deviation 0.04 and give the protected coordinates unit variance. Thus the edit task and the preservation task occupy disjoint domains. This construction favors methods that exploit the coordinate split.

The package checks four paired groups in configuration order. A second check rejects duplicate IDs and SHA-256 hashes of contiguous float32 rows across all 7,680 inputs. Each panel commitment binds ordered identity and content. Both test arrays are dropped immediately after binding. Only seed ranges are reserved for the 16 plus 16 test subjects.

| Use | Allowed data | What reaches later stages |
| --- | --- | --- |
| Competence | 2,048 alternating target and collateral inputs | Frozen two-layer networks and screening scores |
| Shared read basis | 64 training subjects, 2,048 fit inputs and responses | Eigenvectors of pooled input-response cross-covariance energy |
| Pilot | Training circuit, composite and edit on 512 fit inputs | Timing and fit diagnostics only |
| Synthesis A | 256 target probes and readings, fixed basis | Standalone weights with zero initial output |
| Synthesis B | Same probes plus base weights and 256 retention inputs with original base predictions | Base and additive delta with exact initial parity |
| Routing | Target probes only | Eight spherical centroids, eight iterations, temperature multiplier 4 |
| Selection | 16 validation subjects in each regime, 512 fresh target and 512 separate collateral inputs | Fixed shortlist and validation report |
| Inference | Query and stored callable, including base in B | Eight outputs |

Each split and regime owns separate 1,000-seed namespaces per subject. Single circuits use 24 tanh directions at logarithmically spaced scales. In each A cohort the second half contains four-domain composites. The largest absolute value among coordinates 1 through 4 picks a home specialist. Its task emphasizes the corresponding group of active coordinates. The requested response on each domain is its home prediction. Each reported regret is the receiver's home MSE above that teacher's own error against the request. Regime B adds one target circuit to the original base on the positive domain and requests the unchanged base on the negative domain.

Each teacher and sibling independently draws 64 reads and fits a ridge write to the same latent task. The base also has 64 units. Within the applicable screening domain, the first half fits the writes and the other half gates admission. Relative MSE must be at most 0.65 against task signal power. Any failure stops the run without replacement. [Scores](results/screens.json) include all bases, teachers and siblings. Swaps retain the original base. [Subject records](results/validation.jsonl) give both swap errors, sibling disagreement, shuffled-reading error and zero-delta error.

## What does one chunk store?

Eight contiguous records of 120 float32 values give 960 usable read and write positions in every layout. Stored positions, fitted variables and independent function dimensions differ. The fixed-read primary fits 192 writes and retains 768 reads. Other layouts expose 960 parameters to the solver, though a single step can leave reads unchanged. Stored bytes count raw contiguous float32 payloads, including all fixed tensors and the 2,560 base scalars in B. There are no biases.

| Layout | Contents and forward map |
| --- | --- |
| Flat raster | A row-major record has one 24-weight output row and three 32-weight input rows. These are different axes of one 32 to 24 to 8 MLP. Writing the output first keeps every initial slice live. |
| Sequential depth | Two 30-coordinate reads and two writes per residual block. Subtract the initial stream before the fixed linear head. The 32 to 30 projection and 30 to 8 head cost 1,200 scalars plus eight unit gates. |
| Parallel width | Three tanh units per block with a purely linear summed readout. |
| Spectral rank | Three linear outer products per block. Multiply factors once to deploy one 32 by 8 matrix. |
| Anchor experts | Three tanh units per expert with a softmax of normalized input similarities. Store 256 key coordinates and eight fixed routing multipliers. |

Rank is the numerical rank of the read-write matrix product, summed over blocks for sequential depth. For nonlinear maps this is a factor diagnostic. The permutation test transforms query coordinates, reads, routing keys, base, hidden channels and downstream weights together. The arbitrary shuffle breaks hidden correspondence by leaving downstream writes in their old order. This measures symmetry of compiled functions. It does not test whether retraining is equivariant.

## How does a proposal become a receiver?

Let E be target MSE on the probes. In A the gate uses E. In B it uses E plus twice the retention MSE against the original base plus 0.5 times the squared write norm divided by 2,048. This combined objective can improve while one component worsens. Every closed-loop proposal replays all eight blocks and compares the actual receiver with its unchanged predecessor. A tie, increase or nonfinite proposal abstains. The separate validation drift limit still applies.

Write solves use weighted sums of squares with ridge 0.5. The fixed-width solve is exact conditional on the other atoms. In A the unpenalized acceptance check is separate from the penalized proposal. Spectral and expert proposals use [variable projection](https://www.nist.gov/publications/variable-projection-nonlinear-least-squares-problems). Solve writes, take one normalized reduced-gradient step of length 0.2 per read, then solve the writes again. Only the conditional solves are exact. Depth and flat proposals propagate a block gradient and its directional derivative for a damped one-dimensional Gauss-Newton step. Those local approximations need the full forward check.

1. One shot emits one joint proposal.
2. Open loop adds 0.12 of the preceding emitted change to the next record, without querying a partial receiver.
3. Greedy visits the records in forward order once.
4. Beam tries four available positions per parent. When fewer remain, repeat the positions at reciprocal integer damping. Retain two states each round, for 60 proposals and 16 retained slots.
5. Backfitting visits forward, reverse, then forward, including both turnarounds.
6. Joint flow revises every record eight times. Fixed-width joint ridge repeats the same solution and is excluded as a duplicate in promotion.
7. Fusion fits eight local proposals independently on probe partitions with B anchors included. It checks them on the full probes and solves for ridge-regularized output combination coefficients. The assembled model is checked again because parameter combination can break linear output superposition.

## Analysis and cost

The sole confirmatory endpoint is regime A fixed-read parallel width on fresh test inputs. Take three sweeps minus greedy MSE within each subject, average the two strata equally and resample eight subjects per stratum with replacement 10,000 times. Use the 2.5 and 97.5 percentiles. A negative difference favors revisiting. Joint ridge checks the solver. Three independent random orders, each starting from zero, select the best final probe loss among 24 total block solves. The four structured layouts form a secondary comparison. Remaining outcomes are exploratory.

Promotion uses validation only. Require mean subject-relative error at most 0.95 in both regimes, maximum B collateral MSE at most 0.04, maximum paired relabeling error at most 0.0001, no nonfinite proposals and no duplicate reductions. Minimize relative error, synthesis time, estimated FLOPs, deployed inference time, B drift and relabeling error. Average regime summaries equally except for B drift and worst relabeling error. Order the nondominated candidates by relative error, drift, FLOPs and lexical schedule and layout. Keep up to three or return `no_qualifier` if fewer than two qualify.

Synthesis time covers single-thread CPU initialization, routing, base evaluation, proposal generation, search and rescoring in the L4 sandbox. The input readings and trained basis are given. A separate instrumented pilot replay counts dense products at two FLOPs per multiply-add, LU and substitution by dimension, and common arithmetic, reduction, activation and softmax operations by tensor size. Counts are estimates. Indexing, comparisons, Python selection and data movement contribute to wall time. Fixed paths are checked for matching proposal, Jacobian, solve, rescore and gate counts. Control fits are separate from each solver's cost.

L4 inference uses CUDA graph capture for 512 float32 queries, four warmups and median event time across five groups of 32 replays. Upload, capture and one-time spectral merging are excluded. Both graph outputs are checked against CPU execution. Median times across subjects depend on hardware and scheduling.

## Verification

From this directory, run the following with the editable package installed. The verifier recomputes the split and analysis from saved observations without Git or an external checkpoint.

```sh
ruff check .
ruff format --check .
mypy --strict .
pytest -q
sha256sum -c SHA256SUMS
python score_frozen.py --verify "$(cat results/dev_freeze_manifest.sha256)"
```

For a fresh development run use `CUBLAS_WORKSPACE_CONFIG=:4096:8 python dev_freeze.py` in an empty results directory on an L4. The runner refuses to replace the existing manifest. The read basis is stored only at `/vol/refinement_state/schedule_and_chunking_matrix/read_basis.f32`. No teacher, validation data or fit responses are required by the deployed receiver.

An initial timing run exhausted GPU memory after ten completed validation subjects because it captured a new graph for each model. The recorded run restarted from the pilot and reused graph buffers by layout, regime and merge state. It checks the refreshed outputs against the CPU after each weight change. The interrupted rows are excluded from all summaries.

On validation, all 16 primary subjects improved after the extra sweeps. The improvement was larger for single circuits than for composites. Each backfit paid for 24 solves and abstained twice at the repeated turnarounds. Joint ridge reached a lower mean MSE in one global solve. The validation shortlist therefore addresses a different question from the paired primary test. Its three schedules all use a merged linear spectral map on this coordinate-separated task.
