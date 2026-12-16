# Elastic dense expansion and repacking

This development study asks whether more shared capacity helps a 24-layer SmolLM2-1.7B-Instruct receiver absorb a cross-tokenizer ensemble. The [validation report](results/validation_report.md) gives descriptive results. The held-out experiment remains sealed. No result here establishes a theorem.

## Development outcome

Repacking reached 154/480, ahead of widening at 135/480 and deepening at 134/480. Widening advances as the selected dense arm. All prose ratios were below 1.01. Both routers accepted 1,440/1,440 task prompts, including counterfactuals, and fired on 0/128 technical sequences each. This panel shows no reduction in false firing. Single-hop donor-domain accuracies ranged from 16.67% to 75.00%. Mistral led Python and clinical arithmetic, Qwen Math led math and tied on SQL, and the general Qwen 1.5B and 3B checkpoints tied on logic.

The consensus router scored 256/480 against 229/480 for Qwen Math 7B. Chaining scored 121/240 against 117/240 shuffled and 116/240 for the best same donor. These comparisons informed development. They cannot substitute for a confirmatory test.

## Tasks and splits

There are eight operations per domain in Python, SQLite, math, clinical record arithmetic and logic, plus eight per pipeline in Logic to Python, SQL to Math, Python to Math, Clinical to Logic and Math to SQL. The clinical tasks use fictional administrative counts. These short, numeric tasks do not assess clinical competence or general programming ability.

Each family contributes 2 probe, 6 fit, 6 validation and 15 reserved items. Split-specific stems and disjoint slices of a fixed permutation of argument pairs prevent repeated instances within a family. The panel tests new full items in known templates with shared primitives and distractor patterns. Each composite reuses the operation and argument pool of its matching single-hop family. The generator executes Python expressions and SQLite queries and uses explicit arithmetic rules for the other domains. All four continuations contain a three-digit quantity and a unit. Equal UTF-8 lengths make random tie-breaking on length exactly 25% in expectation. The score sums causal token log probabilities and divides by continuation bytes. Branch choices never use answer letters. Every composite has four possible downstream prompts. On two-hop composites, downstream donor routing is template-based while the predicted hop-1 branch determines which hop-2 question is scored. Both-correct counts additionally require the true intermediate state.

## Targets and comparisons

The donor indices follow insertion order in [pins.json](pins.json). The ten open transformer revisions come from the adjacent bridge study. The 7B competitors are Qwen Coder, Qwen Math and Mistral. Sixteen spherical clusters use hashed prompt features. Cluster LCB uses open fit correctness only. Inference uses no labels. Orbit consensus combines raw scores and a second instruction rendering. Log-determinant ordering selects 64 probe rows. The fit budget adds 128 sampled fit rows. On composites the handoff target replaces the first and selected downstream scores with the routed specialists' scores. The shuffled control permutes downstream routes while retaining the predicted branch. The same-donor control evaluates each donor on its own path.

| Arm | Added tensor bytes | Construction |
|---|---:|---|
| Unmodified receiver | 0 | Frozen published weights |
| Repacking | 0 | Replace gate, up and down slices in all 24 layers |
| Shared widening | 453,033,984 | 36,868 new SwiGLU channels split across all layers |
| Shared deepening | 453,033,984 | Three causal attention and SwiGLU residual blocks after layers 8, 16 and 24 |
| Contrastive and cosine, each | 453,033,984 | Six 6,144-channel experts plus 49,152 bytes of FP32 routing state |

The increase is 14.06% of the 3,221,422,080-byte BF16 transformer stack. The ledger counts tensor payloads, including all keys, slopes and thresholds. Normalization in the new blocks has no learned affine tensors. The prefix feature is a fixed slice of the first 12 embedding vectors. Repacking saves replacement values on the volume for reproducibility. They occupy existing receiver slots at inference.

All fits run the same masked training graph, batch shapes, two gradient passes and four response evaluations for the projected solve. Every candidate path executes even when its contribution is zero. The matching budget covers neural forward and backward matrix operations. It excludes model loading, scalar line search, calibration and evaluation. The coupled solve eliminates three linearized output scales after nonlinear updates. Streamed fit prose token losses supply a response Gram penalty with weight 1/16. A projected RMS bound controls the fit step. The independent PPL tests use actual token losses after the 12-token prefix on 128 general and 128 technical sequences per split. These are templated sequences with limited lexical breadth.

The original fit-positive cutoffs rejected all 1,440 validation prompts for both routers. Both initial routed arms matched the base at 131/480 and fired on 0/128 technical negatives. Development therefore recalibrated both cutoffs midway between the fifth percentile of probe best-key scores and the 99th percentile of fit background best-key scores. Both use identical initial expert weights. Reported task coverage includes counterfactual branches. A zero background count for both controls cannot establish a contrastive advantage.

## Frozen analysis

Select the eligible dense arm with highest validation accuracy, breaking ties toward width. Both prose ratios must be at most 1.01. The original analysis draws 40 single-hop and 40 composite families with replacement within panels. B and D use only the composite draws.

For A and C, a supplementary analysis resamples 40 matched pairs with replacement. Pair composite family `40 + j` with single-hop family `8 * PIPES[j // 8][0] + j % 8`. Keep all items from both families together. Start a separate `random.Random(329501)` stream for each analysis and draw 40 indices from 0 through 39 per paired draw. Both analyses use 10,000 draws and recompute the strongest competing control within each draw. The five one-sided tests use Bonferroni alpha 0.01 each. Take sorted index 99 (zero-based) and round to 12 decimal places before testing for a strictly positive difference. A robust positive result for A or C requires both bounds to clear zero. A also requires both the selected arm and repacking to meet both prose caps.

On validation, A was -3.958 percentage points, with original and paired lower bounds of -8.750 and -9.167 points. C was +5.625 points, with lower bounds of +0.625 and 0.000 points. Neither passes both checks. These validation comparisons are descriptive.

- A compares the selected dense arm with the stronger of base and repacking across all families.
- B compares depth with width and separately with contrastive routing on composites. The routed comparison requires technical firing below 5%. Report the cosine control alongside it.
- C compares cluster consensus with the strongest individual 7B checkpoint across all families.
- D compares handoff with the strongest shuffled or same-donor control on composites. A rescue requires both hops correct with no donor correct on both.

## Reproduction and separation of duties

Run from this directory. Use Python 3.11, torch 2.8.0, transformers 4.57.3, accelerate 1.16.0, Modal 1.7.0 and the three editable domain packages. Use a dedicated L40S and the existing refinement volume at /vol. Populate only the study cache under its refinement_state directory with the pinned tokenizer files, configs and safetensors. The loader is offline. The development sequence is capture.py with donor indices 0 through 9, fit.py, evaluate.py and freeze.py. Do not overwrite frozen state. The live scratch transcript is in [durability.json](results/durability.json).

Run `python -S score_frozen.py` for offline verification. The CPU preflight checks the mounted binding, package imports and digests, fitted artifacts, offline snapshots and seal without reserving a claim. The scorer module requires an approved binding digest and a separate human authorization reference. The reference records approval provenance and cannot authenticate an approver by itself. A separate human decision is required. The GPU function reserves a unique dictionary key, commits an exclusive volume lock, then verifies both before rendering. It commits four exports. A fresh CPU function reloads and checks them before export. A read-only recovery path never scores. Retries are disabled. The sole scored-tree replay command is `python -S score_frozen.py replay --verify`. Tests use fabricated vectors in disposable directories.
