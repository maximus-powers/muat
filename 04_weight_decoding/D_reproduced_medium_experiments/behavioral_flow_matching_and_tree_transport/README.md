# Behavioral flow matching and tree transport

Does a decoder benefit from inspecting the network it is writing? On open validation, no schedule established a consistent advantage. The tree won on agreement against both compute controls in one of five settings. Even there, lower agreement error did not imply lower KL.

## Baselines and scope

- [Wang et al.](https://arxiv.org/abs/2402.13144v3) generate parameter subsets via a denoising autoencoder and latent diffusion. Their [repository](https://github.com/NUS-HPC-AI-Lab/Neural-Network-Diffusion/tree/0ecca89fe6cdf4faaecad7d563c5e70d7c2a3d36) reports no license in repository metadata. No source or checkpoints were copied. We fit a 16-coordinate latent per map, train a conditional noise predictor and sample eight deterministic denoising transitions from Gaussian noise.
- [RPG](../recurrent_parameter_generation/UPSTREAM_PROVENANCE.json) uses recurrent conditioning across parameter tokens. Our diffusion control uses a GRU over the two blocks and readout. Its conditioning is fixed before generation. The linked reproduction records the published classification results, revision and Apache-2.0 license.
- [Flow matching](https://arxiv.org/abs/2210.02747) regresses conditional velocities. For a line from start to teacher, the label is their weight difference. The open and closed arms share the same MLP, batch and labels. Each update includes both a masked and a live pass. The live pass receives the current fit logits minus target logits and the actual inputs to each map. The hidden-only arm removes the residual at inference. Teacher forcing supplies donor inputs once.
- [Snell et al.](https://arxiv.org/abs/2408.03314) motivate comparing search to extra sequential work. Here the verifier evaluates a candidate receiver on independent probes.

These are mechanism reproductions on a common task. The original vision accuracies and language-model reasoning results have different units. No published accuracy replication or language-model capability claim follows.

## Receivers and coordinates

Fit 64 specialists per graph to independent low-rank perturbations of a shared base on 128 random sequences. Each specialist trains for 60 updates. Train the autoencoder for 300 updates, then diffusion and the shared velocity field for 800 each. The diffusion loss is noise MSE and the flow loss is velocity MSE. No model selection uses validation outcomes.

Each receiver uses eight channels, two causal residual blocks and a readout. Attention uses one tied query/key/value projection with a fixed shifted SwiGLU gate. The state-space block unrolls a diagonal recurrence. The hybrid combines the two mixers and has no fit teachers. Its prior averages the two trained shape priors. Its target is a donor from the first graph.

For a native embedding E, probe counts recover each row of E. Positive QR factors its transpose into an orthogonal matrix and an upper triangular factor with positive diagonal (the diagonal times a unit upper triangular matrix). In this chart the embedding is identity and each input map A becomes EA. This removes the invertible residual frame, assuming full token support and nonsingular E. It does not remove arbitrary internal symmetries. Edits start from the user's chart and take two Euler steps. The damped readout solve uses fit error, covariance on G_cov and ridge before restoring the native frame. All polished controls share the true polish target. Zero differential bypasses transport. Compilation takes eight steps from a shape prior without polish.

## Splits and budgets

Regenerate the open [certificate](../../weight-decoding/configs/decontamination_certificate.json) before fitting. Reject shared IDs, hashes, normalized 8- or 13-character windows and cross-bank compressed contexts. Each input sums eight successive groups of bytes modulo eight up to the three-quarter point. The label is the next byte modulo eight. Two of 32 P_fit contexts duplicate other encoded rows. P_core provides 32 open validation prompts. The PPL ratios below concern these coarse classes. They do not measure natural-language fluency.

S0 writes all three maps jointly. S1 updates one map at a time and recomputes student activations from the current prefix. Open integration never re-probes P_fit. S2 retains four prefixes. Each parent generates two step-size alternatives. Synthesis uses P_fit only. Rank all eight on P_select logit MSE subject to G_cal PPL at most 1.007 times the start. Carry an accepted prefix if every child fails. Audit the final polished state too, reverting failed subjects to the starting receiver. Raw S0 and S1 violations remain visible as ineligible results.

For compilation, four six-step trunks each split into two single-step leaves. This uses 32 field calls per map. For editing each of eight leaves takes one step. The sequential control takes four times the usual steps. Four independent rollouts use distinct speeds. Both controls audit eight intermediate states per map without pruning prefixes. Best-of-four chooses only at the end. The FLOP counter includes matrix operations in synthesis, evaluation and polish. It excludes unregistered operations such as sorting and elementwise work. Equal counted FLOPs do not guarantee equal latency.

## Open validation

Counts are donor top-class agreements out of 256 per row (eight fresh subjects by 32 prompts). The final column is the first-percentile paired count difference for closed versus open tree search, using the contract's zero-based rank 99 of 10,000 bootstrap draws. The [full table](results/summary.json) includes KL, next-byte accuracy, eligibility and assignment tests. [Paired observations](results/validation.json) preserve all controls, rejections, peak allocation, exact integer gaps and measured FLOPs.

| Target | Open tree | Closed tree | Four times S1 | Best of four | Lower bound |
| --- | ---: | ---: | ---: | ---: | ---: |
| Edit attention | 127 | 159 | 159 | 127 | 0 |
| Edit state space | 138 | 182 | 161 | 184 | 2 |
| Compile attention | 256 | 256 | 256 | 256 | 0 |
| Compile state space | 184 | 174 | 174 | 171 | -30 |
| Compile hybrid | 106 | 134 | 70 | 126 | 0 |

The hybrid tree's mean KL was 0.00429 versus 0.00370 for best of four. The positive bound on state-space editing still lost to best of four by two counts. Perfect attention agreement also occurred for multiple controls. Argmax ties across subjects can mask substantial differences between their distributions. Every unguarded closed S0 and S1 setting exceeded the calibration cap for at least one subject.

## Verification

Use the editable packages from the repository root, Python 3.12 and Modal 1.7.0. From this directory, run the following for offline verification and the read-only mounted check.

```sh
python -S score_frozen.py
python -m pytest -q test_freeze.py
modal run stage2_scorer/evaluate_heldout.py --job preflight
```

The development entrypoint is `modal run develop.py`. It writes a content-addressed checkpoint and validates it in a fresh reader. Run new development in a separate checkout to preserve this freeze. The cost receipt records the metering assumptions. A new freeze binds the evidence and code with `python -S freeze.py`.

Stage 2 remains sealed. Only explicit human authorization for the frozen binding permits scoring. The scorer atomically claims the key, creates an exclusive lock, then commits and reloads the volume. It verifies the persisted lock against the claim, binding, authorization digest and current input before constructing confirmation inputs or models. There are no retries. A new reader reloads the volume before export. The offline verifier accepts `--human-authorization human:<uuid>` for format validation only. Replay with `--replay DIRECTORY` verifies an export, including the paired bootstrap and assignment gaps. A synthetic replay tests this path with open observations only.

Confirmation uses fresh synthetic task and general contexts, new subjects and the reverse hybrid. A pass requires a strictly positive paired bound, unique identity assignment globally and within pairs, calibration at most 1.007 and general retention at most 1.010 times starting PPL for every subject. The tree must also beat both matched controls. Failed arms remain in the report. These gates support separate descriptive decisions for each comparison without a multiple-testing correction.

For a focused check from the repository root, use the editable installs and run the following.

```sh
package=04_weight_decoding/weight-decoding
experiment=04_weight_decoding/D_reproduced_medium_experiments/behavioral_flow_matching_and_tree_transport
module=$package/src/weight_decoding/behavioral_flow_transport.py
tests=$package/tests/test_behavioral_flow_transport.py
python -m pytest -q "$tests" "$experiment"
ruff check "$module" "$tests" "$experiment"
ruff format --check "$module" "$tests" "$experiment"
MYPYPATH="$package/src:02_behavioral_fingerprinting/behavioral-fingerprinting/src:$experiment" \
  mypy --strict --follow-imports=silent "$module" "$tests" "$experiment"
```
