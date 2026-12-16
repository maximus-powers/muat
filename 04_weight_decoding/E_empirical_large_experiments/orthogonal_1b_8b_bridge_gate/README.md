# Orthogonal bridge study, 1B to 8B

[Validation tables](results/validation.md) | [Earlier letter audit](results/open_split_competence_audit.md) | [Confirmation protocol](stage2_scorer/README.md)

The largest tested specialist is nominally 7B. The 0.5B checkpoint anchors the lower scale rung. All eleven open checkpoints enter the routing comparison. A separate base 7B endpoint is reserved. This is an empirical test of these algorithms on a generated panel.

## Development

Use Python 3.12 and the versions in [the manifest](results/dev_freeze_manifest.json) with the three editable domain packages. Work from the study parent with the authoritative volume mounted at `/vol`. Set `HF_HOME` to the study's `hf` directory under `/vol/refinement_state`. The capture command resumes completed files. Use a clean study cache for a new experiment. Do not rerun development on the frozen state.

```sh
python -m orthogonal_1b_8b_bridge_gate.content
python -m orthogonal_1b_8b_bridge_gate.development
python -m orthogonal_1b_8b_bridge_gate.freeze
```

The panel assigns complete families to splits. Development renders only screen, probe, fit and validation. Fit labels are absent. The earlier audit remains an eight-model letter readout. For content scoring we replace its last instruction and score one ASCII space followed by the complete answer. The null prefix is `Answer:`. Conditional and null log probabilities use full native vocabularies and the same continuation byte count. Select the best of 0, 0.5 and 1 times the null score by screen plus probe accuracy, breaking ties toward the lower coefficient. Center over the four options. The alphabet is shared by content, even when token counts differ. Transformer paths share a causal root with reset positions and masked siblings. The recurrent model uses independent trajectories.

The 4,096 strings in the common lexicon come from the intersection of the eleven decoded vocabularies, ordered by worst token ID then text. Each response subtracts its mean logit across those strings. No tag enters the primary predictor. Training the competence weights uses labeled screen and probe examples. Label-free refers to inference only.

## A. Routing

Center the average prompt CLR over training prompts, normalize and run spherical clustering with farthest-point seeds. The fallback is the strongest open donor on those 450 examples. Within cluster, bound each paired gain by its mean minus z standard errors. Require two discordant items and a positive bound. Route to the best challenger or pool qualifying centered logits with smoothed inverse log-odds variance weights. Validation selects K, z and pooling. The tag control uses domain membership with the same development labels. The shuffle permutes cluster assignments across validation. Uniform averages all donors.

## B. Compilation

For each of 300 unlabeled prompts, include its root and all four completed paths. Each parent fans out to 40 different shared strings sampled without replacement. Pool teacher CLRs using A's fixed prompt weights. For each prefix solve a regularized local inverse through the receiver's RMS normalization and readout. Approximate late residual transport by the identity. Weight input second moments by each branch's categorical Fisher trace contribution, accumulated in bounded batches with StreamingProbeAccumulator. Only calibration prose supplies anchor moments.

Use 384 fixed input columns of each of the last three MLP output projections. Whiten by regularized anchor covariance, retain 320 generalized directions, eliminate linear outputs by ridge variable projection at each candidate rank, then jointly solve the concatenated design with cross-layer terms. One common dyadic step for all layers must satisfy both 1.0100 perplexity caps. Select by validation accuracy then smaller rank. Report technical prose separately. The initial calibration-only run is preserved. General prose became an acceptance panel after that failure.

The cyclic comparison uses two rank-8 partial-residual passes. Other controls permute targets or randomize input subspaces. Linear and TIES merge five native SmolLM2 task vectors trained on the separate contiguous fit domains with shared bases. TIES keeps the largest fifth of each vector by magnitude and averages sign-agreeing entries. Inference reloads only the merged native checkpoint. Absolute perplexity is computed from pooled next-token loss over each panel, excluding first tokens.

## C. Scale forecast

Use the 0.5B prompt CLR to define eight clusters. For the open backtest, fit 0.5B and 1.5B temperatures using screen and probe NLL. Require nonincreasing cluster NLL ending below log(4). Minimize forward KL to open 3B on screen and probe over damping and power. Evaluate the untouched validation families with 1.5B controls. For the final frozen rule, calibrate three temperatures on validation and use the three-rung training gate. Extrapolate the latest log-size velocity only on sign agreement, capped by the previous speed, with horizon factor (1 - exp(-power * horizon)) / power. The endpoint uses the 3B prior coefficient. Zero damping is a valid null. No scale claim follows from fitting this rule.

## Verification

Run `python score_frozen.py` from this directory. The standard-library checker verifies local code and tables, and verifies volume artifacts when the study volume is present. The manifest commits reservation identifiers only for the sealed split. The single-use scorer requires separate authorization.
