# Generalist manifold denoising and fusion

Can an ensemble construct a target that beats each donor before any weight decoder is trained? The observation is an aligned vector of continuation scores. The interventions change how those scores are combined or which donor supplies the next answer. The outcome is exact accuracy on generated problems. A reduction in forward KL measures prediction of a later checkpoint, a separate question.

[Development comparison](results/validation.md) | [Coverage by composition](results/coverage.json) | [Frozen inputs](results/dev_freeze_manifest.json) | [Scorer binding](stage2_scorer/scorer_binding.json)

## What development showed

The selected single-pass consensus scored 163/320 versus 129/320 for the best direct donor. On composites it scored 30/128 versus 36/128. Allowing a handoff raised final accuracy to 58/128 versus 40/128 for shuffled routing and 40/128 for the best donor used twice. Both intermediate and final answers were correct on 54/128 routed and 24/128 shuffled cases. On 44 items no single donor got both steps right. Routed handoff got both steps right on 14 of those. This retrospective subset cannot serve as an independent test.

The clearest difference was logic to Python (25 versus 12 final answers out of 32). On SQL to fractions both methods scored 11/32. On logic to fractions the routed method lost by one. Cluster weighting alone matched overall consensus accuracy. None of the three descriptive validation intervals excludes zero. Model selection used this split. There is no confirmatory result, proof of an off-domain deficit for every specialist, or demonstration of weight synthesis.

## Motivation and limits

Earlier studies reported disappointing linear secants ([label-free flow](../label_free_lcb_and_post_emergence_flow/), -0.000803 nats, and [orthogonal bridge](../../../04_weight_decoding/E_empirical_large_experiments/orthogonal_1b_8b_bridge_gate/), -0.035187 nats) and little gain from [single-model clamping](../compact_anchor_and_verifier_purification/) (+0.39 percentage points). Those designs differ in model bank, scales and panels. This comparison reimplements the uniform log pool and secant on the same readings as the new rules. No external leaderboard result is reproduced here.

[RouteLLM](https://arxiv.org/abs/2406.18665) studies learned model selection from preferences. [LLM-Blender](https://arxiv.org/abs/2306.02561) ranks and fuses candidate text. We choose among four possible content values instead. [Alain and Bengio](https://arxiv.org/abs/1211.4246) relate regularized reconstruction to local density under assumptions about the training criterion and limiting regime. Density need not track correctness. If all seeds confidently agree on the wrong answer, agreement and paraphrase stability can both reinforce the error. Two identical observed trajectories can have different future checkpoints. No deterministic forecast can recover both.

The following labels refer to [Paper 1](../../../05_papers/paper1_muat/).

- Section \ref{sec:mean} Theorem \ref{thm:mean} bounds the mean worst-input error for uniform rank-one projections and norm-bounded Lipschitz generated matrices. At row count r below ambient dimension n and sensitivity L at least four, the order is L to the power -r. We report family differences because means can hide failures. The rate does not transfer to this panel.
- Appendix B Proposition \ref{prop:pair} rules out continuous ordering of an unordered pair of planar points and gives a bilinear example where averaging equivalent rows fails. We align content coordinates, leaving weights separate.
- Section \ref{sec:mixtures} Theorem \ref{thm:muat}, the Meta Universal Approximation Theorem, equates arbitrarily accurate continuous finite mixture realization with equality of selection and observation errors on the paper's compact problems. Zero error additionally requires target agreement on observation fibers.
- Corollary \ref{cor:parallel} gives a sufficient condition via dense realizable behaviors and continuous weighted parallel outputs. Hard donor selection can be discontinuous. These hypotheses have not been established for a single decoder here.

## Measurement and learning

Use the pinned HuggingFaceTB/SmolLM2-135M revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2. The 134,515,008 trainable parameters start from the same weights. Four data seeds (101, 211, 307, 401) per domain give 24 donors across Python, SQLite, exact fractions, Boolean logic, counter tracking and short prose. Full AdamW updates use batches of 32 with eight examples per value, learning rate 0.00002, gradient clipping at one and BF16 autocast. Save BF16 snapshots at updates 4, 32, 60 and 88 while keeping the training parameters in FP32.

The first [pilot](results/pilot.txt) used unbalanced batches, wide operand ranges and 52 steps. Python accuracy on 64 sampled training-family problems reached only 11/64. The [second pilot](results/balanced_pilot.txt) changed the sampling, distractors, ranges and budget together. Python reached 53/64. Tracking remained weak at 17/64. These draws can repeat training examples. They diagnose learnability and cost, with no attribution to an individual change.

Score the literal content 0, 1, 2 or 3 immediately after the answer prefix. Each is one token and one ASCII byte. Divide full-vocabulary log probability by byte count and center across alternatives. This avoids choice-letter ordering. A prior over numbers can remain. The validation JSON records all donor histograms. The alphabet, arithmetic and prose are narrow. This is a controlled panel of small procedural tasks.

Family indices 0-3 train the donors. Indices 4-5 provide 320 probe items, 6-9 provide 640 fit items and 10-11 provide 320 validation items. A family is one domain or ordered domain pair and one generator form. The sealed plan reserves indices 12-19 with 12 items per family across 40 structured single-hop and 32 composite families (864 items). Prose is development-only. Source and destination forms of a composite remain in the same split. Forms can share operations, vocabulary and difficulty. Bootstrap uncertainty conditional on these template families does not guarantee power or independence across related tasks.

- The autoencoder encodes the 1,280 coordinates of each donor-stage probe fingerprint into 12 values. A second encoder combines this code with the four new scores into eight coordinates. Gaussian corruption and cross-seed mean reconstruction regularize both readouts. A nonlinear residual step uses early and mid codes to forecast late behavior. Probe and fit data alone determine the model. The classification readout uses reconstructed specialist scores and the same weights as consensus.
- The router fits 12 spherical prompt clusters using the unchanged behavioral-algebra 0.3.0 package. Each donor gets a Beta(1,1) smoothed correctness estimate and a lower score of mean minus 1.645 posterior standard deviations. Weight by inverse variance times the exponential of 12 times this score. Consensus adds twice the fraction of agreeing seeds and subtracts three times the orbit probability L1 distance in log weight space. Average the two paraphrase logits. The lower score is a heuristic under dependent tasks.
- Calibration includes 384 verified open trajectories. SQLite queries, a finite Boolean satisfiability check, a fixed Python program table and exact Fraction arithmetic run only on probe and fit. The ProbeFit-Verifier-Clamped-Target table in verified_targets.json on the Volume contains prompts, verified prefixes and one-hot targets for each hop. It is a training artifact. Validation and confirmation use the labels assigned by construction only after prediction.
- Handoff takes the largest precision-adjusted cluster score on the first prompt and again on the next prompt containing the predicted integer. Neither task metadata nor a correct prefix enters inference. The shuffled control permutes assignments separately at each hop using seed 5811. Each decision reads two one-token actions from the same precomputed bank. All four possible second prefixes are cached without labels. This compares logical call budgets, without claiming a reduction in capture cost. A same-donor control follows its own first answer. Single-hop items use consensus for the handoff rows.

## Frozen decision rules

A uses the better validation accuracy of consensus and autoencoder with ties favoring consensus. Compare with the maximum aggregate direct accuracy across all 24 individual donors. B uses composites only and compares routed handoff to the largest aggregate accuracy among shuffled handoff, all direct donors and every donor used for both hops. Including the last group strengthens the requested control. Maxima are computed after aggregation, never item by item.

C averages KL(actual late || forecast) over donors and items. Subtract nonlinear KL from the smaller aggregate KL of mid and twice mid minus early in centered logits. Positive is favorable for all contrasts. The classification secant instead fits a line through the first three equally spaced measurements to predict the specialist endpoint. The last two points alone supply a second control.

For each contrast use 10,000 paired whole-family resamples with replacement, seed 41819. Recompute extrema within each draw. Report percentile intervals with two tails of 0.05 / 6 each. Success requires a strictly positive lower endpoint for that contrast. No post-selection filtering, temperature tuning or reruns on confirmation.

## Reproduction and custody

Use Python 3.11, the manifest versions, and editable behavioral-algebra from this checkout. Work here with muat-refinement-vol mounted at /vol. Training state belongs under /vol/refinement_state/generalist_manifold_denoising_and_fusion/. Use a clean isolated reproduction Volume for retraining. Keep the frozen originals intact.

```sh
python bank.py pilot
python bank.py
python capture.py
python development.py
python -S diagnostics.py
python freeze.py
ruff check .
ruff format --check .
mypy --strict .
pytest -q
sha256sum -c SHA256SUMS
sha256sum -c stage2_scorer/SHA256SUMS_STAGE2
python -S score_frozen.py
python -S preflight.py
```

The synthetic preflight uses fabricated paired correctness and KL arrays in a temporary directory. It exercises replay and rejects altered summaries. It imports no generator. The separate [scratch proof](results/scratch_proof.json) records an inert mounted CPU commit and reload.

Stage 2 remains sealed. Only a separately authorized human may initiate the mounted scorer from this directory with both --claim-binding-sha256 (the SHA-256 of stage2_scorer/scorer_binding.json) and --human-authorization (the human approval reference). The approval reference is an operator attestation, without cryptographic identity verification. The scorer repeats the CPU scratch proof, verifies the frozen files, reserves the unique dictionary key with skip_if_exists and commits the exclusive lock before rendering. A partial failure after reservation consumes the attempt. Never reset either guard. Recover persisted outputs through a fresh reader. Run `python -S score_frozen.py replay --verify` on the four returned files under results/. No Git history or network is required for replay.
