# Can one compact model recover a cross-family behavioral target?

The validation results separate the quality of a four-choice target from the performance of a receiver after merging weights. [Validation tables](results/validation.md) give the full prefix curves. [Machine-readable results](results/validation_summary.json) include screen decisions, both observables and the realization gaps.

The routed target solved 89 of 96 validation items. Qwen Coder solved 88 and the soft mixture solved 87. These scores include the data used to calibrate the router. SmolLM2 improved from 52 to 60 with cyclic decoding and to 78 with a parallel step. Qwen 0.5B stayed at 81 with cyclic decoding despite lower forward KL. Joint and parallel decoding reached 82 and 83. Shuffling fit targets reached 85 with worse KL, so these accuracy changes alone do not establish faithful transfer.

The combined analogy target solved 70 items. Subtracting the larger base instead gave 47. The cyclic realization solved 58 at an anchor perplexity ratio of 1.006440. These are development observations on a small templated benchmark.

## What each model sees

Assign 160 prompt IDs per domain by SHA-256 before constructing examples. Per domain the screen, probe, fit, validation and reserved sizes are 16, 24, 48, 24 and 48. The four readings of each of 40 facts stay together. Screen and validation prose have expected shortest-choice accuracy 0.25 under random tie breaking. Repeated templates and shared algorithms limit conclusions about transfer to novel tasks.

Python runs only fixed templates with restricted builtins and six checks. SQLite runs each continuation on a new seeded database and compares sorted rows with a Python reference. Arithmetic uses integer or rational answers with three erroneous derivations. Prose uses a fixed answer key. Every materialized item must have exactly one passing candidate. The development runner constructs 448 examples. It commits the other 192 IDs without generating their prompts, answers or emissions. The scorer verifies the remaining raw prompt hashes and oracles after the single-use claim.

The [model table](models.py) pins upstream repositories and revisions. The four specialists use three tokenizer families. SmolLM2 and TinyLlama both use the Transformers Llama implementation. The third architecture in the full study is GPT-NeoX. We sum FP32 token log probabilities from BF16 causal forwards on separately encoded prompt and continuation tokens, checking that the joined tokens recover the text. Padding is on the right and only real continuation positions contribute. The uniformly frozen observable is softmax over total scores divided by completion bytes. Total likelihood produced severe calibration errors for smaller Pythia models and both weight merges.

## Comparisons

- **Specialist composition.** Require screen choice NLL below uniform four-way chance in each domain. TinyLlama missed math. Choose the backbone by overall accuracy on the 64 screen and 96 probe items. Within each domain, nominate the passing specialist with lowest pooled NLL on those same items. Switch from the backbone only if its NLL minus the nominee's NLL strictly exceeds the domain margin. Maximize validation accuracy per domain over 0, 0.01, 0.02, 0.05 and 0.10 nats, preferring the largest margin on ties. The margin is zero for math and 0.10 elsewhere. At inference the domain tag selects Math for symbolic math and Coder everywhere else. The soft_routed_mixture control normalizes exp(-32 times probe NLL) over passing specialists. The uniform pools use all four specialists. Linear averaging and a per-tensor TIES control with 20 percent magnitude retention combine Qwen Base, Coder and Math only.
- **Analogy.** Add the centered Coder or Math log ratio against Qwen 0.5B, or their sum, to SmolLM2-360M on the common choice alphabet. This compares compact receivers across tokenizers. The differences include model scale and specialization. The combined_same_scale_base diagnostic retains subtraction of Qwen 1.5B, which already got all Python and SQL choices right. Choose beta separately by validation choice NLL from 0.25, 0.5, 1 and 2. Code and the same-scale diagnostic use 0.25. Math and the compact combined target use 0.5. Compare direct donors, sign reversal and rotated rows. Decode the combined target with all schedules and the separate targets with the one-shot decoder.
- **Scale.** Pythia-70M missed the prose screen and 160M missed math. The ladder is a fixed diagnostic. The 160M model had KL 0.035679 from the observed 410M distribution. Temperature scaling improved this to 0.026149. The best positive secant multiplier, 0.125, gave 0.043704. The directional test retains that positive multiplier because zero would remove the intervention. This decision followed development inspection. Use measured total parameter counts for open models, nominal 1B and 1.4B endpoints, and rescale the first log-size interval for the curvature diagnostic. The package uses gamma equal to one for an unchanged endpoint. The recorded step is gamma minus one. The two larger models remain sealed.

## Weight realization

Fit receives query text and teacher distributions only. For each of the last two MLP output projections and the vocabulary head, pool each sequence's input across valid positions. The leading 64 left and right directions come from the uncentered second moments of these inputs and their linear outputs over 768 continuations and 64 anchors. The input penalty is identity plus the projected anchor second moment divided by its mean diagonal. Untie a shared vocabulary head before editing to keep input embeddings fixed.

The decoder differentiates centered byte scores per continuation. It solves the damped dual normal equations, takes four spectral right directions and eliminates the left coefficients conditional on those directions. This is local variable projection, without a global optimality guarantee. Cyclic updates revisit eight slots in three forward and reverse sweeps. Intermediate prefixes are first-pass snapshots. Greedy and both shuffled controls make one forward traversal. The domain swap rotates fit targets by one domain. After rank truncation, evaluate steps of 0, 0.03, 0.06, 0.12, 0.25, 0.5, 0.75 and 1. Reject candidates above 1.01 times the unmodified receiver's perplexity on the 64 unlabeled anchors. Minimize exact forward KL on the probe panel among feasible steps, preferring smaller steps on ties. Zero preserves the current weights. Cached prefix replay must match the full hidden states exactly.

Joint flow makes four half steps. Parallel decoding takes one ridge step. Both truncate to the same per-layer budget for each prefix. Scale the complete proposed edit by the first feasible value in 1, 0.75, 0.5, 0.35, 0.25, 0.15, 0.1, 0.05 and 0, using only anchor perplexity. Matching maximum rank does not match compute or accepted rank. Final evaluation uses plain native weights with all temporary hooks removed. The cache stores orthogonal factors and small cores sufficient to reconstruct each delta. Report forward KL from target to receiver and verifier accuracy separately. A categorical target alone has no token likelihood or anchor perplexity. Anchor perplexity uses all tokens following the first word, and a ratio above 1.01 fails.

## Reproduction and audit

Use Python 3.12 and the versions in the [manifest](results/dev_freeze_manifest.json). Install the domain package editable from ../../behavioral-refinement. Set HF_HOME=/vol/hf_cache. In a fresh development volume, run the following from this directory.

```sh
python collect.py
python fit_receivers.py
python freeze_dev.py
python score_frozen.py
ruff check
ruff format --check
mypy --strict .
pytest -q
```

On a retained volume use only the integrity check and tests. The freeze binds development sources, package files, snapshots and fitted tensors. Repeated fits can differ under GPU arithmetic. The retained digests identify this run. [Scoring protocol](stage2_scorer/README.md) specifies the three paired comparisons. No population or theorem claim follows from this study.
