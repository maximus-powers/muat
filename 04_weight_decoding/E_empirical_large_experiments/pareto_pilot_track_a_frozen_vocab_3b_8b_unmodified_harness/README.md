# Can one fixed checkpoint retain the best donor for each prompt?

**No improvement on open validation.** Against the stock 3B receiver, the champion with the projected 32B contrast gained one correct answer and lost two. At 7B it gained none and lost two. It also fell one answer short of the global mixture with the same projected contrast at each size. At 7B its prose perplexity exceeded the 1.010 limit. The evidence does not support advancing this candidate. Confirmation remains sealed.

The [protocol](PROTOCOL.md) defines the comparison. Each column counts correct answers on 16 open items, for 80 per model. Code measures line comprehension and directions measures navigation. The prose columns compare each model with stock at the same size. Lower is better for both. A positive repetition change above one percentage point fails. Even a change of several points here is based on only four rollouts.

The Min-K screen admitted three of fourteen specialists, Qwen2.5-Coder-3B-Instruct, Qwen2.5-Coder-1.5B-Instruct and DeepSeek-R1-Distill-Qwen-1.5B. Both code models won clusters. No math-only specialist or general instruction model passed. The parameter mergers use two individually compiled donor vectors at 3B and three at 7B to match receiver coordinates. All baseline numbers below are for the restricted two-block implementations. They are not independent reproductions of published full-model results.

The two fixed 32B references had Min-K gaps of 6.59 and 4.93 nats. Both exceed the specialist cutoff of 2. They were excluded from winner selection and the parameter merges. Only the two arms marked with a cone use their difference. Those arms measure sensitivity to the teacher and cannot establish transfer from an entirely clean set of models. The no-teacher arms isolate the screened pool.


## 3B open validation

| Saved weights | Math | Code | ARC | SciQ | Directions | Total | PPL ratio | Repetition, pp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock receiver | 11 | 6 | 7 | 16 | 11 | 51 | 1.00000 | +0.00 |
| **Champion + cone** | **11** | **6** | **7** | **16** | **10** | **50** | **1.00200** | **-8.00** |
| Global convex | 11 | 6 | 7 | 16 | 10 | 50 | 0.99679 | -7.11 |
| Global convex + cone | 11 | 6 | 7 | 16 | 11 | 51 | 0.99643 | +12.15 |
| Champion alone | 13 | 6 | 7 | 16 | 10 | 52 | 1.00197 | +1.68 |
| Task Arithmetic | 11 | 6 | 7 | 16 | 9 | 49 | 0.99662 | +5.43 |
| TIES | 11 | 6 | 7 | 16 | 11 | 51 | 1.00050 | -3.85 |
| DARE | 11 | 6 | 7 | 16 | 11 | 51 | 0.99819 | -4.05 |
| DELLA | 12 | 6 | 7 | 16 | 11 | 52 | 0.99420 | -1.48 |
| Model Stock | 11 | 6 | 7 | 16 | 10 | 50 | 0.99734 | -5.24 |
| EvoMerge | 11 | 6 | 7 | 16 | 11 | 51 | 1.00182 | -12.25 |
| FuseLLM | 11 | 6 | 7 | 16 | 11 | 51 | 1.00727 | -7.71 |
| LoReFT | 11 | 6 | 7 | 16 | 11 | 51 | 1.00389 | -9.29 |
| SVF | 11 | 6 | 7 | 16 | 11 | 51 | 1.00427 | +6.23 |

The 3B code model won three clusters and the 1.5B code model won one. The projected teacher norm was 0.3296 from an initial 9.4349.

## 7B open validation

| Saved weights | Math | Code | ARC | SciQ | Directions | Total | PPL ratio | Repetition, pp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock receiver | 13 | 12 | 8 | 16 | 8 | 57 | 1.00000 | +0.00 |
| **Champion + cone** | **12** | **11** | **8** | **16** | **8** | **55** | **1.01591** | **-4.25** |
| Global convex | 13 | 12 | 8 | 16 | 8 | 57 | 1.00689 | +4.74 |
| Global convex + cone | 13 | 12 | 8 | 16 | 7 | 56 | 1.00709 | +5.83 |
| Champion alone | 13 | 12 | 8 | 16 | 8 | 57 | 1.02804 | +2.67 |
| Task Arithmetic | 13 | 12 | 8 | 16 | 7 | 56 | 1.00568 | +0.79 |
| TIES | 13 | 12 | 8 | 16 | 8 | 57 | 1.00185 | -4.84 |
| DARE | 13 | 12 | 8 | 16 | 7 | 56 | 0.99957 | +1.58 |
| DELLA | 13 | 12 | 8 | 16 | 8 | 57 | 0.99791 | -1.58 |
| Model Stock | 13 | 12 | 8 | 16 | 8 | 57 | 1.00292 | +2.37 |
| EvoMerge | 13 | 12 | 8 | 16 | 8 | 57 | 1.01031 | +5.63 |
| FuseLLM | 13 | 12 | 8 | 16 | 8 | 57 | 1.00151 | +1.38 |
| LoReFT | 13 | 12 | 8 | 16 | 8 | 57 | 1.01126 | +0.79 |
| SVF | 13 | 12 | 8 | 16 | 8 | 57 | 1.03250 | -7.31 |

The 3B code model won three clusters and the 1.5B code model won one. The projected teacher norm was 0.3237 from an initial 9.4349.

## Artifacts and verification

The [3B](results/validate_3.json) and [7B](results/validate_7.json) evidence includes item hashes and scores, guard rollouts, selection scores, layer names, model file hashes and overlap scans. The [summary](results/development.json) is recomputed from those records. The [development manifest](dev_freeze_manifest.json) binds the open artifacts, package dependencies and settings. The [scorer binding](scorer_binding.json) adds the files imported by the confirmation scorer. Files under [diagnostic](results/diagnostic/) document excluded attempts. Their runtime is included in the total.

The measured L4 worker time was 4,077.30 seconds including downloads, unsuccessful attempts and commits. At $0.80 per hour this estimates $0.9061 for GPU time alone. CPU, memory, storage, network and startup charges are separate. The maximum active CUDA allocation in either 32B capture was 1,046,092,800 bytes. The complete receiver models require more memory for validation.

Both native checkpoints live on the Modal volume `muat-frozen-vocabulary-track-a`. Under `open/transfer/`, use `compiled_3/checkpoint/` or `compiled_7/checkpoint/`. Each contains the original tokenizer and configuration, a standard safetensors index and all model weights. The index points to a separate shard for the two attention projections. Loading requires no custom code or routing. No weights are in Git.

Run the following from this directory. The first command works without Git, site packages or a network. The tests exercise a temporary synthetic confirmation export with the actual filenames and verify that a zero paired bound never passes.

```sh
python -S score_frozen.py
sha256sum -c SHA256SUMS
pytest -q . ../../weight-decoding/tests/test_unmodified_harness_track_a_compiler.py
ruff check --extend-select I .
ruff format --check .
mypy --strict .
```

The overlap screen uses all 84 prompts from the five development banks. After the same NFKC normalization, case folding and whitespace collapse as the screen, 54 prompts have an eight-character ASCII window. Of 316 distinct ASCII windows, 314 include digits. The other two are ` a)cedar` and ` b)cedar`. None contains the common English fragments ` of the ` or ` answer:`. ARC-Challenge is an open task here. An overlap on a reserved task remains possible and would stop the run after reservation.

The read-only CPU preflight requires the independently recorded scorer binding digest. It rehashes both checkpoint directories and every alternative attention shard. It grants no scoring authority.

```sh
python confirmation.py preflight --approved-binding "$BINDING_SHA256"
```

A future run requires an independent approval in the approvals dictionary keyed by the binding. The reference must be `human:<UUID>` with a lowercase, hyphenated UUID. A reservation is single use even on failure. After committing and reloading the lock, the worker checks the input owner, call ID, approval, binding and zero retries against the persisted claim. It rehashes both checkpoints and every alternative shard before preparing any reserved items.

Only a completed export can be recovered read-only. Recovery compares the receipt with both the dictionary and the lock. The default offline command checks the development freeze first and automatically verifies any export under `results/heldout_stage2/`. The explicit `python -S score_frozen.py replay --verify` also requires that export to exist.

Keep the scoring call's `claim_commitment_sha256` separately. Set `MUAT_CLAIM_COMMITMENT_SHA256` to that value for independent offline verification. Without an external copy, replay checks internal consistency but cannot authenticate a wholesale replacement of the export and its hashes.

To reproduce development, provision fresh study storage, install the three editable domain packages described in the repository instructions and use Modal 1.7.0 with Python 3.12. Use the recorded model map unchanged. Run `python develop.py capture` followed by the model keys in [models.json](models.json), then `python develop.py validate 3 7`. The original records and checkpoints are protected from replacement. The image verifies the upstream lm-eval 0.4.13 wheel before installation. Rebuilding a freeze with `python freeze.py` on new observations produces a different binding.

## Verification record

The [read-only preflight](preflight.json) found zero claims, locks and outputs after verifying the binding. The study and compiler tests reported `37 passed in 2.27s`. Both Ruff 0.14.9 and 0.17.7 passed import checks and formatting on the Python sources. Strict mypy reported `Success: no issues found in 15 source files` with both safetensors 0.6.2 and 0.8.0. The workspace used Ruff 0.14.9. Both `pnpm check` and `pnpm lint` reported `3 successful, 3 total`.

The separate archived model-zoo suite reported `1 failed, 871 passed, 6 warnings in 455.81s` with its pinned dependencies. The historical billing assertion expects three allocation transfers and observes eleven. The same assertion failed on the unchanged starting revision.
