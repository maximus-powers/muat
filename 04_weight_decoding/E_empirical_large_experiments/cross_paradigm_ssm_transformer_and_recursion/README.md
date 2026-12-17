# Recurrent to transformer transfer

The edit answered 2 more questions correctly than stock on the open GSM8K slice using the upstream flexible extraction filter. These 64 questions are shared development data. Differences are descriptive. Stage 2 remains sealed.

| Export | Flexible | Strict | Natural EOS | Repeated token four-grams |
| --- | ---: | ---: | ---: | ---: |
| Stock | 26/64 | 8/64 | 63/64 | 7.701% |
| Edited | 28/64 | 7/64 | 64/64 | 8.311% |

## Intervention

Mamba 370M supplies unlabeled next-token responses on raw probe text. The transformer sees its own native chat template. After one ridge step, two more steps each revisit the half of the fit bank with largest remaining error. Mamba is a source of features only. The measured model is the exported transformer. This comparison does not isolate the effect of recursion.

The receiver is Qwen2.5-0.5B-Instruct at the revision in the [manifest](results/dev_freeze_manifest.json). A common alphabet of 2,048 decoded strings supports the fit. The rank-eight regularized canonical chart is fit on 32 probes. Its cosine diagnostic uses 32 distinct selection prompts. Sixteen other passages form the covariance bank. The [screen](results/screen.json) covers all 15 bank pairs, including the 320 demonstration slots and 64 open questions as a single benchmark bank. It checks word and receiver-token shingles, 50-character windows, syntax and MiniLM cosine below 0.50. The blinded screen reads reserved question text only. It cannot rule out pretraining contamination.

## Measurement and custody

Both exports use the stock tokenizer's native template. Unmodified lm_eval 0.4.13 scores the first 64 GSM8K test rows with five upstream demonstrations per question, greedy generation, 1,536 tokens and no paragraph stop. We require at least 26.8% flexible exact match on open stock before evaluating any edit. This is a protocol threshold for the Qwen receiver. This slice need not reproduce a full benchmark average. See [stock JSON](results/stock.json) and [edit JSON](results/edit.json). Repetition is the mean duplicate token four-gram fraction before the first EOS on 64 separate calibration prompts. Require at least 50% completion and at most one percentage point below stock.

Use Python 3.11 with the three editable packages and Modal 1.7.0. From this directory, `python develop.py stock` and `python develop.py edit` launch fresh open measurements. The shared runner lives in the cross-family synthesis directory. `python -S score_frozen.py` checks a plain archive. `python stage2_cli.py preflight` reads the claim, lock and output state. The [binding](stage2_scorer/scorer_binding.json) reserves 128 screened ARC-Challenge questions for one separately authorized comparison of upstream zero-shot accuracy. A committed lock and both checkpoint inventories must survive reload before the harness opens those items. Offline verification of a released receipt uses OpenSSL 3.

The [manifest](results/dev_freeze_manifest.json) pairs each arm's binary `outcomes` with question hashes in the original open split order. The `paired` entry reports edited minus stock accuracy, a percentile interval from 10,000 paired bootstrap draws (seed 1729), and a two-sided exact sign test on discordant answers. The checkpoint and calibration records retain their original call IDs. The open evaluation has a separate call ID and UTC times.

Replay from a repository archive that includes the package sources and shared scorer. A future confirmation requires the binding digest and a lowercase `human:<UUIDv4>` token in `MUAT_HUMAN_AUTHORIZATION`. The current token was disclosed in historical receipts and is revoked. Scoring is disabled until a human provides a fresh private token digest and the updated binding is reviewed. With that environment variable set privately and BINDING set to the reviewed binding file digest, run `python stage2_cli.py score --binding-sha256 "$BINDING"` once. The signed receipt records the token digest and its study-specific commitment. Anyone holding the token can authorize a run. After the claim and lock survive reload, stock must reach 25% on ARC-Challenge before the edited run can start.

The earlier synthetic experiment and its records remain available in [repository history](https://github.com/maximus-powers/muat/tree/17a6179465d3b91e15715950adb2d8c3308815c8/04_weight_decoding/E_empirical_large_experiments/cross_paradigm_ssm_transformer_and_recursion). Its prior claims remain spent.
