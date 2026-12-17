# Does bridge-only shrinkage improve cross-modal retrieval?

On 64 new open interventions the rank-16 model retrieved 191 of 384 directed matches in its top five. Active differences retrieved 195. Regularization improved on the isotropic chart by 57 matches but did not beat the active baseline. This comparison concerns identification of paired interventions across modalities.

| Method | Historical open replay | Fresh open panel |
| --- | ---: | ---: |
| Active LogDet differences | 209/384 (54.43%) | 195/384 (50.78%) |
| Uniform ZCA with the top direction removed | 148/384 (38.54%) | 134/384 (34.90%) |
| Moschella relative representation | 83/384 | 92/384 |
| Platonic mutual top-ten overlap | 60/384 | 71/384 |
| Low-rank Tikhonov | 199/384 | 191/384 (49.74%) |

The historical reference comes from the atlas open features at commit `17a6179465d3b91e15715950adb2d8c3308815c8`, SHA-256 `1bf21944bb07034a18ef2fdc39a14e54bedb1f40ad81bc2467710d39eede5975`. The final row applies the new method to those stored features. The fresh run shares one L4 extraction of Pythia-160M, ViT-base-patch16-384 and Whisper-base with the [atlas](../../E_empirical_large_experiments/wild_hub_10k_atlas_and_isotropic_rosetta/README.md). Charge the shared [call](results/compute_cost_receipt.json) once. Model inference runs on the GPU. NumPy and SciPy fit and score the resulting features in the same worker.

The pinned MiniLM WordPiece tokenizer found no shared sequences of 10, 11, 12 or 13 token IDs between the open prompts and the benchmark formats or paired canaries. Each string is encoded independently without special tokens. Word shingles of lengths 8 through 13 also had zero matches. The [certificate](results/screening.json) covers all open prompts before masking.

The effective tokenizer determines the rendering for every measured row. A declared template, including one inherited from an adapter's base, sets `chat_template` to true and `chat_template_status` to `native_chat_template`. Without a template, raw continuation sets them to false and `missing_chat_template_raw_fallback`. A declared template that fails rendering or answer checks is excluded. Raw rows count toward coverage but cannot become instruction champions. The same provenance checks apply during replay.

Of the 558 atlas profiles, 440 used native templates. The two streamed giants remain separate contrasts, leaving 438 candidates before the per-family screens. The 118 raw profiles remain in the diagnostic matrix only.

## Fit and evaluation

Keep the 128 original bridge pairs and 64 selected anchors. For each modality pair, subtract each bridge mean, whiten only the supported singular directions with the factor $(\Sigma_{\mathrm{bridge}} + 0.001 I)^{-1/2}$, then compute the top 16 paired directions of the regularized cross-covariance. Fit only on the 128 bridge rows. Project queries independently. No query contributes to centering, whitening, canonical axes or parameter choice. The tests perturb a query and check that the fit inputs remain identical.

The [comparison](results/comparison.json) stores integer similarity grids at trillionth precision, conservative top-five ties, directed hits and assignment certificates. Three modality pairs and two directions per pair give six searches per scene. The open panel excludes prior open scenes from its queries. The reserved continuation draws 96 new pairs with seed 928745 after the claim barrier.

## Who is eligible for each task family?

The [matrix](results/eligibility.json) uses the atlas token scores on 11 modern and two legacy diagnostic pairs. The [roster](results/roster.json) records the strongest eligible donor on each arithmetic vertex and keeps the two streamed giants as separate contrasts. For each operation, take the mean four-choice hit rate across eight interleaved folds minus 1.96 standard errors. Exclude the 18 flagged strings before selection and break ties by repository name. These scores rank behavior on development probes. They do not estimate benchmark accuracy.

Of 558 donors, 262 triggered the GSM8K screen. Of those, 86 passed all 11 modern screens. All five distinct donors chosen for at least one modern vertex failed the GSM8K screen. A global veto would have removed all five. The 32B and 72B contrasts passed nine and ten modern screens respectively. Both failed the two legacy screens.

Each task family has one open diagnostic pair, including format-matched examples. A bottom-20% log-likelihood advantage above two nats excludes only that family. The GSM8K pair uses the public Natalia training question and a name substitution. Vocabulary, tokenization and shared lineage can also produce large gaps. The diagnostics cannot prove memorization or certify that a model is free of benchmark contamination.

## Replay

Run `python -S score_frozen.py` for portable verification. Use `python compare.py ../../E_empirical_large_experiments/wild_hub_10k_atlas_and_isotropic_rosetta/results/charts.json` to recompute identification, `python harvest.py` to rebuild the roster and `python -m pytest -q` for protocol tests. Keep the original pinned artifacts for verification. Use the atlas detached charts job for new extraction.

The read-only command is `python stage2_cli.py preflight --binding "$BINDING"`. Only after separate approval, run `python stage2_cli.py score --binding "$BINDING" --authorization "human:$UUID"` once. Record the printed claim commitment independently. Export with `python stage2_cli.py export --binding "$BINDING"` and check with `python -S score_frozen.py --commitment "$COMMITMENT"`.
