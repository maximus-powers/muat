# What does a 10,000-upload catalog measure?

Of 5,000 open uploads, 558 yielded complete behavioral fingerprints. The other 5,000 uploads have no reported behavioral scores. The [catalog](manifest.json) records public Hub revisions and the [headers](headers.json) give the disposition of each open upload. The catalog spans modalities. Only the text subset with a supported causal inference path enters the behavioral index. The cross-modal comparison uses three separately pinned [controls](controls.json).

| Open disposition | Count |
| --- | ---: |
| Unsupported files, architecture, size, precision or dependencies | 4,160 |
| Duplicate weight objects on the same base | 35 |
| Template or single-token answer boundary failed | 238 |
| Other load or format failures | 6 |
| Nonfinite responses | 3 |
| Full 256-probe scan using the tokenizer template | 440 |
| Full 256-probe scan using raw continuation | 118 |

The pinned MiniLM WordPiece tokenizer found no shared sequences of 10, 11, 12 or 13 token IDs between the open prompts and the benchmark formats or paired canaries. Each string is encoded independently without special tokens. Word shingles of lengths 8 through 13 also had zero matches. The [certificate](results/screening.json) covers all open prompts before masking.

The effective tokenizer determines the rendering for every measured row. A declared template, including one inherited from an adapter's base, sets `chat_template` to true and `chat_template_status` to `native_chat_template`. Without a template, raw continuation sets them to false and `missing_chat_template_raw_fallback`. A declared template that fails rendering or answer checks is excluded. Raw rows count toward coverage but cannot become instruction champions. The same provenance checks apply during replay.

The three `smollm2-finetuned-chat-instruct-full` uploads by itzmohsen, LucyK222 and xuerin and the ChatSalad upload by concedo had neither a template in the pinned tokenizer configuration nor a separate Jinja template. All four used raw continuation.

The 5,000 committed survey headers contain three `range_http_404` exclusions and zero `metadata_error_ValueError` entries. The 1,693 missing-safetensors catalog entries have no inferred HTTP status.

HTTP 401, 403, 404, 410 and 451 indicate missing or restricted entries. All other failed range reads, including malformed 200 and 206 responses, count against reserved coverage. Transport failures and unknown metadata read errors count as infrastructure failures.

## Probe and retrieval diagnostics

All 805 admitted candidates were attempted. Native chat templates take precedence over repository names. The [measurement rows](results/open.json) include the final result after rechecking failed templates with the declared special tokens. The 16-probe check rejects nonfinite or collapsed responses. It never ranks specialists by similarity or accuracy. Of 559 timed gates, 16 missed 80 ms. Median time was 52.45 ms and the maximum was 120.21 ms. All 374 timed adapter swaps finished within 500 ms after prefetch, with median 30.78 ms and maximum 114.85 ms.

The two Qwen2.5 contrasts used all 17 and 37 weight shards respectively. Both tokenizers declared templates. Peak active-layer allocations were 576,156,672 bytes for 32B and 837,825,536 bytes for 72B. Their health checks use the first 16 rows of the streamed pass and have no separate timing. A smaller [parity check](results/parity.json) obtained 32 of 32 identical choices and mean hidden-state cosine 0.99955. The [L4 receipt](results/compute_cost_receipt.json) includes one shared chart extraction.

The [CPU screen](results/screening.json) found no exact, 8- or 13-token, 50-character or syntax-tree matches to the blinded signatures and canaries. The hashed lexical and pinned semantic cosine checks flagged 18 of 256 strings in total. Mask those coordinates before retrieval. The largest retained cosines were 0.49484 and 0.49953 at a cutoff of 0.50. The planted-output control caught all 278 validation exposures with one false positive. The separate [per-family screen](results/eligibility.json) uses one diagnostic pair per family. Neither diagnostic establishes training-set membership.

After the planted-control rule and grouping by base revision, 37 lineage queries searched 149 disjoint lineages. The approximate index recovered all exact top-ten neighbors at a median of 0.214 ms. A second test used 10,000 observed four-probe blocks, with 128 queries drawn from eight other lineages. It recovered all top-ten neighbors at 1.214 ms median. Blocks and simulated stress tests do not increase the checkpoint count. Results concern fingerprinting, retrieval and donor selection. They do not establish generative question-answering performance.

## Cross-modal retrieval

Fit on 128 bridge interventions using 64 fixed active coordinates. Evaluate on 64 new paired interventions across text, image and audio. For each of three modality pairs search in both directions. The isotropic chart removes one principal direction, applies ZCA on the supported span and uses bridge empirical ranks. It retrieved 134 of 384 directed matches in its top five, versus 195 for active differences. A paired bootstrap resampling whole interventions gave a 95% interval of -97 to -26 for the difference in hits. The [bridge shrinkage study](../../D_reproduced_medium_experiments/tikhonov_shrinkage_rosetta_and_per_benchmark_harvester/README.md) uses the same extraction.

## Reproduction and custody

Use the committed catalog for replay. The open seed is 771343. The [metadata split](separate.py) uses seed 928747 for replacements. All 5,500 reserved names across the two catalogs are distinct and absent from both current open sets and historical catalogs. This checks repository names. Distinct repositories can still share weights. Survey pinned metadata with ranges of at most 65,536 bytes, checking object identity across chunks. The bounded recheck confirmed 215 oversized JSON files. Only exact LFS identities with matching adapter dependencies can suppress measurement. Four-bit weights cannot stand in for a parent.

The first confirmation (`template_aware_v1`, call `fc-01MA1FPSFRNDHBPQ7S9Y6EANKJ`) produced no measured donors. All 495 progress messages reported HTTP 429. The worker logged a sample of attempts, so this count does not identify every failed request. The empty donor set reached `eligibility` before the coverage check and raised `ValueError`. The logs contain no held-out scores. The original claim and lock remain preserved read-only with zero output files.

The new reservation `template_aware_v2` retains the original 5,000 open and 5,000 reserved repositories, with no overlap. The open measurements, bridge, chart parameters, Min-K threshold and coverage criteria are unchanged. Both stages require paired fingerprints and canaries. Confirmation checks coverage before Min-K and chart extraction. It requires at least 100 measured donors and allows at most 250 infrastructure failures. An empty cohort stops with the recorded failure reasons.

Confirmation uses authenticated Hub reads with at most eight survey workers and three prefetch workers. They share a limit of six request starts per second. HTTP 429 and 503 trigger a shared pause respecting `Retry-After`, with exponential backoff starting at five seconds and capped at 80 seconds plus up to two seconds of jitter. Each read allows eight attempts. Exhausted requests count as infrastructure failures. The scoring function itself has no retries.

Install the behavioral algebra atlas extra for the synthetic retrieval test. Run `python -S score_frozen.py`, `python -m pytest -q` and `python verify_mounts.py` for offline verification. For a new open collection in a separate working copy, use `python dispatch.py JOB FOLDER/JOB.json` for batch0 through batch5, giant32, giant72, parity and charts. Keep the detached call handles. Run the ingestion study's `blind.py` with arguments `. 771343 256` after a clean preflight. Store the extracted chart features in `results/charts.json` and run `python develop.py FOLDER`.

The reserved seed is 928743. Read-only preflight uses `python stage2_cli.py preflight --binding "$BINDING"`. Only after separate approval, run `python stage2_cli.py score --binding "$BINDING" --authorization "human:$UUID"` once. Save the returned commitment independently. Export with `python stage2_cli.py export --binding "$BINDING"` and verify with `env -i python -S score_frozen.py` using the independently recorded `heldout_commitment.sha256`.
