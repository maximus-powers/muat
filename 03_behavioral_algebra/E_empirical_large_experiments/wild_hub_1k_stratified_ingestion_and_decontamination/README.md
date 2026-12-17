# Which uploads support comparable behavioral fingerprints?

The pinned catalog contains 1,000 uploads. The new split assigns 500 to development and leaves 500 sealed. Of 136 eligible open candidates, 112 completed all 256 probes. Two other open uploads were suppressed as identical weight objects. The remaining 362 did not pass the header and dependency checks. The full denominator and the status of every attempt are in [headers](results/headers.json) and [measurements](results/open.json).

Of the 112 measured profiles, 92 used the tokenizer's chat template and 20 used raw continuations. Nineteen attempts failed the template or answer boundary check, three had incompatible adapter shapes or targets, and two returned other format errors. Native templates take precedence over model names. A base with a declared chat template uses that template. No remote model code runs.

## What the measurements mean

The first 16 responses test finite values and pathological collapse. Similarity and arithmetic proficiency never exclude a specialist. The median gate took 50.45 ms. Four of 112 timed gates missed 80 ms, with a maximum of 91.70 ms. All 81 recorded adapter swaps took under 500 ms after prefetch, with a median of 24.41 ms and maximum of 88.09 ms. The [receipt](results/compute_cost_receipt.json) covers completed L4 execution at $0.80 per hour.

A separate 320-item diagnostic uses 64 calibration items, 128 selection items and 128 validation items. The CPU [overlap screen](results/screening.json) flagged 40 of the 576 prompt strings against blinded formats and canary twins. Retain the raw diagnostic rows and exclude flagged items from winner selection. Both the hashed lexical projection and pinned MiniLM sentence embeddings clear the 0.50 cutoff on the retained strings. Each screen also checks the fixed 8- and 13-token shingles, 50-character windows, exact matches and syntax trees.

The [eligibility matrix](results/eligibility.json) compares the least likely 20% of tokens on a fixed open canary and a renamed twin for each of 13 task families. A gap above two nats excludes that donor only for the corresponding family. The GSM8K diagnostic flagged 28 donors. Seven passed all 11 modern canaries. This is a sensitivity screen with one pair per family. Shared ancestors and tokenization can influence gaps. Passing a screen cannot certify absence of training exposure.

The separate planted-output control gave 100% recall and a 1.79% false positive rate for the combined diagnostics. These are artificial exposures. All results concern fingerprinting, retrieval and donor screening. The choice coordinates do not establish generative question-answering performance.

## Reproduction and custody

Use the editable packages from the workspace instructions. The two studies share a metadata exclusion step. All 5,500 reserved repository names are distinct and absent from both open sets and both historical catalogs. The catalog and open probe seed is 771341. Use the committed roster to reproduce the snapshot. A fresh Hub query changes the population. The survey checks pinned revisions and bounded HTTP ranges, then uses LFS object digests for deduplication. Four-bit uploads cannot stand in for a parent. See [the probe implementation](probes.py) for the diagnostic strings and formatting checks.

Run `python -S score_frozen.py` for an offline check. Run `python -m pytest -q` for the protocol tests. The open runner uses a detached L4 call. Keep its handle in local state. To reproduce in a separate working copy, run `python survey.py`, `python develop.py`, `python blind.py . 771341 576`, `python analyze.py`, `python eligibility.py .` and `python receipt.py`. Use the live read-only preflight for the versioned key before screening.

Stage 2 uses seed 928741. Only after separate human approval, supply the independently recorded binding digest and authorization UUID to `python score_frozen.py --binding "$BINDING" --human-authorization "human:$UUID"`. It commits and reloads the lock, verifies all artifacts, and only then requests reserved headers and constructs the new panel. Save the printed commitment separately. Use `python -S score_frozen.py --replay results/heldout.json --commitment "$COMMITMENT"` for authenticated replay.
