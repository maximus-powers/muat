# Held-out report - cancellation after the single-use claim

**Confirmation remains unmeasured.** The L4 input was canceled after it
consumed the reservation. No held-out outputs were persisted or observed.
The claim and lock remain in place. No retry ran.

## Execution and custody

The host restarted at 2026-12-17T04:21:53Z. The local CLI driver received
SIGTERM and exited with status 143. The ephemeral `app.run()` session ran
without `detach=True`, so the client disconnect canceled the remote input.
The container logged the following event.

```text
2026-12-17T04:23:41+0000 Received a cancellation signal while processing input ('in-01MA138K8PX6YMV9S1MST9G4N7:1797480795414-0',)
```

| Single-use execution | Recorded value |
| --- | --- |
| Study | `wild_hub_10k_atlas_and_isotropic_rosetta` |
| [Receipt](heldout_abort_receipt.json) schema version | 1 |
| Disposition | `stage2_aborted_post_claim_ephemeral_app_disconnect` |
| Authorization reference | `human:80c6ac8f-ad49-43c4-9bce-db48f683a4e8` |
| Preflight call | `fc-01MA1378FTK7VCF33GD90DZXV9` |
| Internal preflight call | `fc-01MA138EYX6S0W74XKBJRZWX20` |
| Score call | `fc-01MA138K8K9QXS096G46AMPDR4` |
| Modal app | `ap-Czwy6kIGWLKwA0E865y1bW` |
| Modal container | `ta-01MA138KHK6WVRM60F0WF253FR` |
| Claim owner | `in-01MA138K8PX6YMV9S1MST9G4N7:1797480795414-0` |
| L4 start (UTC) | `2026-12-17T04:13:18.632548Z` |
| L4 finish (UTC) | `2026-12-17T04:23:50.365115Z` |
| Elapsed GPU time | 631.732567 seconds |
| Estimated L4 cost | USD 0.140385 |
| Stage 2 outputs persisted | 0 |
| Retries allowed / attempted | 0 / 0 |

Read-only inspection found `claims=1, locks=1, outputs=0`. The record at
`wild_hub_10k_atlas_and_isotropic_rosetta:stage2` in `muat-refinement-unseal-claims`
matched the 238-byte lock in `muat-refinement-vol` at
`/refinement_state/wild_hub_10k_atlas_and_isotropic_rosetta/lock.json`.

| Evidence | SHA-256 |
| --- | --- |
| Claim as compact UTF-8 JSON with sorted keys and no trailing newline | `c9739bc39802dbb88db18d18d54fd8586cac7753fff59c5b8c6838fe1ec24eb1` |
| Persisted lock including its final newline | `d7a267a0d6be522dc55cf96063c40adda33aaaa8fcb9cd331403a394238437cd` |
| [Development freeze manifest](../dev_freeze_manifest.json) | `d1848bfdb88ca8bfbb347229388aabd66c16ccf5e317513ed6f8a62fb736bd2e` |
| [Scorer binding](../scorer_binding.json) | `225a33dcb36b89707ebf3a1bd9ce81bdb525ba3d32fcaaec785bfdce170aa823` |

The audited Stage 1 commit was `9b4e6a9b0e34068c02f4b9efcc0b7f5290d9cf03`.
The receipt records `claim_commitment_sha256` as `null`. The frozen
[`make_receipt` function](../score_frozen.py) requires the digest of
`heldout_vectors.json`. That file was never persisted. Neither hash of
the custody records can verify an export.

## Stage-1 open validation only

The [catalog](../manifest.json) contains 10,000 entries, split into 5,000
open and 5,000 reserved. The [open records](open.json) and
[development summary](development.json) give the measurements below.
Held-out confirmation remains unmeasured.

| Open measurement | Result |
| --- | --- |
| Full scans | 798 models completed all 256 probes. Infrastructure failures totaled 0. |
| LoRA swaps | 624 swaps, 27.99 ms median |
| Qwen2.5-32B streaming | 17 verified shards, peak active layer VRAM of 472,271,360 bytes (472 MB rounded) |
| Qwen2.5-72B streaming | 37 verified shards, peak active layer VRAM of 709,446,144 bytes (709 MB rounded) |
| Min-K% controls | Planted recall of 398/398 (100%) and clean false positive rate of 4/398 (1.01%) |
| Recall@5 on the same directed matches | Active Rosetta 209/384 (54.43%), uniform ZCA 148/384 (38.54%) |
| Architecture sizing | 120/122 recommendations (98.36%) stayed within tolerance. The method abstained on 55 other targets. |
| HNSW on 10,000 measured four-probe blocks | 100% Recall@10 across 128 queries, 1.248 ms median |

The retrieval benchmark indexed blocks from open fingerprints. Its entry
count does not measure how many repositories completed a scan.

## Planned follow-up

The study is scheduled for in-place remediation on a fresh, disjoint split.
The next run will use `apply_chat_template` for Instruct and Chat models,
raw continuation for Base models, and `app.run(detach=True)` to survive
client disconnects. The consumed reservation will remain closed.
