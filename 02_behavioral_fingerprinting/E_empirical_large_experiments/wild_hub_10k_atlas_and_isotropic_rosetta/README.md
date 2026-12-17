# Can isotropic coordinates recover a shared intervention?

Removing the leading bridge direction raised the effective rank of text
contrast scores from 1.77 to 3.11. Image and audio rose above 23. The gap
between modalities widened. On 64 open pairs the isotropic chart recovered
148 of 384 directed matches in its top five. Active differences recovered
209. Resampling whole pairs gave a 95% interval of -99 to -24 matches for
the change. Neither rank equalization nor a retrieval gain held here.

| Chart | Recall@5 | Text rank | Image rank | Audio rank | Unique assignments | Correct matches out of 192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Active differences | 54.43% | 4.17 | 3.32 | 4.17 | 3/3 | 42 |
| Random differences | 53.65% | 4.08 | 3.02 | 4.62 | 3/3 | 34 |
| Relative representations | 21.61% | 2.11 | 2.12 | 2.87 | 3/3 | 32 |
| Mutual top-10 anchors | 15.63% | 11.40 | 10.77 | 10.43 | 0/3 | ambiguous |
| Unwhitened log odds | 46.09% | 1.77 | 1.58 | 2.36 | 3/3 | 30 |
| Isotropic log odds | 38.54% | 3.11 | 23.03 | 23.87 | 3/3 | 24 |

## Chart construction

[Study 35](../../D_reproduced_medium_experiments/multimodal_rosetta_stone_and_relational_atlas/README.md)
reported 51.88% active recall on five modality pairs. Here three pairs
share its seed, active and passive panel, rendering and pooling. Use
Pythia-160M, ViT-base-patch16-384 and Whisper-base. The earlier 224-pixel
ViT belongs to the reserved roster. We omit diffusion. These differences
preclude a direct comparison to the earlier aggregate.

For each of the first 128 bridge interventions, score either endpoint by
cosine to each of its two anchor endpoints. Their difference is the log odds
under a two-way softmax, with temperature one. Subtract the two endpoint
charts for each intervention. These are contrastive scores derived from
hidden states. They do not measure next-token probability. The 64 active
coordinates are fixed by the earlier fit panel. Fit centering, remove one
principal direction, apply ZCA on the supported span and store empirical
mid-ranks by column, all on the 128 bridge rows alone. Apply the frozen
mapping independently to each subsequent row. Effective rank is the
participation ratio of chart covariance on the evaluation rows.

[Mu and Viswanath](https://arxiv.org/abs/1702.01417) motivate dropping
dominant directions. [Ethayarajh](https://aclanthology.org/D19-1006/)
studied anisotropy of contextual representations. The endpoint baseline
uses [relative representations](https://arxiv.org/abs/2209.15430). Shared
top-ten anchor overlap adapts the [mutual nearest-neighbor comparison](https://arxiv.org/abs/2405.07987)
to retrieval. Compare all methods by cosine on the same pairs. Round to
integer trillionths, count boundary ties against recall, and forbid each
winning edge in turn to certify a strictly positive Hungarian gap.
Independent replay recomputes the cheapest alternating cycle. A unique
permutation can still recover the wrong correspondence.

## Repository sampling and coverage

The catalog stratifies public model metadata by adapter, merge, causal
family and domain queries. Tags describe discovery. They cannot verify
training provenance. Each record fixes a revision and disables remote code.
The 5,000 open records include eight shared references and two large Qwen
models. The other 5,000 contribute catalog metadata only. No file requests,
prompt construction or model evaluation on the reserved half are needed
for development.

Use the [earlier ingestion study](../../../03_behavioral_algebra/E_empirical_large_experiments/wild_hub_1k_stratified_ingestion_and_decontamination/README.md)
for bounded requests, loader checks, cached adapters and the arithmetic
panel. Read exactly bytes 0-7 and then the declared JSON header for indexed
single-file candidates. Retain the initial 64 KiB disposition when retrying
375 larger headers under 4 MiB. One 42 GB packed upload exceeded that limit.
No extra models qualified. Resolve all 54 giant shard headers independently.
A matching layout cannot establish a clone. Alias pointers use matching
LFS SHA-256 identities and account for adapter dependencies. Exactly 37
eligible duplicates were suppressed. NF4 names and other four-bit tags
are leaves only. The tag can describe the training setup of an adapter.

The ordinary loader supports pinned Llama, Qwen2 and GPT-NeoX causal
checkpoints up to 1.1 GB and supported LoRA files up to 160 MB. An adapter
requires a compatible open reference. Other architectures, unverified
layouts, missing tokenizer files and unhandled shard formats remain in
the denominator. Group adapters by the pinned reference revision. Time the
synchronized in-memory swap after prefetch. Every valid upload receives
256 centered four-choice responses. The first 16 detect nonfinite scores
or a single near-certain choice throughout. No general proficiency score
determines eligibility. The streamed models compute the full panel together
and check the first 16 afterwards to avoid a second transfer.

For Qwen2.5-32B and 72B, verify the full SHA-256 of each temporary shard
before opening it with safetensors. Move attention and MLP projections to
one L4 as needed and keep activations between layers on CPU. Measure the
peak allocated GPU tensor bytes during the decoder layers. The small
Qwen2.5 control gave a mean hidden cosine of 0.99981 against Transformers
and 30/32 matching choices. Precision and kernel differences can change
decisions. The streaming implementation has no exact parity guarantee.

All 810 candidates were attempted. Of 808 ordinary candidates, three
returned nonfinite values, three had incomplete weights, three failed
adapter checks and three failed token checks. Both giants completed the
panel. This leaves 798 measured models, 37 suppressed duplicates, three
nonfinite cases and 4,162 other exclusions across the 5,000 open records.
The 624 successful swaps had a 27.99 ms median and a 309.09 ms maximum.

| Open model | Verified shards | Peak layer bytes | Min-K gap in nats |
| --- | ---: | ---: | ---: |
| Qwen2.5-32B | 17 | 472,271,360 | -0.643 |
| Qwen2.5-72B | 37 | 709,446,144 | -0.390 |

The [cost receipt](results/compute_cost_receipt.json) includes a failed
pilot export, a canceled 72B input after 30 shards and a short transfer
on the next attempt. The final run used resumable downloads. Total L4
dispatch time was 7,711.29 seconds, estimated at $1.71 under the specified
$0.80 per hour and zero CPU rate. No weight blobs were retained.

## Contamination controls

Split the 796 successful standard models by hashed repository name into
398 calibration and 398 validation controls. Use the maximum clean
calibration gap, floored at zero, for the sole quarantine decision. The
gap contrasts the bottom 20% of token log probabilities on a short canary
and a renamed twin, adapting [Shi et al.](https://arxiv.org/abs/2310.16789).
Plant exposure by adding a minimum-norm output update on the canonical
sequence. This is an artificial positive control. It cannot establish
training-set membership. Shared bases make the rates dependent.

Compute an [order permutation score](https://arxiv.org/abs/2310.17623)
over all 120 orders and a standardized residual predicting later logit
dispersion from the first 16 items on calibration models. Holm adjustment
covers these two secondary annotations. Neither can quarantine a donor.
The clean validation false positive rate was 4/398 (1.01%). All 398
planted cases cleared the threshold of 2.951585 nats. The giants only
receive the frozen screen.

## Retrieval and sizing

Keep one unflagged representative per known base revision, preferring
its base. Unrecorded shared ancestry can survive this operation. Compare
HNSW top ten against exhaustive cosine with the same deterministic ID
tie break. Withhold a fifth of representatives for whole-chart queries.
The 10,000-entry test uses disjoint four-probe blocks and holds out eight
whole lineages for queries. Omit zero blocks with undefined cosine. The
two synthetic stress tests use independent normal rows and noisy mixtures
of open fingerprints respectively. The index can fall back to a broad
search on low-similarity queries. All three scale tests differ from
10,000 independently measured repositories.

| Index workload | Entries | Queries | Recall@10 | Median ms |
| --- | ---: | ---: | ---: | ---: |
| Full measured profiles | 142 | 35 | 1.000 | 0.244 |
| Measured four-probe blocks | 10,000 | 128 | 1.000 | 1.248 |
| Synthetic mixtures | 10,000 | 128 | 1.000 | 1.341 |
| Independent Gaussian rows | 10,000 | 128 | 1.000 | 34.466 |

The low-similarity stress test missed the 5 ms target. After excluding
four quarantined models, the 794 remaining profiles represented 177
known lineages. The block analysis omitted 407 zero blocks across corpus
and queries. Timings are single-thread CPU measurements.

For each target, leave its entire known lineage out of the library.
Search the first 128 probes for the smallest observed checkpoint within
cosine distance 0.10, then require the same tolerance on the remaining
128. Report layer count, width, feed-forward width and key/value heads.
Size counts stored scalars, including any buffers. A failed match or
undefined cosine leads to abstention. A match supplies an observed upper
bound under this criterion. It cannot certify a global minimum.

Of 177 targets, 122 had a candidate. On the disjoint second half of
the panel, 120 stayed within tolerance and two did not. The other 55
targets had no recommendation. The [per-target results](results/development.json)
include failures and abstentions.

## Replay

Run from this directory in a checkout with the three editable packages.
For analysis install NumPy, SciPy, faiss-cpu, requests and the Hub client.
The open runner pins the worker image. The development snapshot fixes the
inputs, outputs and report. The binding fixes its hash and individual
source dependencies. Check the binding digest against the external receipt.

```sh
python -S score_frozen.py
python verify_mounts.py
python -m pytest -q test_protocol.py
```

The second command builds a temporary Git-free tree, tests imports with
site packages disabled and round-trips fabricated records. No live claim
is made. Without exports, the score script verifies the development freeze.
It automatically replays an export under `heldout/`. Use `--replay DIRECTORY`
for a separate copy. The four files are `heldout_lock.json`,
`heldout_receipt.json`, `heldout_vectors.json` and `heldout_summary.json`.
Transport errors count toward the infrastructure limit even when a worker
reports an exclusion. This includes timeouts, TLS failures, interrupted
bodies, short reads, HTTP 429 and server errors.

Use Python 3.12 or 3.13 with Modal 1.7.0. Set `BINDING` from the
independently recorded scorer digest. Only the second command spends
the reservation and requests a GPU.
Run it once after explicit human approval, using the approved UUID.

```sh
python stage2_cli.py preflight --binding "$BINDING"
python stage2_cli.py score --binding "$BINDING" --authorization "human:$UUID"
python stage2_cli.py export --binding "$BINDING"
python -S score_frozen.py --commitment "$COMMITMENT"
```

Record the commitment printed by scoring separately as `COMMITMENT`.
Export checks the live claim and persisted lock before copying the results.
Offline replay checks the lock snapshot, owner, authorization, function
call, scorer binding and vector digest. Supplying the independent commitment
also detects replacement of the entire export.

The reserved continuation requires external authorization, an exclusive
claim, a committed and reloaded lock, and matching owner and binding.
A minimum of 100 measured reserved donors and at most 5% infrastructure
failures are required in both analysis and replay. These are study design
choices. The held-out chart uses the reserved continuation of the scene
sampler and the same frozen bridge. No confirmation results are reported.

For a new open run use a separate checkout. The live catalog would draw
a different sample. Preserve the pinned manifest for reproduction. Run
`survey.py`, `recheck.py` and `extended_headers.py` on CPU. Use
`dispatch.py JOB OUTPUT` once per open job with an authenticated Modal
client. Jobs are `pilot`, `parity`, `charts`, `batch0` through `batch5`,
`giant32` and `giant72`. Keep pilot, parity and chart results under
`results/`. Pass the folder of batch and giant JSON files to
`develop.py` with BLAS limited to one thread. Repeating collection incurs
GPU charges. Timing and resource use vary by worker.
