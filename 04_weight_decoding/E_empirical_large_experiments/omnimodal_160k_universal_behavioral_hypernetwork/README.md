# Study 49. Predicting responses across six modalities

The full nonlinear model had the smallest cross-modal prediction error
on the nine Validation bridges. Its R squared was 0.190 across 22
directed pairs. The rank-two control reached 0.104. The three individual nonlinear runs reached 0.147, 0.172 and
0.132. In a descriptive sensitivity check, omitting any one of the
eight Validation lineages preserved the MSE advantage over rank two,
shuffled tags and analytical retrieval. The difference
between the 10,000 and full Fit cohorts was small. The full model lost
to analytical retrieval on both alternating probe responses and Atlas
coordinates. On the single unseen 14B receiver, its local operator
cosine was only 0.047. These endpoints do not establish universal
reconstruction or a scaling law.

## Validation

The table reports seed-averaged predictions. Each pair of numbers gives
R squared and MSE. The last column gives cosine and MSE because one
receiver has no between-receiver variance.

| Fit cohort or control | Directed pairs, 22 | Measured responses, 23 | Atlas coordinates, 22,390 | Local map, 1 |
| --- | ---: | ---: | ---: | ---: |
| Qwen and Llama | -0.150 / 48.854 | -0.015 / 0.03082 | -0.289 / 28.879 | 0.012 / 0.00495 |
| All text | -0.654 / 70.251 | 0.185 / 0.02475 | 0.304 / 15.590 | 0.011 / 0.00479 |
| Six modalities, 10,000 | 0.174 / 35.087 | 0.266 / 0.02228 | 0.451 / 12.306 | 0.021 / 0.00474 |
| Six modalities, 115,060 | 0.190 / 34.425 | 0.090 / 0.02764 | 0.440 / 12.554 | 0.047 / 0.00465 |
| Rank two | 0.104 / 38.077 | 0.217 / 0.02378 | 0.128 / 19.540 | 0.054 / 0.00491 |
| Shuffled tags | -0.286 / 54.624 | 0.302 / 0.02121 | 0.292 / 15.876 | 0.010 / 0.00474 |
| Direct OBS and SVD | 0.029 / 41.244 | 0.889 / 0.00338 | 0.561 / 9.839 | -0.010 / 0.68264 |

[Full results](scoreboard.json) give cosine and per-destination scores.
[The protocol](PROTOCOL.md) defines each endpoint. Study 46's original
stitched predictor scored -2.263 on these same Validation pairs. Its
fit and decoder differ from the new matched rank-two control. Only the
Validation comparison is relevant here. The 22,550 reserved identities
and separate synthesis targets remain outside development.

## Behavioral compilation

On Fit receivers, replacing 16 first-block residual channels improved
reference log scores for the full model on both development panels.
It reduced ordinary continuation likelihood on the text receiver.
No condition passed the joint gain and retention criterion. The text
ablation alone improved MMLU-Pro likelihood more than the full model.
Choice accuracy was 16/67 for the native and full models and 17/67
for direct retrieval. All conditions matched 3/32 ChartQA answers
under teacher forcing. These small development panels cannot establish
downstream accuracy improvements.

Values below are changes from the native mean log score in nats per
answer token, averaging examples equally. Positive values favor the
modification. Text and visual retention each use 12 continuations.

| Condition | MMLU-Pro | ChartQA | Text retention | Visual receiver retention |
| --- | ---: | ---: | ---: | ---: |
| Zero update | 0.07791 | 0.03443 | -0.11664 | 0.00365 |
| Qwen and Llama | 0.03980 | 0.05256 | -0.12056 | 0.01919 |
| All text | 0.05031 | 0.06795 | -0.13667 | -0.00533 |
| Six modalities, 10,000 | 0.07220 | 0.04844 | -0.13285 | 0.00503 |
| Six modalities, 115,060 | 0.05608 | 0.04313 | -0.12569 | 0.01121 |
| Rank two | 0.04216 | 0.04039 | -0.10799 | -0.00203 |
| Shuffled tags | 0.08018 | 0.04090 | -0.13471 | 0.00423 |
| Direct OBS and SVD | 0.21436 | -0.01304 | -0.13437 | 0.00135 |

## Probe and training evidence

The 152,727 distinct Qwen token sequences produced 1,048,576 position
observations per checkpoint. Of these, 1,033,973 are distinct bank
tuples. The 53 induction addresses and 8,129 offsets cycle together,
so 14,603 pairs recur and carry repeated weight. All six overlap counts were zero against 60
Study 46 excerpts. Maximum MiniLM cosine was 0.4861. The median relative
distance of the 262,144-state summary from the full summary was 0.00135.
The largest incremental GPU workspace was 3,048,829,952 bytes. The
first layer is a bounded test of a local operator. It leaves later
layers and whole-model synthesis untested. Reusing raw addresses across
tokenizers and representing a visual prefix by its mean limit interpretation.

The union of eligible Fit donors has 48 checkpoints from 20 lineages.
Only one donor qualified for every suite. Direct excluded mass was zero
for every suite and every run. Three seeds in each of six learned
conditions used 110,224 gradient-active parameters and 642,543,255,552
counted training FLOPs per run. The analytical comparison used neither
gradient updates nor trainable parameters. The GPU scheduler accepted
20 probe slots and 19 training inputs. Receipts show peaks of nine
simultaneous probe jobs and one training job. The interval from the
first successful probe start through the last training result was
1,183 seconds, excluding initial queueing and subsequent behavioral tests.

## Verification and reproduction

From this directory in an archive, use Python 3.13. The scorer installs
a socket audit hook. It checks local inventory hashes, package identity,
shapes, matched budgets, eligibility weights and paired behavioral
evidence. It replays predictions and compares the resulting score file.
It cannot attest a remote volume, reproduce a forward pass or grant
confirmation. Compare the printed digests with the independent record.

```sh
sha256sum -c SHA256SUMS
python3 -S score_frozen.py --verify
pytest -q
mypy --strict .
ruff check .
ruff format --check .
```

The checks require pytest, mypy, NumPy, safetensors, Modal 1.7.0,
huggingface-hub and Ruff 0.14.9. The worker image pins the GPU stack
in [dispatch.py](dispatch.py). The compressed archive includes per-seed
hex-encoded little-endian float32 predictions and labels, run receipts, activation
counts, sketch comparisons, privacy receipts and paired item scores.
The packed log scores contain no benchmark text or images.

For replication, use a fresh Modal volume. Set its name in the dispatcher
and mount it at `/out` in a separate development sandbox. Mount
`muat-study46-omnimodal-160k-atlas-vol` read-only at `/atlas`.
Install PyArrow, NumPy and safetensors. Copy the three locked package
source trees under `/out/runtime/packages` and the study scripts under
`/out/runtime`. Run `python prepare.py`, then
`OPENBLAS_NUM_THREADS=1 python responses.py`. Commit the volume before
launching `python dispatch.py screen`, followed by the phases `probe`,
`train` and `behavior` from an authorized Modal client. Reload the volume
before recomputing the archive. Use a separate output directory and
skip the private upload for a local replication. The vault receipt
is specific to the recorded run.

The persistent volume `muat-study49-omnimodal-160k-hypernet-vol`
contains the bank, moments, trained checkpoints and source snapshots.
Mount it read-only and compare its top-level checksums with
[volume.sha256](volume.sha256). Only numerical moment tensors were
exported to the private dataset `maximuspowers/muat-behavioral-probe-vault`
at `1cb9e33f1b9c539d1f1d70439f056926e85262f3`. The CPU writer checked
privacy before and after upload and verified every remote shard by hash.

## Reserved evaluation

The production volume `muat-study49-stage2-prod-vol` is empty at freeze
(0/0/0/0/0). [The coordinator](confirmation.py) checks the scoped human
grant, an independent pass in `muat-study49-independent-audit:/referee.json`
and the exact frozen binding. Its independent input is
`/audit/targets.safetensors`, committed by `targets_sha256` in that
decision. No reserved input is supplied in this archive. For each task
index 0 through 3 in population, response, bridge and operator order,
the independent preparer supplies `x` (128 model-space features),
`y` (natural prediction units), `src` and `dst` (integer chart indices),
and `lineage` (32 SHA-256 bytes of the canonical component string),
each suffixed by the index. Bind the independent cases to the Atlas
before authorization. [The worker](reserved.py) rejects overlap with
development components. Twelve GPU partitions return sufficient
statistics. A durable atomic claim prevents re-entry after interruption.
