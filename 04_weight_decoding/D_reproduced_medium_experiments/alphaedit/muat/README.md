# Sequential AlphaEdit on GPT-2 XL

After **1,000 MultiCounterFact edits**, refreshing activation moments before
each layer solve raised the preference score S from **0.8587 to 0.8638**
relative to a matched clean-weight control. It also lowered held-out
Wikipedia perplexity from **15.7164 to 15.4863**. Among the three arms in the
original 1,000-edit study, the original AlphaEdit projector had the highest S
(**0.8659**) and neighborhood specificity (**0.7059**), alongside the highest
perplexity (**15.9220**).

## What the comparison isolates

**AlphaEdit-StaticAnchor versus AlphaEdit-CascadeCov** is the matched causal
comparison. Both use the same 1,024 windows at each batch, the same hard
cutoff and β = 0.0. StaticAnchor estimates each bank's covariance at the
original weights $W_0$. CascadeCov recomputes it immediately before each
layer solve, after any earlier edits and earlier layer updates. This isolates
the effect of online cascaded refresh for this edit order. At the final
checkpoint, specificity rose from 0.6895 to 0.6961 in the matched comparison.

**AlphaEdit** builds a single static projector from 100,000 Wikipedia
articles. Comparing it with either window-based arm changes the support
used to estimate covariance. Comparing it with CascadeCov also changes
when the covariance is measured. The gap to AlphaEdit therefore cannot
be attributed to refresh alone.

This adaptation of the published sequential experiment uses a fixed prefix
and subsamples generation. The results describe a single model and edit order.
In the initial 1,000-edit confirmation (`d4353680f80f49bb9ba00b7bcea0cbd5`),
the compute cap left six arms unscored (`Origin`, `MEMIT_seq`, `NSE`,
`AlphaEdit-InterBatchCov`, `AlphaEdit-SpectralCascade` and
`AlphaEdit-RandomNullControl`). The [`Yoneda.edit` 3,000-edit sequential
extension](#yonedaedit-3000-edit-sequential-extension) below subsequently
evaluated `Origin`, `AlphaEdit-SpectralCascade` and `Yoneda-AdaptiveCascade`
from Batch 1 through Batch 30 (`3,000` edits) alongside 30-batch forks of
`AlphaEdit` and `AlphaEdit-CascadeCov`. The
[protocol](../PROTOCOL.md) describes the design and rerun commands.
The [upstream README](../README.md) covers the original implementation.

## Confirmation checkpoints

The first 1,000 valid prefix rows span `case_id` values **0–1054 with gaps**.
Ten successive batches add 100 edits each. Each checkpoint scores the
entire accumulated prefix. The next 400 eligible development rows span
**1055–1474** and have **0** case IDs in common with confirmation.
The [split routine](data_splits.py) also excludes matching normalized
subjects. The receipts contain IDs, while subject validation runs at
split construction.

### Target preference

A success means the desired completion has lower mean token negative log
likelihood (NLL) than its alternative. Rewrites and paraphrases favor
the new target, while neighborhood prompts favor the original target.
S (`preference_score`) is the harmonic mean of `efficacy_success`,
`generalization_success` and `specificity_success`. Rates are fractions.

| Arm | Batch | Edits | S | Efficacy | Generalization | Specificity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AlphaEdit | 1 | 100 | 0.8865 | 1.0000 | 0.9700 | 0.7390 |
| AlphaEdit-StaticAnchor | 1 | 100 | 0.8840 | 1.0000 | 0.9750 | 0.7310 |
| AlphaEdit-CascadeCov | 1 | 100 | 0.8860 | 1.0000 | 0.9750 | 0.7350 |
| AlphaEdit | 2 | 200 | 0.8783 | 1.0000 | 0.9675 | 0.7235 |
| AlphaEdit-StaticAnchor | 2 | 200 | 0.8742 | 1.0000 | 0.9625 | 0.7180 |
| AlphaEdit-CascadeCov | 2 | 200 | 0.8756 | 1.0000 | 0.9675 | 0.7180 |
| AlphaEdit | 5 | 500 | 0.8754 | 1.0000 | 0.9600 | 0.7218 |
| AlphaEdit-StaticAnchor | 5 | 500 | 0.8717 | 1.0000 | 0.9590 | 0.7148 |
| AlphaEdit-CascadeCov | 5 | 500 | 0.8724 | 1.0000 | 0.9610 | 0.7152 |
| AlphaEdit | 10 | 1,000 | 0.8659 | 0.9980 | 0.9560 | 0.7059 |
| AlphaEdit-StaticAnchor | 10 | 1,000 | 0.8587 | 1.0000 | 0.9585 | 0.6895 |
| AlphaEdit-CascadeCov | 10 | 1,000 | 0.8638 | 1.0000 | 0.9650 | 0.6961 |

### Greedy completion and early retention

All tokens of the desired completion must be greedy predictions given
the correct prefix. H (`harmonic_score`) combines `efficacy_acc`,
`generalization_acc` and `specificity_acc` by harmonic mean.
Neighborhood accuracy is much lower than neighborhood preference.
Favoring the original target over the replacement is an easier criterion
than predicting the original completion exactly.

| Arm | Batch | Edits | H | Efficacy | Generalization | Specificity | Early retention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AlphaEdit | 1 | 100 | 0.3323 | 1.0000 | 0.6900 | 0.1520 | 1.0000 |
| AlphaEdit-StaticAnchor | 1 | 100 | 0.3327 | 1.0000 | 0.6950 | 0.1520 | 1.0000 |
| AlphaEdit-CascadeCov | 1 | 100 | 0.3311 | 1.0000 | 0.6950 | 0.1510 | 1.0000 |
| AlphaEdit | 2 | 200 | 0.2676 | 0.9900 | 0.7000 | 0.1140 | 0.9900 |
| AlphaEdit-StaticAnchor | 2 | 200 | 0.2628 | 0.9950 | 0.6925 | 0.1115 | 0.9950 |
| AlphaEdit-CascadeCov | 2 | 200 | 0.2609 | 0.9950 | 0.6925 | 0.1105 | 0.9950 |
| AlphaEdit | 5 | 500 | 0.2333 | 0.9940 | 0.6850 | 0.0962 | 0.9900 |
| AlphaEdit-StaticAnchor | 5 | 500 | 0.2438 | 0.9920 | 0.6980 | 0.1014 | 0.9900 |
| AlphaEdit-CascadeCov | 5 | 500 | 0.2422 | 0.9940 | 0.6940 | 0.1006 | 0.9900 |
| AlphaEdit | 10 | 1,000 | 0.2201 | 0.9860 | 0.6880 | 0.0896 | 0.9450 |
| AlphaEdit-StaticAnchor | 10 | 1,000 | 0.2109 | 0.9870 | 0.6855 | 0.0851 | 0.9700 |
| AlphaEdit-CascadeCov | 10 | 1,000 | 0.2129 | 0.9910 | 0.6950 | 0.0859 | 0.9750 |

[Early retention](metrics.py) (`early_retention`) measures rewrite accuracy
on Batch 1 alone at the first checkpoint and on **Batches 1 and 2 together**
thereafter. All arms scored 100% at Batch 1. After 1,000 edits, StaticAnchor
retained **97.00%** of the first 200 rewrites versus **94.50%** for
AlphaEdit (**+2.5 percentage points**). CascadeCov retained **97.50%**
(**+0.5 percentage points** over StaticAnchor and **+3.0 percentage points**
over AlphaEdit). The matched difference amounts to one additional correct
rewrite. The receipt gives no separate final rate for Batch 1 alone.

### Wikipedia preservation and generation

PPL (`anchor_ppl`) uses a held-out general Wikipedia sample. The ratio
(`anchor_ppl_ratio`) divides by clean-model PPL, and ΔNLL
(`anchor_nll_delta`) is the corresponding change in mean token NLL.
Lower values indicate less degradation here. Generation uses a sample
stratified by edit time. The sample size (`generation_cases`) is 100
at Batch 1 and 200 at Batches 2, 5 and 10. Entropy (`ngram_entropy`)
is a fluency proxy. TF-IDF (`reference_score`) measures consistency with
reference snippets for the new target.

| Arm | Batch | Edits | PPL | Ratio | ΔNLL | Generated cases | Entropy | TF-IDF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AlphaEdit | 1 | 100 | 14.5135 | 1.0046 | 0.0046 | 100 | 6.2388 | 0.4273 |
| AlphaEdit-StaticAnchor | 1 | 100 | 14.5027 | 1.0039 | 0.0039 | 100 | 6.2373 | 0.4309 |
| AlphaEdit-CascadeCov | 1 | 100 | 14.4988 | 1.0036 | 0.0036 | 100 | 6.2396 | 0.4319 |
| AlphaEdit | 2 | 200 | 14.5918 | 1.0100 | 0.0100 | 200 | 6.2153 | 0.4204 |
| AlphaEdit-StaticAnchor | 2 | 200 | 14.6085 | 1.0112 | 0.0111 | 200 | 6.2037 | 0.4225 |
| AlphaEdit-CascadeCov | 2 | 200 | 14.5953 | 1.0103 | 0.0102 | 200 | 6.2145 | 0.4239 |
| AlphaEdit | 5 | 500 | 15.0166 | 1.0395 | 0.0387 | 200 | 6.1394 | 0.4075 |
| AlphaEdit-StaticAnchor | 5 | 500 | 15.0204 | 1.0397 | 0.0389 | 200 | 6.1570 | 0.4096 |
| AlphaEdit-CascadeCov | 5 | 500 | 14.9514 | 1.0349 | 0.0343 | 200 | 6.1592 | 0.4097 |
| AlphaEdit | 10 | 1,000 | 15.9220 | 1.1021 | 0.0972 | 200 | 6.0161 | 0.3900 |
| AlphaEdit-StaticAnchor | 10 | 1,000 | 15.7164 | 1.0879 | 0.0842 | 200 | 6.0604 | 0.4041 |
| AlphaEdit-CascadeCov | 10 | 1,000 | 15.4863 | 1.0720 | 0.0695 | 200 | 6.0953 | 0.4078 |

At 1,000 edits, CascadeCov had the smallest perplexity increase (ratio
1.0720), followed by StaticAnchor (1.0879) and AlphaEdit (1.1021).
In that order, entropy was 6.0953, 6.0604 and 6.0161, and TF-IDF
consistency was 0.4078, 0.4041 and 0.3900. These generation measurements
describe the sample and do not establish factual correctness.

## Layerwise nullspace drift at Batch 10

Each row describes the input second moment of a GPT-2 XL MLP projection
`transformer.h.{13,14,15,16,17}.mlp.c_proj` after 1,000 edits.
[Diagnostics](nullspace.py) report the Frobenius norm of the change
divided by the reference norm. Paired drift (`paired_cov_drift`) compares
against clean weights on the same windows. Cross-bank drift
(`cross_bank_cov_drift`) uses the clean large-corpus moment instead.
Weight drift (`weight_drift`) uses the original projection weights.

Leakage is the fraction of live activation energy in a projected subspace,
$\mathrm{tr}(PC)/\mathrm{tr}(C)$ for projector $P$ and live moment $C$.
Stale (`stale_leakage`) uses the original large-corpus projector for every
arm. Updated (`updated_leakage`) uses the freshly thresholded live spectrum.
Used (`used_leakage`) uses the projector from the last solve.

| Arm | Layer | Paired drift | Cross-bank drift | Stale leakage | Updated leakage | Used leakage | Weight drift |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AlphaEdit | 13 | 0.0000 | 0.3685 | 0.4066 | 0.3291 | 0.4066 | 0.5333 |
| AlphaEdit-StaticAnchor | 13 | 0.0000 | 0.3685 | 0.4066 | 0.3291 | 0.3283 | 0.5311 |
| AlphaEdit-CascadeCov | 13 | 0.0000 | 0.3685 | 0.4066 | 0.3291 | 0.3283 | 0.5317 |
| AlphaEdit | 14 | 0.0185 | 0.3285 | 0.3844 | 0.3096 | 0.3844 | 0.5777 |
| AlphaEdit-StaticAnchor | 14 | 0.0101 | 0.3310 | 0.3843 | 0.3083 | 0.3115 | 0.5752 |
| AlphaEdit-CascadeCov | 14 | 0.0101 | 0.3309 | 0.3843 | 0.3082 | 0.3077 | 0.5777 |
| AlphaEdit | 15 | 0.0312 | 0.3471 | 0.3699 | 0.2955 | 0.3699 | 0.6172 |
| AlphaEdit-StaticAnchor | 15 | 0.0191 | 0.3500 | 0.3695 | 0.2945 | 0.3003 | 0.6124 |
| AlphaEdit-CascadeCov | 15 | 0.0158 | 0.3488 | 0.3694 | 0.2954 | 0.2945 | 0.6163 |
| AlphaEdit | 16 | 0.0517 | 0.3437 | 0.3566 | 0.2859 | 0.3566 | 0.6891 |
| AlphaEdit-StaticAnchor | 16 | 0.0245 | 0.3365 | 0.3558 | 0.2853 | 0.2934 | 0.6798 |
| AlphaEdit-CascadeCov | 16 | 0.0226 | 0.3366 | 0.3555 | 0.2862 | 0.2857 | 0.6866 |
| AlphaEdit | 17 | 0.0930 | 0.3380 | 0.3335 | 0.2629 | 0.3335 | 0.8509 |
| AlphaEdit-StaticAnchor | 17 | 0.0482 | 0.3416 | 0.3313 | 0.2619 | 0.2731 | 0.8307 |
| AlphaEdit-CascadeCov | 17 | 0.0383 | 0.3463 | 0.3307 | 0.2629 | 0.2623 | 0.8463 |

Layer 13 receives the same inputs because no earlier layer was edited.
By layer 17, paired drift reached 0.0383 for CascadeCov, 0.0482 for
StaticAnchor and 0.0930 for AlphaEdit. CascadeCov had lower paired drift
than StaticAnchor there even though its relative weight change was larger.
The cross-bank comparison includes differences in the reference corpus.

## Development and selection

### Timing on 100 development edits

In `dev-timing`, preparing or retrieving the clean statistics took
5,144.404 s. Each arm began at clean weights. Edit time excludes
scoring and persistence. Refresh and singular value decomposition (SVD)
times are included in the CascadeCov edit time. AlphaEdit reused its
precomputed projector. Timing ended with status `timed`.

| Arm | Edit time (s) | Refresh (s) | SVD (s) | S | Dev PPL |
| --- | ---: | ---: | ---: | ---: | ---: |
| AlphaEdit | 95.593 | 0.000 | 0.000 | 0.878402 | 16.9632 |
| AlphaEdit-CascadeCov | 170.859 | 25.068 | 50.614 | 0.878328 | 16.9535 |

### Frozen development grid

Each trial used the same 400 subject-disjoint development edits in four
batches of 100. The objective was final S minus
`max(0, anchor_ppl_ratio − 1.05)`. Development and confirmation use
separate Wikipedia samples for perplexity. A dash denotes an inapplicable
spectral parameter.

| Arm | β | γ | Power | S | PPL | Ratio | Objective | Frozen |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AlphaEdit-CascadeCov | 0.0 | — | — | 0.860306 | 17.3405 | 1.0260 | 0.860306 | Yes |
| AlphaEdit-CascadeCov | 0.25 | — | — | 0.859494 | 17.2968 | 1.0234 | 0.859494 | No |
| AlphaEdit-SpectralCascade | 0.25 | 0.01 | 1 | 0.858409 | 17.6241 | 1.0428 | 0.858409 | No |
| AlphaEdit-SpectralCascade | 0.25 | 0.01 | 2 | 0.865475 | 17.2794 | 1.0224 | 0.865475 | Yes |
| AlphaEdit-SpectralCascade | 0.25 | 0.02 | 1 | 0.855222 | 17.7703 | 1.0515 | 0.853760 | No |
| AlphaEdit-SpectralCascade | 0.25 | 0.02 | 2 | 0.861520 | 17.4024 | 1.0297 | 0.861520 | No |

CascadeCov froze **β = 0.0** because S was 0.860306 versus 0.859494 at
β = 0.25 and neither incurred a penalty. StaticAnchor inherited the same
β. SpectralCascade froze **β = 0.25, γ = 0.01, power = 2**, with
S = 0.865475 and PPL = 17.2794. Its score is development evidence only.

## Inputs and bank identity

- Model and tokenizer `openai-community/gpt2-xl@15ea56dee5df4983c59b2538573817e1667135e2`
- Corpus `wikimedia/wikipedia@b04c8d1ceb2f5cd4588862100d08de323dccfbaa` (`20231101.en`)
- [GPT-2 XL hyperparameters](../hparams/AlphaEdit/gpt2-xl.json) and
  [upstream provenance](../UPSTREAM_ORIGIN.md)
- The grid and confirmation reused the clean statistics cache
  (`cache_hit = true`) with `statistics_file`
  `3b7bd9fe1a80f5193841f0c78dad9f16465b5e640c3a3b5d7716c86262a14db1.pt`.

| Input | SHA-256 |
| --- | --- |
| `multi_counterfact.json` | `977a6acce4705507b5fd6bfcea8f61cd78f9ed0f9cd9c9a6bcd6c8a3ed61c833` |
| `attribute_snippets.json` | `10b5c1cd105e54d5983c72de1b45bfc88bc7af786f7b99def2557886ff23385b` |
| `idf.npy` | `c073d642589d4ac6432f467230329b36364a01e72de63a77a3624b745b923dda` |
| `tfidf_vocab.json` | `8a78c4f20d8d85dadfd14e283d71af255482ff18aa0eb8a81716024c05ff888b` |
| `dev_hash` | `c9f64fafbd10de26669f0ff07491bd926889252b1d282ae609b3c3ff2b2ac231` |
| `banks.general` | `4cfc4553bdd06b6c962938527e6883ff71d649f3860ff58182fea77b7e5d41c6` |
| `banks.anchors` | `6bb6ca89a3dfaef56636298b48629c10a0ad9d2cdba1114356de57ae4ecd15ce` |
| `pool_sha256` | `880eb12df0ec494c623727e577fcef872ab77379536436a6a2fceb925edb62d3` |
| `Upstream manifest` | `79db59a07beff276af8b1518980652489125d0e19e6c3aca7114282422823941` |

The original anchor bank and the extended candidate pool have distinct
digests. At least 5,857 of 8,192 candidates survived filtering at every
confirmation batch. The three `anchor_digests` arrays match element by
element over all ten batches. AlphaEdit uses the selected windows for
diagnostics, while both matched arms also use them for their solves.

| Batch | Selected bank SHA-256 |
| --- | --- |
| 1 | `e6202fd9e7f73738c472e8a069f834088c29cabcbaef430bf544c190f644b2da` |
| 2 | `36af27efe61ba1a8b90e562b80f8d372f2038958d568b8899e2034fb6bf124c3` |
| 3 | `eb077a19c56e9c3e1ec7e7346f23f002a4d5d7fac12964ce6ac5b9e36a8353bc` |
| 4 | `7f6335b72ae9dcdc50201f55128a644bdaeb0dc53b9db81b4c413ebfb9c1c2df` |
| 5 | `6f9131223f37cbf10e099a60d10cf7d83ff47279da90827d5bca764890a79154` |
| 6 | `14166afa5a61a493d3557b75aad290ac470b69a46acd366ab374b6ad937ba277` |
| 7 | `71b6071f60e1566a5852227320be45db48c2c4975790271570adfae27fb28048` |
| 8 | `89868ae63ab9cfa7ccab5d07af2bd9eebe01793d945195bd47b95a374a340e7e` |
| 9 | `3ed2a022942ee9d906164626da0b8fecd63cf4b91ba669a0fd69e314ad73ea11` |
| 10 | `d85804622f5a31ee1563e16fd3c970df05fcb622cf16013bc22b2a124b75a93c` |

## Execution and receipt integrity

| Stage | Modal application | Source commit |
| --- | --- | --- |
| Timing | `ap-S4ercSptBRsEIWIg9Ob4UY` | `ada2d3963a4a4d16f9f27714593f99e9e653b66a` |
| Selection | `ap-MPX0vMSCSftluKJ1xN9QEu` | `fde765ff329c4ab156f4f826dfd4abe425812172` |
| Confirmation through pause | `ap-qBMNhEsrd93u0GIO8Koqz3` | `e1c40a33a67a2a0b7f14a7bffa88b8689a564acd` |
| Confirmation after resume | `ap-HgdHa1uqTcNmLLrDzeYtMO` | `69d4eec3cf1522de159334e5b084351954b7a763` |

Two workers ran sequentially on `d4353680f80f49bb9ba00b7bcea0cbd5`,
with only one writer at a time. The first completed AlphaEdit (10/10) and
StaticAnchor (10/10), then saved CascadeCov Batch 1 (1/10). The
8,700 s budget check triggered a clean `PauseRun` before the next batch.
The second worker tightened only resource limits and accounting, with
a 6,000 s execution limit and 600 s startup limit. It resumed CascadeCov
from the saved Batch 1 state and completed Batches 2–10 (10/10).
The final receipt has `status = "complete"`.

The serialized `development` and `frozen` sections are byte-for-byte
identical across the frozen, paused and complete receipts. Both finished
trajectories and CascadeCov's Batch 1 checkpoint, ranks and bank digest
are byte-for-byte identical between the paused and complete records.

| Record | Bytes | SHA-256 |
| --- | --- | --- |
| Timing JSON | 8,734 | `a1cd4f3493f54a52a029a0ab177e18678b8174050a3a9282b0e9af52bc32c29a` |
| Frozen grid JSON | 20,280 | `602a5cdb964698464f4a60de75fe1f3cc7b09c3e064c8de15c23542813f78ffa` |
| Paused JSON | 58,876 | `d12937e25b78875b2c483e83fddeeea6224add15729e661dfe0e1a3d6bae6d2c` |
| Complete JSON | 68,296 | `94bfc33f2e87448cb5a51b4e63d92dcd6f8f62a7c16c1e0f31f168aaa2ed1527` |
| Complete Markdown | 3,307 | `d694f5c6e1dec99165625dfd0f69df9d3334f5bf2c9054f80a50db1cb8220342` |

On the `muat-alphaedit-cache` volume, timing is stored at
`/vol/e3bab637c8894d10b40446e9c446d72b/alphaedit-dev-timing.json`.
The live result is
`/vol/d4353680f80f49bb9ba00b7bcea0cbd5/alphaedit-hillclimb.json`,
with `alphaedit-hillclimb.md` alongside it. The following paths locate
the archived JSON records relative to the volume root.

- `frozen_snapshots/d4353680f80f49bb9ba00b7bcea0cbd5/alphaedit-hillclimb.json`
- `frozen_snapshots/d4353680f80f49bb9ba00b7bcea0cbd5_after_shard1/alphaedit-hillclimb.json`
- `frozen_snapshots/d4353680f80f49bb9ba00b7bcea0cbd5_triad_complete/alphaedit-hillclimb.json`

## Yoneda.edit 3,000-edit sequential extension

Extending sequential editing from `1,000` to **`3,000` MultiCounterFact edits** (`30` batches of `100` edits) exposes cumulative drift of live activation moments relative to the fixed static `AlphaEdit` projector (`S` dropping from `0.8659` at `1,000` edits to `0.8198` at `3,000` edits, harmonic greedy accuracy `H` dropping from `0.2201` to `0.1510`, early retention dropping from `0.9450` to `0.8250`, and held-out Wikipedia perplexity rising from `15.9220` to `20.5917` against unedited `Origin` `14.4467`).

**`Yoneda-AdaptiveCascade`** couples the frozen spectral projector settings (`beta = 0.25, gamma = 0.01, power = 2`) to closed-loop drift feedback from the frozen shared `Yoneda` behavioral encoder (`/vol_yoneda/atlas_v1/trunk/yoneda_trunk_v1.safetensors`, SHA-256 `ef528020d87e21d6af674d972cc18722109b16aa33c10291f5fc3a8ab92d8de7`). At Batch 1 (clean weights), `Feedback` seeds `cached_projectors` with the clean large-corpus hard projectors `P_0` and records the clean 128-dimensional behavioral code on the `120` target-decontaminated Rosetta prompts (`[128..247]`, `panel_sha256 = 3aafd3c510e4e99a52389dc0280b4b73f84a8affefc1dc166c339b141872c18f`). Before each subsequent batch (`2..30`), a live spectral refresh triggers strictly when Euclidean code distance from the `last_build` reference exceeds the development-calibrated threshold $\tau = 0.1059046206$ (`1.5` times the mean adjacent drift across four 100-edit development batches); otherwise the cached projectors are reused at zero covariance and SVD cost.

### Summary at 3,000 sequential edits (Batch 30)

- **Closed-Loop Retention and Capability vs Static `AlphaEdit`:** At `3,000` edits, `Yoneda-AdaptiveCascade` achieves **`S = 0.8297`** (vs `AlphaEdit` `0.8198`, **`+0.99` percentage points**), **`H = 0.1781`** (vs `0.1510`, **`+2.71` pp**), **`early_retention = 0.8650`** (vs `0.8250`, **`+4.00` pp** on the first 200 rewrites), and **`anchor_ppl = 19.0340`** (vs `20.5917`, reducing excess perplexity increase over `Origin` `14.4467` by **`25.35%`**; `ngram_entropy` `5.7803` vs `5.8186`).
- **Refresh Cost and Quality Trade-Offs vs Every-Batch Refresh (`AlphaEdit-SpectralCascade` and `AlphaEdit-CascadeCov`):** Across the `29` post-seed batches (`2..30`), `Yoneda-AdaptiveCascade` triggered **`9` spectral refreshes** (`Batches 4, 6, 10, 12, 13, 18, 23, 27, 29`) and **`20` projector reuses (`69.0%` reuse rate)**, reducing cumulative 30-batch covariance + SVD maintenance time from **`2256.85 s`** (`AlphaEdit-SpectralCascade`, refreshing all 30 batches) to **`674.87 s`** (**`3.34x` faster projector maintenance**, or **`2.77x` faster** across projector maintenance plus measured behavioral probes `674.87 + 139.72 = 814.59 s`). At `3,000` edits, `Yoneda-AdaptiveCascade` finishes slightly ahead of `AlphaEdit-SpectralCascade` on `S` (`0.8297` vs `0.8284`), `early_retention` (`0.8650` vs `0.8450`, `+2.00` pp), and `anchor_ppl` (`19.0340` vs `19.0937`), while `AlphaEdit-SpectralCascade` has slightly higher `H` (`0.1790` vs `0.1781`); compared with every-batch hard `AlphaEdit-CascadeCov` (which lacks a complete 30-batch timing prefix due to its inherited `1..10` state), `Yoneda-AdaptiveCascade` leads on `S` (`0.8297` vs `0.8261`) and `H` (`0.1781` vs `0.1556`, `+2.25` pp) with matched `0.8650` retention, while `AlphaEdit-CascadeCov` has slightly lower `anchor_ppl` (`19.0081` vs `19.0340`) and higher `ngram_entropy` (`5.8729` vs `5.7803`).
- **Measured Endpoints and Unscored Arms:** `AlphaEdit-StaticAnchor` was evaluated through Batch `10` (`1,000` edits) only (`[1, 2, 5, 10]`) and has no Batch `15..30` observations. `MEMIT_seq`, `NSE`, `AlphaEdit-InterBatchCov` and `AlphaEdit-RandomNullControl` remain unscored in confirmation.

### Extension split, decontamination, and development micro-gate

- **CPU anchor-pool preparation (`ap-F0zc1lCIwTIlqnEnUnsjta`, `--mode extend-anchor-pool`):** Verified `v5` statistics `cache_hit = true`, preserved the original `1,000` confirmation rows (`0..1054`) and `400` development rows (`1055..1474`), resumed confirmation selection at `extension_start_index = 1475` (`extension_first_case_id = 1553`) to assemble `3,000` disjoint confirmation cases (`test_ids_sha256 = b0e51cb414c48299a000f9ef84c1ecd7c38be8b7de44e920abbb405ee69434c3`), screened the `128` Rosetta prompts against all development and 3,000 confirmation targets (`120` surviving prompts `[128..247]`, `panel_sha256 = 3aafd3c510e4e99a52389dc0280b4b73f84a8affefc1dc166c339b141872c18f`), and extended the Wikipedia pool past the 100k clean-moment articles to `16,384` windows (`pool_sha256 = 66c3d2ef3250ed0e0ccb4cdcec11622f30c793883962389c3e0532acd7881104`, with `9,530` of `16,384` windows surviving decontamination at Batch 30 in `extend-anchor-pool`, while forked `pool_surviving_min` retains the inherited Stage 1 `8,192`-pool minimum `5,857` via `min(inherited, live)`; 30-batch `anchor_digests` ordered SHA-256 `2dbef3ad3528121eb5042d052232eac34c1cf7feffa8852ce90543a3b9c835b7`).
- **Development micro-gate (`ap-h89riFXiRjQwwZdqUXhYow`, `run_id = 231703db23444cc2acf5c184d6736998`):** Mounted `yoneda-shared-atlas` as a standard Modal volume with **read-only usage in code** (`modal_app.py:17,128,145`, reading `yoneda_trunk_v1.safetensors` without writes). Confirmation target strings were read solely for Rosetta prompt decontamination screening and discarded before model execution; **zero confirmation edits, forward passes, or scores were opened** (`confirmation_cases_opened = 0`, `trajectories = {}`). Four sequential 100-edit static `AlphaEdit` development batches produced `dev_drifts = [0.021603, 0.126680, 0.024809, 0.109320]`, freezing `drift_threshold = 0.1059046206` (`1.5 * mean`), verifying four ordered `KeySketch` updates (`max_dev_woodbury_rel_diff = 1.151e-15 < 1e-6`), and passing full checkpoint reload parity (`reload_verified = true`, `status = "complete"`, `passed = true`).

### Target preference across Batches 1–30 (`100` to `3,000` edits)

| Arm | Batch | Edits | S | Efficacy | Generalization | Specificity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Origin` | 1 | 100 | 0.2642 | 0.1800 | 0.2200 | 0.7970 |
| `AlphaEdit` | 1 | 100 | 0.8865 | 1.0000 | 0.9700 | 0.7390 |
| `AlphaEdit-StaticAnchor` | 1 | 100 | 0.8840 | 1.0000 | 0.9750 | 0.7310 |
| `AlphaEdit-CascadeCov` | 1 | 100 | 0.8860 | 1.0000 | 0.9750 | 0.7350 |
| `AlphaEdit-SpectralCascade` | 1 | 100 | 0.8851 | 1.0000 | 0.9700 | 0.7360 |
| `Yoneda-AdaptiveCascade` | 1 | 100 | 0.8865 | 1.0000 | 0.9700 | 0.7390 |
| `Origin` | 2 | 200 | 0.2920 | 0.2100 | 0.2375 | 0.7690 |
| `AlphaEdit` | 2 | 200 | 0.8783 | 1.0000 | 0.9675 | 0.7235 |
| `AlphaEdit-StaticAnchor` | 2 | 200 | 0.8742 | 1.0000 | 0.9625 | 0.7180 |
| `AlphaEdit-CascadeCov` | 2 | 200 | 0.8756 | 1.0000 | 0.9675 | 0.7180 |
| `AlphaEdit-SpectralCascade` | 2 | 200 | 0.8746 | 1.0000 | 0.9650 | 0.7175 |
| `Yoneda-AdaptiveCascade` | 2 | 200 | 0.8783 | 1.0000 | 0.9675 | 0.7235 |
| `Origin` | 5 | 500 | 0.2720 | 0.1920 | 0.2200 | 0.7828 |
| `AlphaEdit` | 5 | 500 | 0.8754 | 1.0000 | 0.9600 | 0.7218 |
| `AlphaEdit-StaticAnchor` | 5 | 500 | 0.8717 | 1.0000 | 0.9590 | 0.7148 |
| `AlphaEdit-CascadeCov` | 5 | 500 | 0.8724 | 1.0000 | 0.9610 | 0.7152 |
| `AlphaEdit-SpectralCascade` | 5 | 500 | 0.8737 | 1.0000 | 0.9600 | 0.7184 |
| `Yoneda-AdaptiveCascade` | 5 | 500 | 0.8751 | 1.0000 | 0.9610 | 0.7206 |
| `Origin` | 10 | 1,000 | 0.2892 | 0.2070 | 0.2340 | 0.7872 |
| `AlphaEdit` | 10 | 1,000 | 0.8659 | 0.9980 | 0.9560 | 0.7059 |
| `AlphaEdit-StaticAnchor` | 10 | 1,000 | 0.8587 | 1.0000 | 0.9585 | 0.6895 |
| `AlphaEdit-CascadeCov` | 10 | 1,000 | 0.8638 | 1.0000 | 0.9650 | 0.6961 |
| `AlphaEdit-SpectralCascade` | 10 | 1,000 | 0.8645 | 0.9980 | 0.9620 | 0.6999 |
| `Yoneda-AdaptiveCascade` | 10 | 1,000 | 0.8664 | 0.9990 | 0.9615 | 0.7034 |
| `Origin` | 15 | 1,500 | 0.2962 | 0.2133 | 0.2397 | 0.7891 |
| `AlphaEdit` | 15 | 1,500 | 0.8495 | 0.9973 | 0.9430 | 0.6810 |
| `AlphaEdit-CascadeCov` | 15 | 1,500 | 0.8531 | 0.9967 | 0.9577 | 0.6807 |
| `AlphaEdit-SpectralCascade` | 15 | 1,500 | 0.8577 | 0.9953 | 0.9553 | 0.6915 |
| `Yoneda-AdaptiveCascade` | 15 | 1,500 | 0.8569 | 0.9960 | 0.9503 | 0.6921 |
| `Origin` | 20 | 2,000 | 0.2923 | 0.2080 | 0.2390 | 0.7873 |
| `AlphaEdit` | 20 | 2,000 | 0.8399 | 0.9955 | 0.9330 | 0.6687 |
| `AlphaEdit-CascadeCov` | 20 | 2,000 | 0.8418 | 0.9955 | 0.9435 | 0.6669 |
| `AlphaEdit-SpectralCascade` | 20 | 2,000 | 0.8468 | 0.9965 | 0.9470 | 0.6742 |
| `Yoneda-AdaptiveCascade` | 20 | 2,000 | 0.8460 | 0.9980 | 0.9410 | 0.6751 |
| `Origin` | 25 | 2,500 | 0.2915 | 0.2096 | 0.2354 | 0.7865 |
| `AlphaEdit` | 25 | 2,500 | 0.8278 | 0.9916 | 0.9222 | 0.6531 |
| `AlphaEdit-CascadeCov` | 25 | 2,500 | 0.8342 | 0.9956 | 0.9338 | 0.6574 |
| `AlphaEdit-SpectralCascade` | 25 | 2,500 | 0.8383 | 0.9956 | 0.9344 | 0.6648 |
| `Yoneda-AdaptiveCascade` | 25 | 2,500 | 0.8367 | 0.9964 | 0.9356 | 0.6610 |
| `Origin` | 30 | 3,000 | 0.2872 | 0.2060 | 0.2315 | 0.7872 |
| `AlphaEdit` | 30 | 3,000 | 0.8198 | 0.9913 | 0.9138 | 0.6425 |
| `AlphaEdit-CascadeCov` | 30 | 3,000 | 0.8261 | 0.9940 | 0.9252 | 0.6473 |
| `AlphaEdit-SpectralCascade` | 30 | 3,000 | 0.8284 | 0.9937 | 0.9290 | 0.6500 |
| `Yoneda-AdaptiveCascade` | 30 | 3,000 | 0.8297 | 0.9937 | 0.9280 | 0.6529 |

### Greedy completion and early retention across Batches 1–30

| Arm | Batch | Edits | H | Efficacy | Generalization | Specificity | Early retention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Origin` | 1 | 100 | 0.0000 | 0.0000 | 0.0050 | 0.1640 | 0.0000 |
| `AlphaEdit` | 1 | 100 | 0.3323 | 1.0000 | 0.6900 | 0.1520 | 1.0000 |
| `AlphaEdit-StaticAnchor` | 1 | 100 | 0.3327 | 1.0000 | 0.6950 | 0.1520 | 1.0000 |
| `AlphaEdit-CascadeCov` | 1 | 100 | 0.3311 | 1.0000 | 0.6950 | 0.1510 | 1.0000 |
| `AlphaEdit-SpectralCascade` | 1 | 100 | 0.3283 | 1.0000 | 0.6800 | 0.1500 | 1.0000 |
| `Yoneda-AdaptiveCascade` | 1 | 100 | 0.3323 | 1.0000 | 0.6900 | 0.1520 | 1.0000 |
| `Origin` | 2 | 200 | 0.0000 | 0.0000 | 0.0075 | 0.1255 | 0.0000 |
| `AlphaEdit` | 2 | 200 | 0.2676 | 0.9900 | 0.7000 | 0.1140 | 0.9900 |
| `AlphaEdit-StaticAnchor` | 2 | 200 | 0.2628 | 0.9950 | 0.6925 | 0.1115 | 0.9950 |
| `AlphaEdit-CascadeCov` | 2 | 200 | 0.2609 | 0.9950 | 0.6925 | 0.1105 | 0.9950 |
| `AlphaEdit-SpectralCascade` | 2 | 200 | 0.2657 | 0.9900 | 0.6800 | 0.1135 | 0.9900 |
| `Yoneda-AdaptiveCascade` | 2 | 200 | 0.2676 | 0.9900 | 0.7000 | 0.1140 | 0.9900 |
| `Origin` | 5 | 500 | 0.0000 | 0.0000 | 0.0030 | 0.1034 | 0.0000 |
| `AlphaEdit` | 5 | 500 | 0.2333 | 0.9940 | 0.6850 | 0.0962 | 0.9900 |
| `AlphaEdit-StaticAnchor` | 5 | 500 | 0.2438 | 0.9920 | 0.6980 | 0.1014 | 0.9900 |
| `AlphaEdit-CascadeCov` | 5 | 500 | 0.2422 | 0.9940 | 0.6940 | 0.1006 | 0.9900 |
| `AlphaEdit-SpectralCascade` | 5 | 500 | 0.2471 | 0.9900 | 0.6950 | 0.1032 | 0.9800 |
| `Yoneda-AdaptiveCascade` | 5 | 500 | 0.2434 | 0.9920 | 0.6880 | 0.1014 | 0.9850 |
| `Origin` | 10 | 1,000 | 0.0023 | 0.0010 | 0.0035 | 0.1119 | 0.0000 |
| `AlphaEdit` | 10 | 1,000 | 0.2201 | 0.9860 | 0.6880 | 0.0896 | 0.9450 |
| `AlphaEdit-StaticAnchor` | 10 | 1,000 | 0.2109 | 0.9870 | 0.6855 | 0.0851 | 0.9700 |
| `AlphaEdit-CascadeCov` | 10 | 1,000 | 0.2129 | 0.9910 | 0.6950 | 0.0859 | 0.9750 |
| `AlphaEdit-SpectralCascade` | 10 | 1,000 | 0.2309 | 0.9830 | 0.6955 | 0.0949 | 0.9400 |
| `Yoneda-AdaptiveCascade` | 10 | 1,000 | 0.2240 | 0.9830 | 0.6965 | 0.0914 | 0.9450 |
| `Origin` | 15 | 1,500 | 0.0030 | 0.0013 | 0.0043 | 0.1101 | 0.0000 |
| `AlphaEdit` | 15 | 1,500 | 0.1911 | 0.9767 | 0.6597 | 0.0760 | 0.9250 |
| `AlphaEdit-CascadeCov` | 15 | 1,500 | 0.1974 | 0.9820 | 0.6723 | 0.0788 | 0.9500 |
| `AlphaEdit-SpectralCascade` | 15 | 1,500 | 0.2043 | 0.9767 | 0.6747 | 0.0821 | 0.9300 |
| `Yoneda-AdaptiveCascade` | 15 | 1,500 | 0.2051 | 0.9760 | 0.6647 | 0.0827 | 0.9300 |
| `Origin` | 20 | 2,000 | 0.0032 | 0.0015 | 0.0037 | 0.1084 | 0.0000 |
| `AlphaEdit` | 20 | 2,000 | 0.1757 | 0.9715 | 0.6398 | 0.0691 | 0.9000 |
| `AlphaEdit-CascadeCov` | 20 | 2,000 | 0.1777 | 0.9765 | 0.6418 | 0.0699 | 0.9150 |
| `AlphaEdit-SpectralCascade` | 20 | 2,000 | 0.1981 | 0.9740 | 0.6522 | 0.0795 | 0.9050 |
| `Yoneda-AdaptiveCascade` | 20 | 2,000 | 0.1933 | 0.9740 | 0.6530 | 0.0771 | 0.9200 |
| `Origin` | 25 | 2,500 | 0.0033 | 0.0016 | 0.0036 | 0.1111 | 0.0000 |
| `AlphaEdit` | 25 | 2,500 | 0.1673 | 0.9596 | 0.6144 | 0.0655 | 0.8550 |
| `AlphaEdit-CascadeCov` | 25 | 2,500 | 0.1699 | 0.9664 | 0.6100 | 0.0668 | 0.9050 |
| `AlphaEdit-SpectralCascade` | 25 | 2,500 | 0.1876 | 0.9668 | 0.6230 | 0.0749 | 0.8800 |
| `Yoneda-AdaptiveCascade` | 25 | 2,500 | 0.1841 | 0.9652 | 0.6292 | 0.0732 | 0.8800 |
| `Origin` | 30 | 3,000 | 0.0034 | 0.0017 | 0.0037 | 0.1113 | 0.0000 |
| `AlphaEdit` | 30 | 3,000 | 0.1510 | 0.9493 | 0.5962 | 0.0584 | 0.8250 |
| `AlphaEdit-CascadeCov` | 30 | 3,000 | 0.1556 | 0.9580 | 0.5977 | 0.0604 | 0.8650 |
| `AlphaEdit-SpectralCascade` | 30 | 3,000 | 0.1790 | 0.9570 | 0.6153 | 0.0710 | 0.8450 |
| `Yoneda-AdaptiveCascade` | 30 | 3,000 | 0.1781 | 0.9593 | 0.6175 | 0.0705 | 0.8650 |

### Wikipedia preservation and generation across Batches 1–30

| Arm | Batch | Edits | PPL | Ratio | ΔNLL | Generated cases | Entropy | TF-IDF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Origin` | 1 | 100 | 14.4467 | 1.0000 | +0.0000 | 100 | 6.2597 | 0.2971 |
| `AlphaEdit` | 1 | 100 | 14.5135 | 1.0046 | +0.0046 | 100 | 6.2388 | 0.4273 |
| `AlphaEdit-StaticAnchor` | 1 | 100 | 14.5027 | 1.0039 | +0.0039 | 100 | 6.2373 | 0.4309 |
| `AlphaEdit-CascadeCov` | 1 | 100 | 14.4988 | 1.0036 | +0.0036 | 100 | 6.2396 | 0.4319 |
| `AlphaEdit-SpectralCascade` | 1 | 100 | 14.4865 | 1.0028 | +0.0028 | 100 | 6.2473 | 0.4261 |
| `Yoneda-AdaptiveCascade` | 1 | 100 | 14.5135 | 1.0046 | +0.0046 | 100 | 6.2388 | 0.4273 |
| `Origin` | 2 | 200 | 14.4467 | 1.0000 | +0.0000 | 200 | 6.2663 | 0.3072 |
| `AlphaEdit` | 2 | 200 | 14.5918 | 1.0100 | +0.0100 | 200 | 6.2153 | 0.4204 |
| `AlphaEdit-StaticAnchor` | 2 | 200 | 14.6085 | 1.0112 | +0.0111 | 200 | 6.2037 | 0.4225 |
| `AlphaEdit-CascadeCov` | 2 | 200 | 14.5953 | 1.0103 | +0.0102 | 200 | 6.2145 | 0.4239 |
| `AlphaEdit-SpectralCascade` | 2 | 200 | 14.5646 | 1.0082 | +0.0081 | 200 | 6.2207 | 0.4220 |
| `Yoneda-AdaptiveCascade` | 2 | 200 | 14.5918 | 1.0100 | +0.0100 | 200 | 6.2153 | 0.4204 |
| `Origin` | 5 | 500 | 14.4467 | 1.0000 | +0.0000 | 200 | 6.2709 | 0.3218 |
| `AlphaEdit` | 5 | 500 | 15.0166 | 1.0395 | +0.0387 | 200 | 6.1394 | 0.4075 |
| `AlphaEdit-StaticAnchor` | 5 | 500 | 15.0204 | 1.0397 | +0.0389 | 200 | 6.1570 | 0.4096 |
| `AlphaEdit-CascadeCov` | 5 | 500 | 14.9514 | 1.0349 | +0.0343 | 200 | 6.1592 | 0.4097 |
| `AlphaEdit-SpectralCascade` | 5 | 500 | 14.8879 | 1.0305 | +0.0301 | 200 | 6.1557 | 0.4057 |
| `Yoneda-AdaptiveCascade` | 5 | 500 | 14.9617 | 1.0356 | +0.0350 | 200 | 6.1587 | 0.4095 |
| `Origin` | 10 | 1,000 | 14.4467 | 1.0000 | +0.0000 | 200 | 6.2781 | 0.3170 |
| `AlphaEdit` | 10 | 1,000 | 15.9220 | 1.1021 | +0.0972 | 200 | 6.0161 | 0.3900 |
| `AlphaEdit-StaticAnchor` | 10 | 1,000 | 15.7164 | 1.0879 | +0.0842 | 200 | 6.0604 | 0.4041 |
| `AlphaEdit-CascadeCov` | 10 | 1,000 | 15.4863 | 1.0720 | +0.0695 | 200 | 6.0953 | 0.4078 |
| `AlphaEdit-SpectralCascade` | 10 | 1,000 | 15.4319 | 1.0682 | +0.0660 | 200 | 6.0542 | 0.3931 |
| `Yoneda-AdaptiveCascade` | 10 | 1,000 | 15.5381 | 1.0756 | +0.0728 | 200 | 6.0572 | 0.3965 |
| `Origin` | 15 | 1,500 | 14.4467 | 1.0000 | +0.0000 | 200 | 6.2600 | 0.3140 |
| `AlphaEdit` | 15 | 1,500 | 17.0396 | 1.1795 | +0.1651 | 200 | 6.0084 | 0.4035 |
| `AlphaEdit-CascadeCov` | 15 | 1,500 | 16.3189 | 1.1296 | +0.1219 | 200 | 6.0593 | 0.4102 |
| `AlphaEdit-SpectralCascade` | 15 | 1,500 | 16.2897 | 1.1276 | +0.1201 | 200 | 6.0442 | 0.4067 |
| `Yoneda-AdaptiveCascade` | 15 | 1,500 | 16.4447 | 1.1383 | +0.1295 | 200 | 6.0328 | 0.3985 |
| `Origin` | 20 | 2,000 | 14.4467 | 1.0000 | +0.0000 | 200 | 6.2781 | 0.3090 |
| `AlphaEdit` | 20 | 2,000 | 18.0064 | 1.2464 | +0.2203 | 200 | 5.9314 | 0.3699 |
| `AlphaEdit-CascadeCov` | 20 | 2,000 | 17.0069 | 1.1772 | +0.1632 | 200 | 6.0309 | 0.3938 |
| `AlphaEdit-SpectralCascade` | 20 | 2,000 | 17.0568 | 1.1807 | +0.1661 | 200 | 5.9688 | 0.3822 |
| `Yoneda-AdaptiveCascade` | 20 | 2,000 | 17.2124 | 1.1914 | +0.1752 | 200 | 5.9544 | 0.3735 |
| `Origin` | 25 | 2,500 | 14.4467 | 1.0000 | +0.0000 | 200 | 6.2733 | 0.3169 |
| `AlphaEdit` | 25 | 2,500 | 19.2570 | 1.3330 | +0.2874 | 200 | 5.9162 | 0.3954 |
| `AlphaEdit-CascadeCov` | 25 | 2,500 | 17.8347 | 1.2345 | +0.2107 | 200 | 5.9985 | 0.4060 |
| `AlphaEdit-SpectralCascade` | 25 | 2,500 | 17.9106 | 1.2398 | +0.2149 | 200 | 5.9656 | 0.3967 |
| `Yoneda-AdaptiveCascade` | 25 | 2,500 | 18.0011 | 1.2460 | +0.2200 | 200 | 5.9018 | 0.3897 |
| `Origin` | 30 | 3,000 | 14.4467 | 1.0000 | +0.0000 | 200 | 6.2762 | 0.3208 |
| `AlphaEdit` | 30 | 3,000 | 20.5917 | 1.4254 | +0.3544 | 200 | 5.8186 | 0.3601 |
| `AlphaEdit-CascadeCov` | 30 | 3,000 | 19.0081 | 1.3157 | +0.2744 | 200 | 5.8729 | 0.3643 |
| `AlphaEdit-SpectralCascade` | 30 | 3,000 | 19.0937 | 1.3217 | +0.2789 | 200 | 5.8074 | 0.3528 |
| `Yoneda-AdaptiveCascade` | 30 | 3,000 | 19.0340 | 1.3175 | +0.2758 | 200 | 5.7803 | 0.3542 |

### Layerwise nullspace drift and leakage at Batch 30 (`3,000` edits)

| Arm | Layer | Paired drift | Cross-bank drift | Stale leakage | Updated leakage | Used leakage | Weight drift |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Origin` | 13 | 0.0000 | 0.3591 | 0.4090 | 0.3366 | — | 0.0000 |
| `AlphaEdit` | 13 | 0.0000 | 0.3591 | 0.4090 | 0.3366 | 0.4090 | 1.0065 |
| `AlphaEdit-CascadeCov` | 13 | 0.0000 | 0.3591 | 0.4090 | 0.3366 | 0.3356 | 1.0138 |
| `AlphaEdit-SpectralCascade` | 13 | 0.0000 | 0.3591 | 0.4090 | 0.3366 | 0.1866 | 0.7952 |
| `Yoneda-AdaptiveCascade` | 13 | 0.0000 | 0.3591 | 0.4090 | 0.3366 | 0.1866 | 0.8094 |
| `Origin` | 14 | 0.0000 | 0.3222 | 0.3844 | 0.3167 | — | 0.0000 |
| `AlphaEdit` | 14 | 0.0348 | 0.3189 | 0.3904 | 0.3111 | 0.3904 | 1.0929 |
| `AlphaEdit-CascadeCov` | 14 | 0.0289 | 0.3213 | 0.3902 | 0.3099 | 0.3093 | 1.1061 |
| `AlphaEdit-SpectralCascade` | 14 | 0.0155 | 0.3212 | 0.3873 | 0.3136 | 0.1717 | 0.8471 |
| `Yoneda-AdaptiveCascade` | 14 | 0.0171 | 0.3196 | 0.3875 | 0.3137 | 0.1719 | 0.8625 |
| `Origin` | 15 | 0.0000 | 0.3380 | 0.3688 | 0.3025 | — | 0.0000 |
| `AlphaEdit` | 15 | 0.0738 | 0.3422 | 0.3801 | 0.2931 | 0.3801 | 1.1835 |
| `AlphaEdit-CascadeCov` | 15 | 0.0402 | 0.3349 | 0.3784 | 0.2966 | 0.2962 | 1.2008 |
| `AlphaEdit-SpectralCascade` | 15 | 0.0252 | 0.3354 | 0.3740 | 0.2997 | 0.1635 | 0.9236 |
| `Yoneda-AdaptiveCascade` | 15 | 0.0319 | 0.3355 | 0.3744 | 0.2990 | 0.1634 | 0.9391 |
| `Origin` | 16 | 0.0000 | 0.3211 | 0.3538 | 0.2917 | — | 0.0000 |
| `AlphaEdit` | 16 | 0.1254 | 0.3584 | 0.3717 | 0.2789 | 0.3717 | 1.3526 |
| `AlphaEdit-CascadeCov` | 16 | 0.0649 | 0.3239 | 0.3680 | 0.2860 | 0.2853 | 1.3729 |
| `AlphaEdit-SpectralCascade` | 16 | 0.0439 | 0.3229 | 0.3620 | 0.2887 | 0.1561 | 1.0592 |
| `Yoneda-AdaptiveCascade` | 16 | 0.0533 | 0.3252 | 0.3631 | 0.2876 | 0.1559 | 1.0743 |
| `Origin` | 17 | 0.0000 | 0.3459 | 0.3273 | 0.2675 | — | 0.0000 |
| `AlphaEdit` | 17 | 0.1824 | 0.3556 | 0.3533 | 0.2500 | 0.3533 | 1.7209 |
| `AlphaEdit-CascadeCov` | 17 | 0.1083 | 0.3224 | 0.3481 | 0.2585 | 0.2578 | 1.7377 |
| `AlphaEdit-SpectralCascade` | 17 | 0.0835 | 0.3232 | 0.3403 | 0.2622 | 0.1416 | 1.3559 |
| `Yoneda-AdaptiveCascade` | 17 | 0.1040 | 0.3222 | 0.3422 | 0.2612 | 0.1417 | 1.3709 |

By layer 17 after `3,000` edits, paired activation-moment drift reached `0.1824` under static `AlphaEdit` (`stale_leakage = used_leakage = 0.3533`), compared with `0.1083` for `AlphaEdit-CascadeCov` (`used_leakage = 0.2578`), `0.0835` for `AlphaEdit-SpectralCascade` (`used_leakage = 0.1416`), and `0.1040` for `Yoneda-AdaptiveCascade` (`used_leakage = 0.1417`).

### Closed-loop behavioral drift trajectory (`Yoneda-AdaptiveCascade`, Batches 1–30)

Only `yoneda_encoded_drift` (Euclidean distance in the frozen 128-dimensional `Yoneda` behavioral space relative to `last_build`) controls refresh triggering (`> 0.105905`). `yoneda_clean_drift` (distance from clean weights) and `raw_heuristic_drift` (normalized 64-probe Gram distance plus half RMS byte-NLL change relative to `last_build`) are logged passively as diagnostics and have no role in calibration or triggering.

| Batch | `yoneda_encoded_drift` (`last_build`) | `yoneda_clean_drift` (clean $W_0$) | `raw_heuristic_drift` (diagnostic) | Refresh triggered | Cumulative refreshes | Cov refresh (s) | SVD (s) | Probe (s) |
| ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 1 | 0.000000 | 0.000000 | 0.000000 | No | 0 | 0.00 | 0.00 | 4.55 |
| 2 | 0.013778 | 0.013778 | 0.033148 | No | 0 | 0.00 | 0.00 | 4.49 |
| 3 | 0.048716 | 0.048716 | 0.047964 | No | 0 | 0.00 | 0.00 | 4.47 |
| 4 | 0.158864 | 0.158864 | 0.073517 | Yes | 1 | 25.33 | 49.88 | 4.50 |
| 5 | 0.055385 | 0.213808 | 0.020412 | No | 1 | 0.00 | 0.00 | 4.93 |
| 6 | 0.134645 | 0.293125 | 0.027264 | Yes | 2 | 25.07 | 50.16 | 4.63 |
| 7 | 0.076872 | 0.369896 | 0.025894 | No | 2 | 0.00 | 0.00 | 4.68 |
| 8 | 0.059882 | 0.352877 | 0.034535 | No | 2 | 0.00 | 0.00 | 4.68 |
| 9 | 0.024953 | 0.317966 | 0.050280 | No | 2 | 0.00 | 0.00 | 4.68 |
| 10 | 0.110699 | 0.403545 | 0.047705 | Yes | 3 | 24.97 | 49.77 | 4.68 |
| 11 | 0.102728 | 0.505847 | 0.018860 | No | 3 | 0.00 | 0.00 | 4.69 |
| 12 | 0.228636 | 0.631758 | 0.023659 | Yes | 4 | 24.92 | 50.18 | 4.65 |
| 13 | 0.303550 | 0.934894 | 0.034661 | Yes | 5 | 24.89 | 50.25 | 4.66 |
| 14 | 0.005451 | 0.935267 | 0.017157 | No | 5 | 0.00 | 0.00 | 4.67 |
| 15 | 0.041323 | 0.894396 | 0.036344 | No | 5 | 0.00 | 0.00 | 4.68 |
| 16 | 0.023299 | 0.954876 | 0.053662 | No | 5 | 0.00 | 0.00 | 4.66 |
| 17 | 0.037175 | 0.968629 | 0.047575 | No | 5 | 0.00 | 0.00 | 4.67 |
| 18 | 0.124462 | 1.058165 | 0.043737 | Yes | 6 | 24.89 | 50.18 | 4.66 |
| 19 | 0.078886 | 0.979628 | 0.022568 | No | 6 | 0.00 | 0.00 | 4.67 |
| 20 | 0.027650 | 1.031374 | 0.035179 | No | 6 | 0.00 | 0.00 | 4.67 |
| 21 | 0.011745 | 1.057960 | 0.034842 | No | 6 | 0.00 | 0.00 | 4.68 |
| 22 | 0.011266 | 1.064982 | 0.039474 | No | 6 | 0.00 | 0.00 | 4.66 |
| 23 | 0.118570 | 1.176211 | 0.046000 | Yes | 7 | 24.91 | 50.04 | 4.65 |
| 24 | 0.069645 | 1.106739 | 0.018116 | No | 7 | 0.00 | 0.00 | 4.68 |
| 25 | 0.064919 | 1.111977 | 0.030961 | No | 7 | 0.00 | 0.00 | 4.69 |
| 26 | 0.018244 | 1.193957 | 0.039095 | No | 7 | 0.00 | 0.00 | 4.67 |
| 27 | 0.178873 | 1.354440 | 0.043819 | Yes | 8 | 24.87 | 49.82 | 4.68 |
| 28 | 0.012448 | 1.342627 | 0.021654 | No | 8 | 0.00 | 0.00 | 4.70 |
| 29 | 0.221967 | 1.575434 | 0.025908 | Yes | 9 | 24.91 | 49.83 | 4.68 |
| 30 | 0.087277 | 1.662134 | 0.019403 | No | 9 | 0.00 | 0.00 | 4.69 |

### Projector maintenance cost and `KeySketch` Woodbury inverse parity

`KeySketch` instruments `WoodburyGramAccumulator` strictly on the 64-coordinate principal block of the first edited layer (`transformer.h.13.mlp.c_proj`), comparing incremental float64 rank-`r` Woodbury inverse updates against a direct linear solve (`woodbury_max_rel_diff`) and separately measuring discrepancy against the upstream float32 key-Gram accumulator (`woodbury_cache_rel_diff`). This diagnostic does not modify weight updates or verify the full five-layer projected solver. Because `AlphaEdit`, `AlphaEdit-StaticAnchor` and `AlphaEdit-CascadeCov` inherited Batches `1..10` from `d4353680f80f49bb9ba00b7bcea0cbd5` prior to `trace` instrumentation, no historical timings or sketch errors are imputed for Batches `1..10`; cumulative 30-batch projector timings are reported strictly for arms observed continuously from Batch 1.

| Arm | Final Edits | 30-Batch Cov Refresh (s) | 30-Batch SVD (s) | 30-Batch Cov + SVD (s) | Max `woodbury_max_rel_diff` | Max `woodbury_cache_rel_diff` | Observation Scope |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `Origin` | 3,000 | 0.00 | 0.00 | 0.00 | n/a | n/a | Batches 1–30 (unedited baseline; no KeySketch) |
| `AlphaEdit` | 3,000 | n/a (incomplete prefix) | n/a (incomplete prefix) | n/a (incomplete prefix) | 1.152e-15 | 1.112e-07 | Batches 11–30 instrumented (1–10 inherited from `d4353680`) |
| `AlphaEdit-StaticAnchor` | 1,000 | n/a (incomplete prefix) | n/a (incomplete prefix) | n/a (incomplete prefix) | n/a | n/a | Batches 1–10 only (inherited from `d4353680`) |
| `AlphaEdit-CascadeCov` | 3,000 | n/a (incomplete prefix) | n/a (incomplete prefix) | n/a (incomplete prefix) | 1.152e-15 | 1.112e-07 | Batches 11–30 instrumented (1–10 inherited from `d4353680`) |
| `AlphaEdit-SpectralCascade` | 3,000 | 755.40 | 1501.45 | 2256.85 | 1.024e-15 | 2.051e-07 | Batches 1–30 fully observed |
| `Yoneda-AdaptiveCascade` | 3,000 | 224.76 | 450.10 | 674.87 | 1.024e-15 | 2.051e-07 | Batches 1–30 fully observed (9 refreshes in 2..30) |

### Selected causal anchor-bank SHA-256 digests (Batches 11–30)

Batches `1..10` match the ten selected bank digests above element for element across all five edited arms. All four 30-batch edited arms (`AlphaEdit`, `AlphaEdit-CascadeCov`, `AlphaEdit-SpectralCascade`, `Yoneda-AdaptiveCascade`) used the identical 20 selected 1,024-window anchor banks below for Batches `11..30` (30-element `ordered_digest` `2dbef3ad3528121eb5042d052232eac34c1cf7feffa8852ce90543a3b9c835b7`):

| Batch | Selected bank SHA-256 |
| ---: | --- |
| 11 | `6685ad28cd082fb20f9f42f7de3dcd5b6b34296533c91297e0f9ae0b0dd40447` |
| 12 | `6958cdb700fe62ed3b78cd15946c4b66ac50c02240f1273afb0975c5ffd0471c` |
| 13 | `5ec7b18c3c317a4b987d285141902b26fa275cc6161fd9520f87251f82440998` |
| 14 | `e6b02064eb3a2037b4f0b9420f13f6e1019b48274ca51abcf85c3f1871b45c6b` |
| 15 | `935424f8447f315f7da6cfb329019328a52add912c555e5fadd3c38cf1aaac83` |
| 16 | `85231cc158d1db1fdde65c07473952946cc6bda6e5e3a3220cec4b7d056c716a` |
| 17 | `45834d48f9aa2b7d0097dcac69ca01cde0c6150beb73f184b0c3a265013f451b` |
| 18 | `fafb16840336566de1079eccec672d0770907ed65a6335339b5249d471c0a6d8` |
| 19 | `fafb16840336566de1079eccec672d0770907ed65a6335339b5249d471c0a6d8` |
| 20 | `a0e1531c0a3485beba2ac587bae15683e8a3e43bfe0ed3e5d01cb4d96531aa60` |
| 21 | `3ec5dafc59f443ba8dc53539ef3a90541055c4fe3758d077f4c57d05be9daf08` |
| 22 | `62253158a6809c8cb6b01a06c66fb0ecb6caf1c1ffc358ea069f774f69d25caf` |
| 23 | `3bbb7f0c5b438e4856d09d2f4a7146ef2a9d63117442e6835d44b7eba0b211fb` |
| 24 | `94ea8ef70b963e4c237a4407c7cb47bc3ddbfac798001c8bf85497b69830db1d` |
| 25 | `8df37eab56fead9cd0dbe736ac8e5b932e2df09af7547889a5376f7dbaa78d09` |
| 26 | `04655b1a19ca2b9f35171c56aeb07ab676c56509a40cab934e2c6928beb8de48` |
| 27 | `4f7a17f3130a81cb7935ed3164238a12c461cd96382170d5587257fd2ccd18fb` |
| 28 | `39f7e683dd45cfbe2f98a0ba6cb19d87d12c1d2e04ae9ed3933b4ba62b21b727` |
| 29 | `57f6d6e16b3e3065df8683010b28fcd0746b7a6e72fa2a7fe46456b714612b4a` |
| 30 | `2bf577f79d414aaf2c1a6fc01a090cccef5c5145b0681e254188e79dbf2a9f8a` |

### Extension execution history and receipt digests (`acefe46def9465cba5c56bc68d5ae7f75085c1da`)

Stage 1 (`618574e88b84497bbc0c1ad98e54c607`) forked the three finished 10-batch `d4353680f80f49bb9ba00b7bcea0cbd5` arms (`AlphaEdit`, `AlphaEdit-StaticAnchor`, `AlphaEdit-CascadeCov`) and evaluated `Origin`, `AlphaEdit-SpectralCascade` and `Yoneda-AdaptiveCascade` through Batch 10 using `--calibration-run 231703db23444cc2acf5c184d6736998`. The first worker (`ap-KZXUYKlOuDV6VgKmVp7XJh`) completed `Origin` (`10/10`), `AlphaEdit-SpectralCascade` (`10/10`), and `Yoneda-AdaptiveCascade` Batches `1..4` (`4/10`) before pausing cleanly at the `6,900 s` budget check. The continuation worker (`ap-ZVoccLHtkcVjcUaLW8PXBu`) restored the Batch 4 adaptive checkpoint (including cached projectors and `last_build` reference) and completed Batches `5..10` (`status = "complete"`, preserving byte-identical prefix records for all finished arms and Batches `1..4`).

After verifying all six 10-batch trajectories, four independent sequential `--fork-from-run 618574e88b84497bbc0c1ad98e54c607 --num-batches 30 --skip-dev` workers advanced the five 30-batch arms to `3,000` edits with one active writer on `muat-alphaedit-cache` at a time and `yoneda-shared-atlas` mounted for read-only trunk access in code. The validated joined viewer summary is bundled at [`spaces/surgical_editor/yoneda_edit_summary.json`](../../../../spaces/surgical_editor/yoneda_edit_summary.json).

| Stage / Artifact | Modal App ID | Volume / Repo Path | Bytes | SHA-256 |
| --- | --- | --- | ---: | --- |
| CPU preflight (`--mode preflight`) | `ap-SuZ5EzIH2LHyhkxjfZiBfb` / `ap-ZoP7qAqCGMQdeNoEFe88QT` | n/a (`107 passed, 7 subtests`) | n/a | n/a |
| CPU pool prep (`--mode extend-anchor-pool`) | `ap-F0zc1lCIwTIlqnEnUnsjta` | `/vol/cache/data/` (`16,384` windows) | n/a | `66c3d2ef3250ed0e0ccb4cdcec11622f30c793883962389c3e0532acd7881104` |
| L40S dev micro-gate (`231703db…`) | `ap-h89riFXiRjQwwZdqUXhYow` | `/vol/231703db23444cc2acf5c184d6736998/alphaedit-micro-gate.json` | 14,484 | `71dd3da9336cd53975d3f68b22dc8d75de187f3145263e6cd4e6656a83a54a3a` |
| Stage 1 10-batch paused (`618574e8…`, `b=4`) | `ap-KZXUYKlOuDV6VgKmVp7XJh` | `/vol/618574e88b84497bbc0c1ad98e54c607/alphaedit-hillclimb.json` (paused snapshot) | 122,595 | `2b4a6afac19f08d35b1e024b20b2c82b77717485ee5be3652a62490c7c884dab` |
| Stage 1 10-batch complete (`618574e8…`, `b=10`) | `ap-ZVoccLHtkcVjcUaLW8PXBu` | `/vol/618574e88b84497bbc0c1ad98e54c607/alphaedit-hillclimb.json` | 133,747 | `415262b477efb35a2ecd1221f3921a5b5c66dbbd4c3c81ce67ad706d0f34577c` |
| Stage 2 Fork 1 (`Origin,AlphaEdit`, `b=30`) | `ap-OVGNOx1021ffXXMTDxRxaF` | `/vol/dd232f180fb44ce89de8f46da7e74b86/alphaedit-hillclimb.json` | 190,193 | `23ef5812a8acc6560ba98d45dc2a407bbda69bd35fcd11517fd8d47154170b05` |
| Stage 2 Fork 2 (`Yoneda-AdaptiveCascade`, `b=30`) | `ap-rItz0AVnnQV9XndwmJ8ahr` | `/vol/7a900e2faeb54add96ddd17bec8ea475/alphaedit-hillclimb.json` | 182,590 | `ad0a007faaf31b46f41f26b4b04d3191223b5cdb0bfbf79d51aceb6e8da522b1` |
| Stage 2 Fork 3 (`AlphaEdit-CascadeCov`, `b=30`) | `ap-IvBWG30y9xO1egf0ppQn6c` | `/vol/8cbd73463be344729a5875fb30cb88f8/alphaedit-hillclimb.json` | 177,534 | `5caded7f0cf0d254bb83a162b31edde2a633a455e6cd3012c29d34cd0c559e34` |
| Stage 2 Fork 4 (`AlphaEdit-SpectralCascade`, `b=30`) | `ap-9HombWb7r25uT1rAAQCu79` | `/vol/8fa4753e39544e7fbe8d8f8a6896c571/alphaedit-hillclimb.json` | 176,490 | `015b4ae97e6f970d6ea27c34584a7ab0c250fb8153fe1a85fe7d28f48e70d38e` |
| Bundled Space summary (`yoneda_edit_summary.json`) | n/a | `spaces/surgical_editor/yoneda_edit_summary.json` | 55,764 | `ee1680b7c10576a16eeefe67ff9fee11c1a35740c15c6f88bf6aa3ef119bb5bb` |
