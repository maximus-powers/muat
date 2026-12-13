# Sequential AlphaEdit on GPT-2 XL

After **1,000 MultiCounterFact edits**, refreshing activation moments before
each layer solve raised the preference score S from **0.8587 to 0.8638**
relative to a matched clean-weight control. It also lowered held-out
Wikipedia perplexity from **15.7164 to 15.4863**. The original AlphaEdit
projector had the highest S (**0.8659**) and neighborhood specificity
(**0.7059**), alongside the highest perplexity (**15.9220**).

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
The project compute budget cap left **six arms unscored in confirmation**.
They were `Origin`, `MEMIT_seq`, `NSE`, `AlphaEdit-InterBatchCov`,
`AlphaEdit-SpectralCascade` and `AlphaEdit-RandomNullControl`.
The complete status applies to the three evaluated arms. The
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

## Scope of subsequent diagnostics

The [extended protocol](../PROTOCOL.md) stages a frozen Yoneda encoder
and a separate raw control. Only the encoded distance to the last build
drives refresh. `KeySketch` verifies `WoodburyGramAccumulator` on a
64-coordinate block of the first edited layer (GPT-2 XL layer 13).
The full projected solver is outside this parity check. The historical
measurements above predate these diagnostics.
