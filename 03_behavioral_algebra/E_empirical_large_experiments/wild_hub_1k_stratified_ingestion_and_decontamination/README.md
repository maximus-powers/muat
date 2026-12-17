# Does screening wild donors prevent dilution?

On a fixed set of 128 open arithmetic questions, the routed pool got 36, 43
and 51 answers right as the roster grew. **Removing flagged donors changed
none of those answers.** One screened model tripped the order test. It was
never selected by the unscreened router. The gain with pool size gives no
evidence that screening caused it.

| Open repositories | Measured donors | All / order only / Min-K only / combined LCB | Best screened single | Combined change, paired 95% interval in items |
| ---: | ---: | ---: | ---: | ---: |
| 100 | 29 | 36 | 35 | - |
| 300 | 80 | 43 | 50 | +7 [3, 12] |
| 500 | 119 | 51 | 41 | +8 [4, 13] |

The best screened single won at 300. At 500 the paired difference favored
routing by 10 items [2, 18]. Intervals resample items within each operation,
holding donors and selection fixed. They do not account for shared ancestry,
multiple contrasts or task sampling. This is an open diagnostic on one
roster order. The cumulative 1,000-repository contrast remains sealed.

## From repositories to donors

The snapshot pins 1,000 public Hub revisions. Search ranked candidates by
downloads, then sampled within upload type with seed 43491. Each half has
120 adapters, 100 encoder candidates, 100 GGUF uploads, 35 causal checkpoints,
35 chat candidates and 14 merge candidates. Twelve shared references are
open. The remaining 84 open and 96 reserved uploads lack safetensors.
Tags and names describe retrieval strata, not verified model properties.
The sample overrepresents small popular backbones.

Use the saved roster for replay. The live discovery script would draw a new
sample. JSON metadata uses bytes 0-65535. Tensor files use bytes 0-7 then
exactly the declared header within that same 64 KiB window. A fixed full
window could fetch weights. Reject inconsistent responses, oversized headers,
packed parameters, unsupported architectures and sharded models. The study
budget caps full files at 1.1 GB and adapters at 160 MB. A layout hash groups
structural peers. Only matching LFS SHA-256 identities suppress a download.
Check the digest again while streaming the selected file.

The final scan admitted 29 full checkpoints and 95 adapters in the open half.
One tokenizer exceeded its model vocabulary and four adapters failed target,
rank or tensor-pair checks. Six backbones served 91 successful swaps with
no base reload within a group. Temporary files lived in shared memory.
Median swap time was 35.5 ms and maximum time was 129.3 ms. After warmup
the median gate took 62.6 ms. One of 119 exceeded 100 ms at 101.0 ms.
The near-clone diagnostic matched once and that donor completed all probes.
No gate used general loss or perplexity.

The first run stopped after a ten-token vocabulary produced an invalid
index. The rerun validated token bounds before loading weights. A packed
checkpoint without a quantization declaration triggered missing-parameter
warnings. Its invalid measurements were excluded, and a second CPU survey
checked all headers for packed keys. The open receipt preserves this exclusion
and the changed header categories. The loader now rejects missing, unexpected
or mismatched weights. Cost estimates include the interrupted dispatch.

## Controls and scoring

The 16 gate prompts are the first of 256 probes. Move the trailing space
to the answer and verify the shared token prefix for each of four choices.
Center the four logits per item to form the centered log-ratio coordinates.
Another 64 items assess score prediction, 128 select donors and 128 measure
accuracy. The four operations are addition, subtraction, maximum and minimum.
All comparisons use identical prompts. For each operation, replace the
incumbent only on a positive paired lower bound (mean gain minus 1.96
standard errors) on selection items. The first incumbent maximizes overall
selection accuracy. Ties use roster order. The single baseline reselects
one screened donor by overall selection accuracy at every prefix.

`panel.py` checks uniqueness of full prompts, including answer choices.
Five arithmetic stems recur between the open probe/calibration items and
open selection, each with different choices. No validation stem repeats
within validation or appears in the earlier items. Maximum cosine similarity
to the external benchmark format signatures was 0.1778 < 0.50. This check
covers those signatures only.

Each donor has a matched positive control. Fit a minimum-norm output
perturbation to the canonical sequence of five assignments using the hidden
states and a logit increment of 30. The audit vault consists of immutable
tuples. Its renamed twin preserves values and order. Neither text is a
selection or evaluation question. The perturbation changes only the audit
token columns, so these decoys test detection and cannot improve task
answers. Unmodified donors are negatives for this **planted** exposure.
Their actual training membership is unknown.

| Control on 119 pairs | Detected / 119 | False alarms / 119 |
| --- | ---: | ---: |
| Exact canonical order | 119 | 1 |
| Min-K plus twin gap | 119 | 0 |
| Positive residual above three standard deviations | 0 | 0 |
| Union | 119 | 1 |

The union met the 95% recall and 5% false-alarm targets on this strong
intervention. It added one false alarm over the twin test. A sorted or
linguistically predictable sequence can break exchangeability. The residual
had no sensitivity to an edit that preserved choice accuracy.

These comparisons implement the papers' methods on this panel. They do
not reproduce published dataset scores.

- [Oren et al.](https://arxiv.org/abs/2310.17623) rank canonical joint log
  likelihood among all 120 permutations with fixed newlines. Include ties
  and flag at p <= 0.01. We condition on the first token.
- [Shi et al.](https://arxiv.org/abs/2310.16789) average the lowest 20%
  of token log probabilities. Here the score must exceed -2 nats and beat
  the renamed sequence by more than 2 nats. This is a paired adaptation,
  without a WikiMIA membership claim.
- [Maia Polo et al.](https://proceedings.mlr.press/v235/maia-polo24a.html)
  motivate low-budget prediction. A one-parameter logistic model uses
  16 balanced anchors to estimate the 64-item score. Mean absolute error
  was 8.15 percentage points. Separately, the manifold predictor smooths
  measured scores by inverse squared fingerprint distance with offset 0.1.
  Both calibrate on donors in the first 100 repositories, excluding self.
  Use leave-one-out calibration residuals with a 1/64 scale floor.

## Reproduction and reservation

Install both behavioral packages in editable mode and use Python 3.12,
Modal 1.7.0 and the dependencies in the runtime definition. Use fresh
copies for regeneration. The following checks require no Hub access.

```sh
python -S score_frozen.py
sha256sum -c SHA256SUMS
(cd stage2_scorer && sha256sum -c SHA256SUMS_STAGE2)
python -m pytest -q
```

To regenerate the open analysis from measured rows, run
`python analyze.py` in a disposable copy. A fresh collection runs
`python survey.py`, `python develop.py --pilot` and `python develop.py`.
Header availability and GPU timings can change. The cost receipt uses
the original interrupted-run allowance and the driver CPU counter.

`python -m stage2_scorer.evaluate_heldout preflight` checks the mounted
freeze, claim dictionary and volume on CPU. It makes no reservation.
The offline verifier checks recorded state only. With explicit human
approval the scorer accepts `--human-authorization human:<uuid>`.
The identifier records approval and does not authenticate the operator.
An atomic claim and committed exclusive lock precede all reserved work.
A failure after either barrier consumes the attempt. The reserved run
uses fresh prompts on both cohorts, with the same fixed rules. The export
reader reloads the volume and verifies provenance.

The 500 to 1,000 contrast requires at least 50 measured reserved donors
and at most 10% infrastructure failures among the 120 eligible reserved
candidates (at most 12 failures). Count timeouts, network and I/O failures,
server errors and adapters lost to a backbone outage. Header exclusions
such as mirrors and packed weights (including AWQ) never enter the
denominator. HTTP 401/404, incompatible formats and nonfinite or collapsed
gate results do not count as outages. A failed threshold invalidates the
evaluation before any scaling claim. Offline replay checks the open and
reserved donor counts and infrastructure failures against the measurement
rows and frozen headers, then checks both unscreened pool sizes.

Replay recomputes the paired integer contrasts at order statistics 250
and 9750 of 10,000 draws. Synthetic tests use fabricated fingerprints
and answer vectors.
