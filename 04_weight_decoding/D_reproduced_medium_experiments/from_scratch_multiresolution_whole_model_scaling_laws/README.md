# Can a fitted printer produce a usable language model from scratch?

**Stage 1 measurements are frozen. The promotion test failed. Stage 2 is closed.**

The full-probe circuit scored **151,163.49 perplexity** on 13,854 prose
tokens. Its matched blank scored 154,272.23. Neither stopped naturally
on any of 128 prompts. The same problem persisted across five probe
budgets, six depths and four corpus sizes. No new checkpoint recovered
the next token in any of 32 induction trials.

The print contains 23,481,408 parameters generated without copying a
base trunk or running an optimizer on the target language model.
It has 16 layers at width 64, one rotary head and a 16 by 16 product-key
array on alternate layers. A new blank matches this geometry. The
20 original controls used width 1,024. Their different capacity limits
direct comparisons.

The evidence does not establish fluent transfer, a predictive scaling law
or the Meta Universal Approximation Theorem. [Results](RESULTS.md) gives
counts, denominators, three descriptive scaling fits, the specialization
test and all similarity peaks. [Protocol](PROTOCOL.md) gives the exact
training targets, memory and split boundaries, and comparison limitations.

## Why confirmation is closed

- The full-probe aligned peak of **0.9999054995** exceeds the required
  strict bound of 0.9999. The maximizing pair consists of normalization
  gains. This can happen even on a blank model. The strict test still fails.
- The live configuration inventory covers all 158 measured Atlas models.
  Forty distinct tuples occur. No chosen circuit tuple occurs in that set.
  Complete tuples are absent from the other catalogue records.
- The 48 clean Fit operators have 20 components. Each component changed
  the printed weights when its addresses were removed. The retrieved
  models failed the package ancestry check. Four projected Fit teachers
  do not provide all 48 source models in the common tensor layout.
- The code and math targets come from a Fit component also represented
  in the bank. Their midpoint is a synthetic target. The two blind Mamba
  components are disjoint from Fit. They did not produce fluent Transformers.

## Replay

Python 3.11 or newer suffices for the first two commands. A plain copy
of this directory works offline. The tests also exercise a synthetic
one-use export. No production data is required.

```sh
python3 -S score_frozen.py --verify
python3 -S report.py | diff -u RESULTS.md -
pytest -q
mypy --strict .
ruff check .
ruff format --check .
```

[development.json.gz](development.json.gz) contains the original
calibration record and the new measurements, training traces,
case-level native scores, token witnesses, masks and audit results.
[scoreboard.json](scoreboard.json) contains the replayed values.
[SHA256SUMS](SHA256SUMS) binds the files in this directory.
[packages.json](packages.json) separately identifies the 115 source
files. The offline replay checks the archived manifest. The checkout
test also reads the actual package sources when present.

## Reproduce the development run

Use a fresh copy of the original development inputs. Preserve
`muat-study51-from-scratch-truth-test-vol` and its original
`evidence/` and `SHA256SUMS`. [volume.sha256](volume.sha256) identifies
that earlier calibration snapshot. [trained_volume.sha256](trained_volume.sha256)
identifies the additional file manifest under `frozen/` on the same volume.
Its paths are relative to the volume root. The source weights, native
output files and logs remain private. Only the study working volume is
writable. Mount the Atlas at `/atlas` and the hypernetwork source at
`/hyper` read-only. See [dispatch.py](dispatch.py) for image and volume
identities. Run the preparation and collection scripts with the working
volume at `/study`. GPU processes see it at `/out`.

1. Verify the original open selection and the original controls with
   the locked sources. Prepare the reference modules with `upstream.py`,
   headers with `inventory.py`, and Fit teachers with `anchors.py`
   and `charts.py`. The preparation used Transformers 4.55.2 for
   omitted configuration defaults. Expose the three local package
   source directories on the Python import path.
2. The dispatcher takes the checkout sandbox ID and a list of
   `task:name` arguments. Run `corpus:24` and `corpus:1000`, then
   `train:N` for each of 24, 1000, 10000 and 115060. The other two
   upstream learners come from the read-only source.
3. Run `generate:NAME` for each entry in [design.py](design.py), then
   `audit:NAME` and its listed measurement tasks. The audit is a CPU
   job. GPU functions use at most six containers per pool. Limit the
   aggregate active window to eight across launches. Retain all native
   output files, including failed-run logs. Only one successful log
   per task and arm is admissible. Run `python audit.py components`
   with the checked-out package to test actual target ancestry.
4. Run `freeze.py` with PyArrow, PyTorch and safetensors against the
   working volume. It rehashes checkpoints, reads the native question
   and score records, derives the reports and writes the checksums.
   Run the disconnected replay before review.

The original untrained path remains available via `prepare.py`,
`atlas.py`, `conditioning.py`, `installation.py`, `synthesis.py`,
`lexical.py` and `collect.py`. The final replay consumes the preserved
calibration measurements. No confirmation split has been opened.
