# Offline experiment replay

From the repository root, with Python, NumPy, SciPy and CPU PyTorch available, run

```sh
python -m tooling.prescale_readiness replay --verify
```

Use `--repo-root PATH` for another plain source tree, `--json-out FILE` to
save the JSON printed to stdout, and `--require-fidelity-benchmark` to make
the optional fidelity report mandatory. The [saved report](offline_replay_summary.json)
uses repository-relative names. The command needs no Git metadata, network,
weights or private run directory. It checks input digests and study results
on each run. With `--verify` it also checks the saved report, with absolute
tolerance 1e-10 on floating-point results and exact digest agreement.

## Historical study paths

Use `legacy-layout` for studies that resolve paths relative to their original
files. It restores the separate decoding, editing and refinement packages,
their studies and the five experiment links. Changed package files come from
[fixtures](fixtures/) at revision `8e9b67fe7241`. The builder and mount check
work offline from a plain archive. Use `--repo-root PATH` to select the source.

```sh
python -m tooling.prescale_readiness legacy-layout --check-mounts
python -m tooling.prescale_readiness legacy-layout --output-dir /tmp/muat-history
python -m tooling.prescale_readiness legacy-layout -- python -m pytest -q \
  03_weight_decoding/C_controlled_small_experiments/transformer_lora_hillclimb_v2 \
  04_weight_editing/C_controlled_small_experiments/relation_frame_paraphrase_v4
```

The mount check records local sources and remote destinations in JSON using
a stand-in for Modal. A missing or empty input fails the check before any
command runs. No image is built and no job is submitted.

Use an empty output directory outside the source tree. Without one, the
workspace is temporary. Treat staged files as read-only. Editing a hardlink
in place changes the source. Files are copied when linking is unavailable.

A command after `--` or `--run` runs in the workspace with the four package
source directories and workspace root first on `PYTHONPATH`. The launcher
returns its exit code. For tests that read Git history, including the
relation-frame suite above, launch from a checkout containing the original
commits. The launcher uses a private index and reads local Git objects.

## Behavioral refinement

Replay checks the six studies in behavioral algebra and weight decoding, their checksum
lists, pinned source trees, freeze digests and start receipts. It recomputes
the teacher interaction and sign swaps, task means and disjoint-pool contrast,
specialist regrets and paired depth contrasts. The bootstrap uses the original
CPU generators. Replay reads saved observations without loading weights or
dispatching scoring. See the [study tables](../../04_weight_decoding/README.md).

## Behavioral fingerprinting

On Linux x86-64, replay uses scalar logarithms and exponentials in the
isolated historical modules to avoid differences in vector math. Six derived
designs have separate exact SHA-256 values paired with their original hashes
in the verifier. This accounts for platform rounding in log and Gram features.
The four Gram-based designs also have pins for the 256-column OpenBLAS reduction.
All source, input archive, prediction and metric checks still apply.


The [fixtures](../../02_behavioral_fingerprinting/E_empirical_large_experiments/fixtures/)
contain observations from 200 models. The saturation study used 16 families
and a seeded subset of 120 of the 142 declared parents. The report reproduces
both published grids and adds the 142-parent curve under `all_parents`.
The latter is a descriptive calculation outside the frozen comparison.

The development replay repeats nested leave-one-family-out selection on
12 families for accuracy, relative domain NLL and item contrasts. The joint
study scores frozen readouts on four reserved families. The open-text bank
has seven math buckets and one programming bucket. Each contributes 12
observation passages and four evaluation items. Eligibility leaves 149 and
92 development rows, then 35 and 19 reserved rows, respectively.

The relative study reuses those reserved outcomes. It is exploratory.
Pooled R² uses the development mean as its reference. Within-row R² centers
both profiles, divides squared error by the centered target energy for that
model, and averages model scores equally. Standardized R² also divides each
centered profile by its own population standard deviation. It equals twice
the mean centered cosine minus one on the same directional rows.

We treat population standard deviations at or below `std_tol` (default
1e-12) as constant. We exclude constant targets from all within-row
averages. For the remaining `valid_target_rows`, a constant prediction has
zero centered profile and contributes 0 to within-row centered R².
Only pairs with both profiles varying count toward `directional_valid_rows`
for cosine and standardized R². Each metric returns `None` (JSON `null`)
when its eligible count is zero. Pooled R² against the development mean
still uses all rows.

## Weight decoding

The bakeoff verifies frozen scores and 106 recorded tensor comparisons per
device. It repeats the assignment and sign tests. The follow-up reconstructs
320 rows across eight methods and five layouts, averages layouts by task and
tests all 40,320 assignments. LoRA v2 through v5 aggregate two seeds per
unit before averaging units. Exact counts use the example denominators.
Gate 1 uses the saved pairwise distances on 16 training adapters.

## Weight editing and scorecards

Versions 0.4.0 through 0.6.0 reconstruct strict leave-one-edit-out flags
from Base misses, edited hits and omission outcomes. Anchor perplexity
uses total NLL divided by total tokens before exponentiation. The replay
repeats the original paired bootstrap and the exact McNemar tests where
paired hits were recorded. It reconstructs both scorecards from their inputs
and checks the optional fidelity report when present.

## A2 single-pass fidelity

When the [fidelity summary](consistent_fidelity_summary.json) is present,
`replay --verify` checks its SHA-256 digest and aggregate invariants,
including teacher gates, subject means, swap counts and edit outcomes.
The 95% sequence-bootstrap intervals are recorded intervals from the
benchmark run. The aggregate JSON lacks the sequence data needed to
recompute them offline. The benchmark reads its earlier length audit from
a separate [hash-pinned pilot](consistent_fidelity_length_pilot.json).

These checks replay evaluation and statistics. They do not retrain models,
repeat model forward passes or establish a general approximation theorem.
