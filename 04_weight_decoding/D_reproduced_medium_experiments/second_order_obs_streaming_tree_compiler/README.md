# Second-order streaming edits

This study compares two frozen [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) checkpoints. The streaming edit updates two causal down-projections. Each of 256 SmolTalk exchanges contributes a mean feature vector and a mean residual toward the next-token readout. Each pass covers 56,211 response tokens. The second-order solver uses the fit covariance and an EOS penalty. This comparison cannot isolate the benefit of tree search.

## Open comparison

| Checkpoint | ARC-Challenge | ARC-Easy | ARC mean | Natural EOS | Repeated 4-grams | Response PPL | HumanEval+ | Retention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| stock | 37/144 | 118/288 | 33.33% | 85.94% | 26.31% | 2.52119 | 17/164 | Reference |
| stream | 39/144 | 119/288 | 34.20% | 85.94% | 26.35% | 2.52074 | 18/164 | Pass |

The edit gained two correct Challenge answers and one Easy answer. Both checkpoints ended 55 of 64 responses naturally. Repetition rose by 0.04 percentage points, within the 0.5-point allowance. The calibration perplexity ratio was 1.00004. These open differences do not establish a general advantage.

ARC uses zero-shot length-normalized accuracy from lm-eval 0.4.13. The mean weights the two tasks equally. The dialogue columns describe 64 open continuations, with a separate 64-example calibration panel. HumanEval+ uses EvalPlus 0.3.1 on the same 164 public tasks as before. It is an open diagnostic only.

[Measurements](results/development.json) | [Code evaluation](results/transfer.json) | [Compute](results/compute.json) | [Protocol](protocol.md)

## Stock preflight

The first evaluation stopped at stock preflight. Its 37.30% floor omitted a sampling margin. For scale, 37.5% on 144 items has a binomial standard error of 4.03 percentage points. The measured means were 41.32% open and 34.72% reserved across two tasks. No edited checkpoint was evaluated on the old reserved panel. The original claim, lock and stock logs remain read-only.

## Development and confirmation panels

We kept the same [18 checkpoint files](source.json) and the [measured open panel](measured_open.json). Against the original fitting, calibration, open and reserved panels, the open panel had no shared indices, exact matches, 8- or 13-word spans, tokenizer 8-grams, 50-character spans or matching syntax trees. Its maximum hashed lexical cosine was 0.499959, below 0.50. Its maximum MiniLM cosine was 0.855173, above the 0.85 confirmation limit. It also shares 331 items with an [earlier development run](earlier_open.json). These results are exploratory.

The [sealed confirmation panel](splits.json) excludes all six sets of prior exposures, including both development runs. It shares no indices or matches on any of the five text checks with those sets. Its maximum lexical cosine was 0.499894. With the pinned all-MiniLM-L6-v2 encoder, the maximum dense cosine was 0.838625 against prior benchmark and dialogue panels and 0.497715 against fitting and calibration. Both are below their respective limits of 0.85 and 0.50.

All 38 eligible Challenge questions and 160 eligible Easy questions enter confirmation, along with 64 dialogues. The small sample reduces power. One Challenge answer shifts the ARC mean by 1.32 percentage points. At the open stock mean of 33.33%, the conservative standard error is 7.6472 percentage points. The stock floor is 6.568164%, 3.5 standard errors below that mean. See the [protocol](protocol.md) for the sampling rule and limitations.

## Verification

From this directory, run `python -S score_frozen.py` and `sha256sum -c SHA256SUMS.txt`. The [manifest](results/dev_freeze_manifest.json) binds the measurements, [shared runtime](../../../03_behavioral_algebra/E_empirical_large_experiments/generalist_manifold_denoising_and_fusion/upstream) and package sources. The [binding](stage2_scorer/scorer_binding.json) identifies the single-use scorer. Historical validation records here describe earlier models and do not enter this freeze.

Run `pytest -q` for the offline checks. To include the full cross-version regression, set `MUAT_QUESTION_CACHE` to the directory of blinded inputs used by [the panel generator](panels.py). The full suite rebuilds the split without Git under two OpenBLAS settings. Populate the question and model caches first. The CPU replay used PyTorch 2.8.0, Transformers 4.57.3 and Datasets 4.4.1.

```sh
export MUAT_QUESTION_CACHE="$(mktemp -d)"
python - <<'PYTHON'
import os
from pathlib import Path
from stage2_cli import configure

configure()
import screen
from panels import MiniLM
from score_frozen import PRIOR, read

spec = read(PRIOR)
screen.AutoTokenizer.from_pretrained(spec["model"], revision=spec["revision"])
MiniLM()
screen.cache_questions(Path(os.environ["MUAT_QUESTION_CACHE"]))
PYTHON
pytest -q
```

With Python 3.13 and Modal access, `python stage1.py` repeats only the open measurements against read-only exports. Confirmation remains sealed. Scoring requires separate human approval. After authorized export, commit both `results/heldout_receipt.json` and `results/heldout_commitment.sha256`. Run `python -S score_frozen.py` for local replay or `python -S score_frozen.py --claim-commitment "$COMMITMENT"` with the independently recorded digest.
