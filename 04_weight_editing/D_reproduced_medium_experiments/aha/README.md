# AHA on merged language models

Can an edit that suppresses repetition help a merged model finish its answers?
[The AHA paper](../../A_related_works/2026_Khamis_AHA_Self_Supervised_Weight_Space_Programming.pdf) by
Khamis, Tutunov and Bou Ammar uses continuations of the same text to find
a direction associated with looping. A sparse linear program selects the
MLP units that trigger a correction. The reference implementation and
practice splits are pinned to [AHA at dea0e1a](https://github.com/Eppy-EpHard/AHA/tree/dea0e1afe31867c54bbd8f3de0c1a2919e90791a)
([MIT license](https://github.com/Eppy-EpHard/AHA/blob/dea0e1afe31867c54bbd8f3de0c1a2919e90791a/LICENSE)).

## What happened on one Qwen2.5 merge

We combined the 1.5B Coder and Math Instruct checkpoints using SLERP at
0.5. Of 512 math practice answers, 437 looped. AHA selected 300 prefixes.
Of 2,400 retries, 2,281 triggered the detector. **All 2,400 hit the
3,072-token limit**, including every comparison branch without a loop flag.
64 prefixes yielded both outcomes. AHA used 52 pairs to fit the direction
and reserved 12 for diagnostics. The layer search chose zero-based layers
10 and 14. The bfloat16 update changed 23,425 weights in 16 columns.

We scored the original and edited checkpoint on the same 64 writing prompts.
Both used greedy decoding, batches of eight, the checkpoint's 1.1 repetition
penalty, chat EOS 151645 and a 2,048-token budget.

| Outcome on generated token IDs | Original | Edited |
| --- | ---: | ---: |
| Sustained repetition | 59 | 55 |
| Sustained repetition ending in an exact short cycle | 47 | 38 |
| Stopped at chat EOS | 0 | 0 |
| Used the entire budget | 64 | 64 |

Nine prompts lost the loop flag and five gained it. Every answer still ran
to the limit. An exact cycle here repeats a block of at most 128 tokens
through the last 512 tokens. This extra diagnostic does not enter the edit.

This is an exploratory transfer test on one damaged merge. We selected it
after examining earlier generations. The writing prompts were separate from
fitting but were already familiar. The fresh baseline reproduced 4 of 64
archived responses byte for byte, so the paired comparison uses a new
baseline on the same runtime and hardware as the edit. We did not grade
answer quality or reproduce the paper's Qwen3.5 accuracy claims.

[Paired prompt measurements](observations/paired.csv) ·
[Checkpoint identities and run settings](observations/run.json) ·
[Original writing prompts](https://github.com/maximus-powers/muat/blob/e2e8e962e335fd24dbc9d9c11d3f1a7f7a79cf4b/04_weight_decoding/E_empirical_large_experiments/pareto_pilot_track_b_superposition_custom_blueprint_unmodified_harness/retention_bank.py)

## Run another edit

Use Linux with CUDA. From the MUAT root, set up the Qwen2.5 experiment
in a separate Python 3.12 environment.

```sh
study=04_weight_editing/D_reproduced_medium_experiments/aha
state="$PWD/.local_agent_state/aha"
uv venv --python 3.12 "$state/venv"
. "$state/venv/bin/activate"
uv pip install -e 04_weight_editing/weight-editing -r "$study/requirements.txt"
python "$study/prepare.py" "$state/upstream"
```

The setup script checks out the upstream source and checks the digests of
the [practice data](https://github.com/RikiyaT/lm_understand-logs/tree/4d09ba6d6a7e891dd8063974dfe81b3d78e3494f/exp8_math/practice)
from Takehi et al. Supply a local Qwen2.5 Instruct checkpoint in one
`model.safetensors` file, with its tokenizer and generation configuration.
To reconstruct the tested checkpoint, see the merge recipe below.

```sh
model="$state/merged"
python "$study/run.py" --checkout "$state/upstream" --model "$model" --run "$state/regular"
python "$study/run.py" --checkout "$state/upstream" --model "$model" --run "$state/earlier" --window-start --reuse-practice "$state/regular"
```

The second command is a proposed ablation that reuses the exact same unedited practice answers. Only the default rewind was
used for the reported weight edit. The detector indexes the **last** token
of a repeated 16-token window. AHA keeps `ids[:onset-8]`. Starting at
the first token of that window keeps `ids[:onset-15]`.

Each run requires its own new output directory. To run stages separately, pass
`--stage practice`, `--stage pairs`, `--stage fit` and `--stage score` in
order. The manifest binds model hashes, the rewind and package versions.
The input checkpoint stays unchanged. Allow tens of GB of scratch space.

1. Generate the 512 upstream practice answers with the paper's sampler and
   a 2,048-token cap for this smaller test.
2. Resample each prefix eight times with no presence penalty. Compare
   the upstream loop count against `weight_editing.aha`. See `retry-summary.json`.
3. Run the upstream direction, activation collection, layer search and
   patch writer. The adapter maps Qwen2.5's projection keys. The upstream
   20-pair minimum applies to each checkpoint separately.
4. Reconstruct both rank-one updates and compare them to the saved
   matrices before applying them in memory. Inspect `paired.csv` and
   the compressed token logs. Check stopping separately from loop flags.

The recorded GPU run split prefixes over four workers and batched the eight
seeds. The portable runner calls AHA's own sequential seed loop. GPU,
batching and library changes can alter individual generations.

## Rebuild the SLERP checkpoint

In a separate environment with MergeKit 0.1.5 and the Hugging Face CLI,
run these commands from the MUAT root. Compare the resulting weights with
the SHA-256 in the run record before treating the checkpoint as identical.

```sh
study="$PWD/04_weight_editing/D_reproduced_medium_experiments/aha"
state="$PWD/.local_agent_state/aha"
mkdir -p "$state"
(
  cd "$state"
  hf download Qwen/Qwen2.5-Coder-1.5B-Instruct --revision 2e1fd397ee46e1388853d2af2c993145b0f1098a --local-dir code-1.5B
  hf download Qwen/Qwen2.5-Math-1.5B-Instruct --revision aafeb0fc6f22cbf0eaeed126eff8be45b0360a35 --local-dir math-1.5B
  mergekit-yaml "$study/slerp.yaml" merged --cuda
  sha256sum merged/model.safetensors
)
```

## Run the authors' Qwen3.5 experiment

Use the upstream lockfile in its own environment. From the MUAT root,
run the preparation script above, then run the following commands. Remove
`--dry-run` from the final command to launch the benchmark. The upstream
setup downloads the original checkpoints. The released config evaluates
MATH-500. See the [authors' results and caveats](https://github.com/Eppy-EpHard/AHA/blob/dea0e1afe31867c54bbd8f3de0c1a2919e90791a/docs/RESULTS.md).

```sh
(
  cd .local_agent_state/aha/upstream
  uv sync --frozen
  bash scripts/setup.sh 0.8b
  uv run python scripts/run.py configs/qwen3.5-0.8b.json --dry-run
)
```
