# Atomic micro-experts and closed-form routing

Study 43 asks whether a sparse correction at one feed-forward block can transfer behavior from screened Qwen specialists to Qwen2.5-1.5B-Instruct. Each checkpoint loads through native Transformers and vLLM model classes. The release contains measurements and source code. Weights, text banks and generated programs remain on the study volume.

Read [the protocol](PROTOCOL.md) for data separation, exclusions, hypotheses, resource accounting and the independent audit requirement. The [open results](RESULTS.md) and [full comparison](comparison.md) concern development data only. The second confirmation run is sealed. The first stopped before commitment at the stock GSM8K alarm. The reserved panel contains 64 items each for MATH-500, GSM8K, ARC-Challenge and IFEval, 36 for HumanEval+ and 48 for MBPP+. The four non-code panels are disjoint from all earlier reserved prompts. The two scarce code panels are retained. The protocol describes the exposure history and retention screen.

## Replay

Run from this directory with Python 3.11 or later. Compare the two JSON digest values with their independently reviewed values before relying on an archive.

```sh
sha256sum dev_freeze_manifest.json scorer_binding.json
sha256sum --check SHA256SUMS
python -S score_frozen.py
```

The verifier needs neither a Git checkout nor installed packages. It checks the confirmation panel and its stock floors against the manifest. The study copy of `panels.json` is authoritative for confirmation. Leave the original development receipt on the volume unchanged. A later authorized export also requires its external commitment. The test-only synthetic mode rejects a production manifest.

## Reproduction

Use a separate Modal volume for a new run. Never overwrite the frozen study volume. Use the three workspace packages from the commit identified by `packages.json`. The Python sources have an aggregate SHA-256 equal to the checksum of that compact sorted mapping with a trailing newline. Keep the package names and relative paths from the repository root.

1. Use the recorded revisions in `sources.json`. Keep the historical `panels_v1.json` beside the scripts. Run `banks.py` and `panels.py` in that order with the volume mounted at `/cache`. The release URLs and compressed data unpacking rules are in `banks.py`. Rebuilding the banks requires Transformers 4.57.6, sentence-transformers 5.2.0, scikit-learn 1.7.2, PyArrow and the workspace packages. The optional source-discovery program resolves new revisions and must never replace the pinned roster during replay.
2. Stage the study modules and source pins under `stage1/` and copies of the workspace package directories under `stage1/packages/` on the new volume. Run `screen.py INDEX` for the receiver (0) and candidate donors (2 through 22) on isolated L4s, using only the input canaries. Run `extract.py INDEX` for the receiver and the donors accepted across all six suites. Use `dictionary.py paired` to align the observations.
3. For each width run `dictionary.py aligned WIDTH` and `dictionary.py raw WIDTH`. For the two controls run `dictionary.py static 256` and `controls.py merge` in a separate mergekit 0.1.4 environment with Transformers 4.57.6, PEFT 0.17.1 and torch 2.9.0. The stock inventory uses `controls.py stock`. Use `controls.py stock_32` for the runtime sensitivity check on the same files. For the comparison with equal active FFN width, run `matched.py capture INDEX` at indices 0, 2, 3, 4 and 6, then `matched.py fit BLOCK` at blocks 0 through 27, followed by `matched.py assemble`. For each family in `freeze.grid()`, pass its four underscore-separated fields as arguments to `compile_arms.py`. This gives three fixed checkpoints per family. Native loading and inventory hashing occur on export.
4. Use `modal_open.image_spec(wide=True)` for the 1,024-atom dictionaries and `stock_32`, and `modal_open.image_spec()` for all other open inference. Run `harness.py NAME` on each checkpoint, starting with stock. Use `code_scores.score` in a clean worker with networking disabled and no mounted volumes for each code suite. The scorer receives only the selected problems and model programs. Run `adaptive.py` with the four family fields to request a measurement or make a final choice. The functions in `modal_open.py` handle detached batches and continuation as new guards arrive. The command `python summarize.py` shows completed measurements. To repeat only GSM8K on a separate volume with the original Stage 1 inventory, inputs and packages, run `python open_gsm8k.py --volume NAME`. It uses L40S workers with read-only mounts and writes a new `stage1/v2/open/` tree without replacing existing files.
5. Run `verify_volume.py SHARD` on CPU for shards 0 through 15 to rehash every checkpoint independently of export. Run `python freeze.py` after all scores and audit records are present. The freeze builder checks all fixed runs and the final adaptive choices before writing manifests. Do not use a development run to provision an audit or start confirmation. Run `python modal_smoke.py` for a synthetic CPU exercise. It stages this checkout's scorer, custody code, fixture and workspace packages on an ephemeral input volume. A second ephemeral volume holds synthetic claims and exports. A third holds the synthetic audit. The test needs no production mount.

## Checks

```sh
pytest -q
mypy --strict .
ruff check .
ruff format --check .
```

Use both Ruff 0.14.9 and 0.17.7. With the pinned banks mounted at `/cache/stage1/data` and both pinned tokenizers available, the prompt test compares actual normalized text, token tuples, 50-character spans and syntax hashes. Without the banks, the offline tests check the bound screening receipt and thresholds. The upstream scoring libraries and GPU runtime are isolated from the small verification tests.
