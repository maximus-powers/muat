# Functional Text-to-LoRA training (0.3.0)

This protocol tests whether the generated adapters distinguish unseen task
families. The [previous experiment](README.md#functional-sft-medium-swap-020)
did not clear the development gate. The [0.3.0 development results](README.md#behavioral-probes-in-functional-sft-030)
cover five evaluated arms. The decision arm failed the assignment test,
and no downstream items were scored.

## What changes

Each optimizer step samples eight distinct training families uniformly from
145, then one task, description and answer example per family. Training uses
four descriptions per task. Development uses the first description only.
All six hypernetworks have 55,424,000 trainable parameters. The frozen backbone
uses rank 8, alpha 16 and standard LoRA scaling of 2 for training, development
and vLLM. AdamW uses a peak learning rate of 0.0001, weight decay of 0.001,
10% warmup and linear decay over 4,000 steps. Each answer has equal weight.

The active arm concatenates four suffix responses. Each response includes
normalized contrasts at layers −16, −8 and −1 and a 64-value distribution
summary. The last-layer ablation reads only the final hidden contrast for
each suffix from the same forwards. The passive arm substitutes neutral
suffixes at matched lengths. Each projection fits training rows only and
keeps unobserved axes at zero. GTE, shuffled GTE and the training mean
complete the trained roster. The seventh arm disables adapters.

The default regime is `descriptions_only`. To run `support_examples`, choose
a fresh run ID and append `--regime support_examples` to every SFT command.
All media receive the same clipped description, problem and answer. The
existing partition excludes shared stems and 13-grams across roles. The
active arms also compare answer log probabilities with a neutral description
and the same problem. The passive arm repeats the actual example at identical
lengths. Table 2 supplies descriptions only, so missing support features use
the training mean and contribute zero after centering. No benchmark answer
is used for conditioning.

## Run from the repository root

Use a fresh ID for each configuration. Complete bank preparation before
launching disjoint training workers. Every command uses the same split,
seed, regime and training settings.

```bash
runner=03_weight_decoding/D_reproduced_medium_experiments/text_to_lora/muat
runner=$runner/modal_runner.py
args=(--mode train-sft --run-id t2l_sft_v03_desc --approve-7b)
modal run "$runner" --mode preflight
modal run --detach "$runner" "${args[@]}" --arms none
```

After the bank commits, run the three workers in parallel. Reissue the same
command after a timeout. Each worker resumes its latest saved optimizer step
and skips completed arms whose hashes match.

```bash
for pair in gte,muat_probes muat_probes_lastlayer,passive_backbone shuffled,constant
do
  modal run --detach "$runner" "${args[@]}" --arms "$pair" &
done
wait
```

Once all six development records exist, finalize the gate and request full
scoring. Omit the evaluation flags and use `--stop-before-benchmarks` for a
development-only decision. The default `--arms all` runs the same stages
serially and also supports restart.

```bash
receipt=runs/t2l_official_openbookqa_10b67a8f/eval_published
suite=openbookqa,arc_easy,arc_challenge,boolq,piqa,hellaswag,winogrande,gsm8k
modal run --detach "$runner" "${args[@]}" --arms finalize --eval-benchmarks \
  --benchmarks "$suite" \
  --official-repro-receipt "$receipt/eval_published_summary.json"
```

The [family gate](muat/sft_gate.py) scores a 28 × 28 matrix over 18 unseen
families. The chosen arm (default `muat_probes`) must beat all three controls
on matched NLL, show positive specificity with one-sided p < 0.05 over 10,000
permutations, have mean cosine below 0.995 and minimum norm above 1e-6.

The volume root is `/vol/runs/<run_id>/sft/`. The bank's manifest records
the split and configuration digest, data and model revisions, lengths,
ranks and file hashes. Workers write `arms/<medium>/step_ckpt.pt` every
500 steps and at the last step, followed by `hypermod.pt` and `dev_eval.json`.
Finalization commits `sft_dev_gate_receipts.json` and `sft_summary.json`
before scoring. An exact released-checkpoint receipt verifies reproduction
independently of the benchmark subset. The OpenBookQA receipt covers only
that reproduction. A passing decision also permits subsequent scoring with
`--eval-arms gte,origin` or another comma-separated subset. Each completed
score is committed to `benchmarks/<medium>/<benchmark>.json`.

For 0.2.0 training use `--sft-version 0.2.0`. The original `resume-sft`
command still uses the original protocol.

## Inspect a saved conditioning bank

```bash
modal run "$runner" --mode diagnose-sft-bank --source-run-id t2l_sft_v03_desc
```

This CPU worker mounts the volume read-only and prints JSON. It checks each
step checkpoint against a fresh model on the meta device and replays the
training sampler, including example draws. A schedule hash describes the
replay. The saved Python RNG state provides a separate check at the last
checkpoint. On restart, the saved module indices determine head construction
and optimizer parameter order before any weights or optimizer slots load.

The packed file contains development bytes. Only training task keys are
indexed, and the worker checks for development score files by name only.
The four transforms use the same training descriptions. Each centroid fit
and ridge regression excludes the query family. The original bank projector
was fitted on all training rows. These comparisons are training diagnostics
and cannot open the development gate or authorize benchmark scoring.
