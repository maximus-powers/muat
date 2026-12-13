# Yoneda behavioral atlas

This is an executable study protocol. No empirical results ship with it.
The candidate roster has 62 causal language model conditions, 45 vision
conditions, 23 text towers and six audio encoders. Conditions include repeated
checkpoints at different precisions. Count verified revisions separately.

## Execution

From the repository root on an authorized compute host, point the Modal CLI
at this directory's `modal_app.py`. Run the following modes in order, one
at a time against the same shared volume and billing registry.

| Mode | Purpose |
| --- | --- |
| `--mode preflight` | CPU lint, compilation and tests in the image |
| `--mode verify-roster` | Pin public native models and prepare selected media |
| `--mode micro-gate` | Check eight models on L40S |
| `--mode probe-shard --shard vision_embed_audio` | L4 |
| `--mode probe-shard --shard llm_a` | L40S |
| `--mode probe-shard --shard llm_b` | L40S |
| `--mode analyze-atlas` | CPU evaluation and reusable trunk export |

All GPU modes also require `--confirm-gpu-approved`. The shared project guard
reserves the decorated timeout plus 30 seconds before dispatch. It retains
failed reservations. Current caps can prevent a run. Never raise a cap as
part of dispatch. Recheck rates against https://modal.com/pricing before use.
At the configured rates an L40S for 1,200 seconds alone costs $0.6636.
The micro worker therefore has a 930-second timeout with a $0.590132 upper
estimate including CPU, memory and overhead. Analysis has 420 seconds for
$0.019782. These are compute reservations, excluding storage and egress.
Completion within these limits has not been benchmarked.

The micro gate checks finite values, Whisper frame counts and nonconstant
vocabularies, model sizes and behavioral features. Require absolute Pearson
correlation below 0.98 with vocabulary size for mean byte margin and entropy,
and positive leave-one-model-out partial R² using these two features.
Four observations provide a smoke test only. Stop on a failed gate.

## Data and checkpoints

`/vol_yoneda/atlas_v1/rosetta_meta.json` records revisions and selected rows.
Use only CIFAR-100 training images. Pair them with 64 en-US MINDS-14 training
clips and 32 training plus 32 validation clips from Speech Commands v0.02.
MINDS-14 contains banking inquiries. Speech Commands contains short words.
The deterministic pairing assigns spoken cues to image concepts. Audio
alignment under this pairing is exploratory. It cannot establish that the
audio encodes the depicted object. The Speech Commands Hub repository uses
a dataset script. Read its upstream archive as data, verify SHA-256, and
exclude all entries in the official test list. Audio sources are licensed
CC BY 4.0. Retain attribution and record resampling and clipping for reuse.

- https://huggingface.co/datasets/uoft-cs/cifar100
- https://huggingface.co/datasets/PolyAI/minds14
- https://huggingface.co/datasets/google/speech_commands
- https://github.com/pytorch/audio/blob/main/src/torchaudio/datasets/speechcommands.py

The manifest pins public model SHAs. Unavailable models and unsuccessful
extractions appear in `unavailable.json` and `skipped_models.json`. Weight
downloads use disposable scratch and a 23 GB weight-file admission limit.
Run shards serially. Reissue the same command after interruption. The
per-model JSON is written last and binds the model to its revision, code and
data digest. Analysis requires at least 120 complete conditions.

`models/<slug>.safetensors` contains raw pooled final representations,
tokens and the normalized 128-concept kernel. Causal models also save the
256-anchor kernel, per-option byte losses and separate panel outcomes.
`anchor_activations/<slug>.safetensors` exposes the reference models' first
128 pooled rows under `activations`. The full-data fit is saved separately in
`trunk/yoneda_trunk_v1.safetensors` after family-held-out scoring.

## Estimands and design

Hold out each native architecture group as a unit. Llama derivatives stay
together, including SmolLM2. Phi and OLMo share one group. Train all auxiliary
heads and fit the log-parameter control using training models only.
Regress training residuals on codes with fixed ridge regularization and add
the size prediction back. Pool held-out predictions to calculate Spearman
rho, R², partial R² (one minus residual SSE divided by size-only SSE) and the
change in rho. Undefined metrics are null. The synthetic capability panel
measures a narrow set of templated tasks. The labels describe repository
conditions and provide no causal attribution of training history.

For each fold, concatenate the training models' 64-dimensional responses
for each anchor. Standardize every column over all 256 anchors using
population SD floored at 1e-8. Use Euclidean distances in this fixed space.
Freeze every nested design before scoring. Cross ten random orders,
stratification and pivoted regularized Gram selection with six panel sizes
and three independently trained channel modes. Recompute each active Gram
and spectrum. The full-data fit never contributes evaluation features.

`predictions.json` includes the per-seed results. Each all-size entry's
`panel_coverage_by_fold` gives selected IDs, cross-split CKA, mean target
byte margin and held-out metrics. The panel coverage diagnostic
`max_concept_to_panel_distance` is the maximum over omitted anchors of
their distance to the nearest selected anchor, or zero for the full set.
Curve points average this radius across folds before aggregating seeds.
Random-design error bars are sample SD across the ten seeds.

Report BF16 specialization in the 7B–9B tier, cross-family distilled twin
rank, NF4 detection and paired NF4 minus BF16 accuracy change. For each
modality pair compare mean normalized kernels using 10,000 shared row and
column permutations of one modality. The six p-values are unadjusted.
`yoneda_atlas_summary.json` contains PCA points, embeddings, diagnostic
losses, summary metrics and curves for the staged Space.
