# Collateral effects of multi-block editing

[Results and paired intervals](RESULTS.md) | [Frozen development record](frozen_track4b_manifest.json)
| [Pythia observations](pythia-70m.json) | [SmolLM2 observations](SmolLM2-135M.json)

This paired exploratory follow-up reuses the [0.4.0 panel](../multiblock_editing_and_merging/README.md).
Its previously reported outcomes motivated the interventions. It cannot
provide an independent confirmation. Each edit count uses a different
batch of subjects and there is one fit per batch. A change across sizes
can reflect subject mix.

## Findings at 32 edits

Combined reduced Pythia anchor PPL from 1,906.89 for Col 1 to 142.36
(Base 138.87). On SmolLM2 it fell from 510.66 to 55.50 (Base 55.19).
Strict LOEO rose from 27 to 29 on Pythia and 21 to 22 on SmolLM2.
Both paired intervals for this difference include zero. Paraphrase flips
fell from 9 to 8 of 64 on Pythia and rose from 2 to 12 on SmolLM2.
Only the latter interval excludes zero.

The cap-only arm had the most Pythia strict flips (30). On SmolLM2 the
context-only arm reached 23 strict flips and 14 paraphrases with PPL
55.54. The largest combined SmolLM2 step was 10.92% of the layer norm,
below the 25% cap. These results offer no evidence that both interventions
are necessary on that model.

The hybrid was closest to Base English PPL on both checkpoints, but
had higher mean domain loss than scalar shrinkage on both. At matched
norm, ridge improved mean domain loss on SmolLM2 and worsened it on
Pythia. The two synthetic completion tasks reuse templates across splits.
These results describe transfer on new IDs within those tasks.

## Design

We retained the two pinned base checkpoints, tokenizers, and all three
historical reference rows per size. Col 0 is the middle-layer edit and
Col 1 is the sequential edit. The new arms keep Col 1's ordered layers,
relative edit ridge and hard covariance cutoff. Pythia uses layers 3 and
5. SmolLM2 uses 22 through 29. Layer indices start at zero.

We generated 1,024 separate fit windows from four sentence frames, 16
occupations and 16 activities. These repetitive synthetic contexts have
limited coverage. We accumulated all 11,520 unpadded MLP input columns per
layer on each model. The mean uncentered second moment is C = XXᵀ / N.
No validation or evaluation text enters C. The fit corpus has no held-out
subject, association template or anchor text. Only the 12 development
associations, their two paraphrases each and the 32 development validation
texts enter edit selection. The evaluation batches contain 8, 16 and 32
other subjects, two other paraphrase templates and 64 common anchor texts.

| Keys and residual | Hard projector | Damped solve and weight cap |
| --- | --- | --- |
| Final prompt token and original target | Expanded all tokens | Tikhonov cap only |
| Subject token, averaged contexts and optimized residual | Prefix context only | Combined (primary) |

The expanded control applies the original sequential solve to the active
eigenspace of C. It changes both the fit corpus and the number of positions.
It cannot distinguish the effects of these two changes. Pythia's zero
cutoff protects the whole input space, leaving an exactly zero update.
The context factor bundles site choice, prefix averaging and residual
optimization. The damping factor bundles the soft metric and the cap.
The comparisons cannot identify the individual effects inside either bundle.

For context edits, tokenizer offsets locate the subject's final token.
Every target, including its leading space, must have a standalone single
token ID and append to the full prompt as that same ID without changing
any earlier ID. We check every prefix and both paraphrases. The empty
prefix and five fixed neutral prefixes enter the fit. Paraphrases never
do. At the first selected MLP output we add one vector per subject only
at its final token. We minimize mean target cross entropy across the six
prompt endings with 20 normalized gradient steps. The initial step is
15% of mean subject-site MLP output norm and decays linearly. Each item
retains its own best vector. Targets are computed once on Base. Each
loss, gradient normalization and iterate choice is independent across
items, so omitting an item also discards its entire target.

At each layer, K contains one live column per retained edit. The context
arms average subject keys across prefixes. With Q = (C / s + beta I)⁻¹
and s = tr(C) / input width, the damped proposal is

```text
Z = Q K
D = R (Kᵀ Z + ridge I)⁻¹ Zᵀ
```

The relative ridge multiplies mean development key energy in the
corresponding metric, using the same original prompt keys for both
context settings. We cap the Frobenius norm at rho times the layer
weight norm, cast the sum to the model dtype and check the realized
step. The residual loses (W_new - W_base) K. The live forward uses
W_new and the original bias on every token. Downstream hooks therefore
see the actual modified activations. The residual accounts for direct
additions and does not invert nonlinear propagation. A subject-site
addition in the final block alone cannot propagate to a later token.

## Selection and evaluation

The [grid](../../weight-editing/configs/collateral_hillclimb_v050.yaml)
crosses two damping values and three caps. The primary arm needs strict
development LOEO of at least 50% and pooled anchor PPL at most 120% of
Base. We maximize LOEO, then paraphrase flips, then minimize PPL. First
ties win. With no feasible candidate we choose lowest PPL among positive
LOEO candidates and record `no_feasible_candidate`. If none is positive
we report the lowest PPL diagnostic as `no_positive_loeo`. The cap-only
arm shares the selected settings. The runner seals both models' choices,
source hashes, grids and file identities before scoring either panel.

A flip needs a Base miss and a full-fit top-1 hit. Strict leave-one-edit-out
(LOEO) also requires an omission miss. We expand only retained items into
contexts and refit every layer from Base for each omission. A separate
scoring forward then queries all original prompts. We pool next-token
losses over tokens for PPL. The 2,000 paired bootstrap draws resample
edits, keeping each paraphrase pair together, and separately resample
anchor texts. Intervals condition on the fitted batch and omit
between-batch uncertainty. They are exploratory and unadjusted for
multiple contrasts.

## Merging

The pinned training procedure fits each last-layer specialist once on IDs
0 through 31. The freeze records tensor hashes for A, B and the two
training prompt key matrices in that order. Each arm has four candidates.
We minimize mean completion NLL per UTF-8 byte across JSON and unit
conversion on IDs 32 through 47. The hybrid pairs successive density and
strength values, so its search covers four of 16 possible pairs. IDs 48
through 63 and 48 English texts are for evaluation only.

TIES trims, elects by sign and divides agreeing coordinates by their
number of contributors. The hybrid retains these two contributions,
protects each with the other task's prompt matrix X, then sums. The
right multiplier is I - X (XᵀX + lambda tr(XᵀX) I / d)⁻¹ Xᵀ, with d
the Gram dimension (32). Ridge alone applies it to the raw deltas.
Scalar shrinkage rescales their sum to each protected sum's Frobenius
norm. We report its own selection and the exact norm control at the
ridge winner. Lower English PPL and smaller absolute distance from
Base answer different questions.

## Replay

Use a separate copy without the generated JSON files in this directory.
Keep the historical directory intact. From the repository root, use
Python 3.12 with the versions in the freeze. The runner uses four CPU
threads, validates the pinned Safetensors, tokenizer and model config,
and removes its temporary download directory in a finally block.

```sh
study=04_weight_editing/C_controlled_small_experiments/multiblock_collateral_hillclimb_v2
export PYTHONPATH="$PWD:$PWD/04_weight_editing/weight-editing/src"
export PYTHONDONTWRITEBYTECODE=1
python "$study/run_study.py"
python "$study/report.py"
(cd "$study" && shasum -a 256 -c frozen_track4b_manifest.sha256)
```
