# Can behavioral supervision improve recurrent parameter generation?

Replacing noise prediction with behavioral loss made generation worse in this development pilot. On eight canonical validation tasks, the adapted RPG generator reached 1.015413 nats with noise MSE and 1.458488 with behavioral KL. The difference was positive on all eight tasks. Uniform probabilities scored 0.890918. Shuffling panel responses changed the two generated models' mean KL by less than 0.0002. A small training loss on noisy checkpoints gave little evidence that generation from pure noise used the requested behavior.

[Validation tables](results/validation.md) include all depths, swaps, row shuffles, costs and task differences. [The freeze](results/dev_freeze_manifest.json) retains per-draw and per-task results, screen outcomes, slot maps, pixel IDs, training traces and checkpoint digests. This is one development run on overlapping tasks. The held-out study remains sealed.

## What was reproduced

[Wang et al., NeurIPS 2025, Section 4 and Table 11](https://proceedings.neurips.cc/paper_files/paper/2025/file/85de6d4171114a24a083b5cdbc49091f-Paper-Conference.pdf) trained on 1,002 binary CIFAR-10 class masks. The [training program](https://github.com/NUS-HPC-AI-Lab/Recurrent-Parameter-Generation/blob/65da1ebb750456e10a2629a85d2de57ac567c5c1/workspace/condition/generalization.py) uses a Mamba generator and DDPM for ViT-Tiny. The ten illustrated unseen tasks span 96.7 to 98.9% original accuracy and 92.9 to 96.6% generated accuracy. We did not rerun that training campaign.

| Evidence | Task and model | Result |
|---|---|---|
| Published | Binary CIFAR-10 ViT-Tiny | 92.9 to 96.6% in Table 11 |
| Reproduced component checks | Native RPG LSTM path, aligned development MLPs | Exact padded round trips, maximum normalization difference 4.77e-7, zero loss and sampling differences |
| Adapted baseline | Ten-way CIFAR-100, LstmModel and ConditionalUNet, seeded DDIM | 1.015413 validation KL |
| Loss substitution | Same model and sampling, forward KL on recovered weights | 1.458488 validation KL |
| Hidden permutation refits | Noise MSE and behavioral KL | 1.019021 and 1.682811 |
| Deeper teachers | Frozen canonical models in the same order | 1.050076 and 1.490844 |

[Provenance](UPSTREAM_PROVENANCE.json) binds each Apache-2.0 source file to commit `65da1ebb750456e10a2629a85d2de57ac567c5c1`. The vendor directory is verbatim and excluded from local formatting and static checking. The adapter handles the eager import of the optional Mamba dependency with a fail-closed constructor when absent. Only the LSTM path executes. Before any meta-fit, the smoke check calls native BaseDataset preprocessing on 128 training checkpoints and tests the conditional and unconditional paths. It compares ModelDiffusion training and DDPM generation, and DiffusionLoss sampling with the explicit DDIM schedule, against the adapter with the same seed.

## Data boundary

The [earlier query study](../../C_controlled_small_experiments/query_pool_decoupling/) already evaluated this benchmark. Reusing its partition cannot supply a fresh independent benchmark. The pinned partition binds the previous official image hashes. Development only opens the CIFAR train archive, verifies 39,978 development hashes, reconstructs the 24 quarantined train duplicates from recorded hashes and checks the cached development state. The earlier stem and whitened 64-dimensional PCA used specialist fit rows from classes 0 through 59. We recompute the PCA and compare projected features before taking the exact cached query rows. The train archive contains sealed classes. Development filters their IDs before encoding, fitting, screening or predicting.

We preserve the first 128 training task maps in the expanded query study order and all eight validation maps. Each ten-way teacher uses the first 115 specialist fit examples per class, then faces 30 independent screen examples per class. The minimum is 55% accuracy and 1.9 nats of empirical top-slot unigram entropy. Abort on any failure. The common initialization uses seed 312. Siblings use seed 842 on identical tasks and rows. The 256 candidate probes, 4,096 fit items and 2,000 validation items are disjoint. Unlabeled probes and fit rows can include validation classes 60 through 79. Classes 80 through 99 and the official test file were excluded throughout.

Canonical teachers are 64 to 64 to 10 GELU networks with 4,810 parameters. For hidden permutations we reorder the first layer rows and biases and the second layer columns together. Maximum probe-logit drift across banks was 3.34e-6 and moment drift was 2.98e-8. The two diffusion fits are repeated on the permuted bank. Rows prefixed with `canonical_` apply the unchanged canonical fits to the same permuted subjects. The canonical choices and generator checkpoints were saved before training any 64 to 128 to 128 to 10 residual teachers. These deeper subjects supply only probe responses to generators. Same-layout weight supervision is N/A.

## Paired objective

Each linear weight or bias uses its mean and sample standard deviation averaged over the training bank, as in RPG. Layer-wise padding yields 76 tokens of width 64 and 54 masked entries per subject. Both arms have access to noised training checkpoints. Both use every token, independent uniform integer times 0 through 63, linearly spaced beta from 0.0001 to 0.12, and the same initialization, batches, Gaussian draws, 512 AdamW updates and clipping. Training uses `permutation_state=None` and sampling uses `False`. No teacher identifier or class code enters the condition.

With signal a and noise rate b from the upstream cumulative alpha schedule, training forms x_t = a x_0 + b epsilon after zeroing padding. Noise MSE omits padding. The alternative reconstructs (x_t - b epsilon_pred) / a, removes padding by slicing, inverts normalization and runs both layers via torch.func.functional_call. It minimizes teacher-to-receiver KL on 128 fit items per update, disjoint from probes. Neither arm sees a target checkpoint or fit responses at inference.

DDIM starts from independent standard normal tokens. The 16 upstream linear transitions start at index 61, move through 57 down to 1 and finish at 0 with eta zero. Each seed (171, 247) generates the entire ordered eight-task batch. We average metrics over draws, preserving task position across conditions. There is no sample selection.

## Information and cost

Tier A compresses 256 reads to z = X_P^T (softmax(Y_P) - 0.1) / 256. The ten columns sum to zero, leaving at most 64 times 9 = 576 independent coordinates in the 640 entries. Probability perturbations in the kernel of X_P^T that preserve simplex rows leave z unchanged. The tests construct such a pair. The two diffusion arms, trained OneShotParallelStreamDecoder and unchanged covariance initialization see only z. Both parallel controls use the earlier study's eight-block covariance initialization and fixed stream maps.

Tier B retains all 256 by 10 logits and the corresponding inputs. The single ridge solve fits a 64 by 10 linear head with penalty 2.56. Probe AdamW starts a fixed-seed GELU receiver and distills at learning rate 0.01 for 8, 32 or 128 steps. The package ClosedLoopRidgeResidualRefiner fits ten-rank blocks at depths 1, 2, 4, 8 and 16. Its optional dual correction starts with zero output via zero_init_residual_correction and trains through four prefixes on disjoint fit items. The numerical gate chooses a strict probe cross-entropy improvement or a zero step. Only that fixed-panel objective is gated. The plain path abstained on 104 of 128 steps by depth 16. Validation KL increased after depth two.

Construction times are single-run amortized milliseconds per task, excluding teacher reads and standalone scoring. Diffusion and probe optimization run on the L4. Stream controls run on one CPU thread. These timings include initialization and gate checks and are hardware dependent. FLOPs estimate dense products at two operations per multiply-add, including diffusion steps, solver gradients and approximate factorization and gate costs. They exclude elementwise operations, optimizer bookkeeping and data transfers. Counts distinguish enabled generator branches from allocated weights and exclude the unused permutation embedding and unused dual step output from active counts. Fixed covariance coefficients count as enabled even without training. The stream stores 4,810 + 1,281k receiver scalars. Random draws count stochastic generated receivers. AdamW uses a single fixed initialization. Times and update counts measure training compute. Only the diffusion pair shares a training schedule.

## Frozen decision and future scoring

The sole confirmatory contrast is canonical behavioral minus noise mean forward KL in nats over 10,000 official images, averaged over the fixed draws then the eight paired tasks. Negative favors behavioral loss. Report all eight differences and a descriptive percentile 95% interval from 10,000 paired task resamples using seed 181. Tasks share images and classes. Separately report accuracy, KL and agreement on each 1,000-image task and on the 2,000-ID unseen-class union, retaining per-task output coordinates. Apply the same screen and independently seeded siblings to the eight reserved task maps. No retuning or replacement of failed subjects is allowed.

For each subject and draw, use maximum softmax probability as the scalar profile across items. Center and scale each row separately by population SD. Flag and omit rows with SD at most 1e-8. Profile R squared is one minus the mean squared standardized difference. On sibling disagreements count following each teacher separately. Uniform ties use expected chance rates. The secondary validation minimum within each sweep selects depth two for both ridge paths and 128 AdamW steps, with ties going to the smaller budget. The scorer here verifies the freeze and computes the paired statistic only. It cannot open the official data or start Stage 2.

## Replay

Use an isolated development volume with the pinned query study artifacts and an empty output location under `/vol/refinement_state/recurrent_parameter_generation/`. Running development replaces its own output files. The package must be installed editable at 0.2.0 with PyTorch, torchvision, einops and NumPy. From this directory run

```sh
export PYTHONPATH="$PWD/..:$PWD/../../C_controlled_small_experiments"
export OMP_NUM_THREADS=1
python -m recurrent_parameter_generation.dev_freeze
python -m recurrent_parameter_generation.score_frozen
python -m recurrent_parameter_generation.report
ruff check .
ruff format --check .
mypy --strict .
pytest -q
sha256sum -c SHA256SUMS
```

Verify the archived checksums before replay. Timings change on rerun, so a new development run has its own digest.
