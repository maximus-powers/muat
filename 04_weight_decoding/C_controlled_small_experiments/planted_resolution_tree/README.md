# Planted resolution tree

Can a decoder exploit the blocks it wrote, the probe errors those blocks left, or both? This controlled study separates that question from the existence of a good prefix expansion. It uses [behavioral-refinement](../../behavioral-refinement/) 0.1.1 at `dbd8fc8bdf4962d03a5e6887057f2ba44ebbcda5`. The [reading guide](../../A_related_works/README.md) explains the connection to greedy ridge approximation.

## Held-out conditioning

Across 32 teachers and 2,048 test queries, the strict factorial interaction was **-0.003334 MSE** (paired teacher bootstrap 95% CI **[-0.005840, -0.001019]**). For each teacher we took dual_state - weight_only - residual_only + open_loop and averaged k = 1, 2, 4, 8 before the 4,096 resamples. The four arms use `depth_indexed` and `use_anchor_context=False`. The negative interaction indicates a larger loss reduction from adding weight history when residuals were available. The interval conditions on one training run and the selected rates. Enabled capacities differ, so it cannot isolate information from capacity. The [start receipt](results/unseal_start_receipt.json) binds the [held-out summary](results/heldout_summary.json) to the [development freeze](results/dev_freeze_manifest.json).

The development table reports enabled (`active_parameter_count`) parameters. Each decoder has 75,857 allocated (`allocated_parameter_count`). The four factorial arms enable 39,569, 45,041, 66,497 and 71,969 respectively. Evidence for training with `rematerialized_refiner_anytime_loss` and checkpointing here covers the planted refiners and package parity tests. The query study traces an explicit rollout and the specialist generator disables checkpointing.

| MSE | 1 | 2 | 4 | 8 |
| --- | --- | --- | --- | --- |
| open_loop | 0.063510 | 0.051160 | 0.049537 | 0.048767 |
| weight_only | 0.062202 | 0.050395 | 0.049443 | 0.048303 |
| residual_only | 0.065417 | 0.051854 | 0.049307 | 0.051135 |
| dual_state | 0.063371 | 0.047342 | 0.045607 | 0.045427 |
| dual_state_with_anchors | 0.054537 | 0.044760 | 0.042928 | 0.043272 |
| one_shot_parallel | 0.065866 | 0.054871 | 0.050421 | 0.052350 |
| position_free_unscaled | 0.071662 | 0.053579 | 0.050709 | 0.051806 |
| weight_tied_norm_scaled | 0.065375 | 0.066182 | 0.065570 | 0.066432 |
| zero_prediction | 0.199789 | 0.199789 | 0.199789 | 0.199789 |
| shuffled_probe_readings | 0.167974 | 0.159288 | 0.154080 | 0.154316 |
| competent_sibling_swap | 0.085184 | 0.073791 | 0.073689 | 0.074090 |
| interaction | -0.000738 | -0.003747 | -0.003606 | -0.005245 |

### Zero-shot depth extrapolation

These longer prefixes received no fit or selection weight. Dual-state error rose beyond depth eight.

| MSE | 12 | 16 | 24 |
| --- | --- | --- | --- |
| open_loop | 0.056513 | 0.062371 | 0.065592 |
| weight_only | 0.050174 | 0.051647 | 0.052451 |
| residual_only | 0.050777 | 0.051493 | 0.052996 |
| dual_state | 0.046827 | 0.049988 | 0.050272 |
| dual_state_with_anchors | 0.043748 | 0.045509 | 0.048491 |
| one_shot_parallel | 0.053134 | 0.055587 | 0.057430 |
| position_free_unscaled | 0.052736 | 0.053384 | 0.054035 |
| weight_tied_norm_scaled | 0.066782 | 0.066905 | 0.066968 |
| zero_prediction | 0.199789 | 0.199789 | 0.199789 |
| shuffled_probe_readings | 0.153257 | 0.153152 | 0.156527 |
| competent_sibling_swap | 0.076707 | 0.080987 | 0.081549 |
| interaction | 0.002388 | 0.009219 | 0.010417 |

### Separate balanced sign witness

The exogenous +1 and -1 first weights are equally likely. In the scalar example a blind completion has mean loss 1 + c², at least 1, while c = sign gives zero. This is a constructed ambiguity, separate from the teacher factorial. In the constrained neural completion the probe, residual and anchor differences were zero. The blind floor was 0.186220 MSE. Swapping only the weights shown to the decoder while holding the executed block fixed flipped the write in both weight-aware arms and neither blind arm.

| Arm | Plus | Minus | Balanced | Weight swap |
| --- | --- | --- | --- | --- |
| dual_state | 9.828896e-09 | 5.102795e-10 | 5.169588e-09 | 0.7447765 |
| open_loop | 0.1862424 | 0.1861984 | 0.1862204 | 0.1862204 |
| residual_only | 0.1861912 | 0.1862496 | 0.1862204 | 0.1862204 |
| weight_only | 1.973541e-09 | 1.460854e-09 | 1.717198e-09 | 0.7448102 |

### Exploratory search and compression

A greedy depth of B * K matches **projection FLOPs only for beam_keep = 1**. It does not match atom updates or elapsed time in general. K = 8. Counts are per teacher. Seconds and final MSEs are teacher means. The gap subtracts probe loss from held-out loss. The JSON retains every trajectory.

| B | Keep | Run | forward_blocks | projection_flops | atom_updates | seconds | Probe | Held out | Gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | beam | 8 | 524288 | 8 | 0.010518 | 0.056222 | 0.045427 | -0.010796 |
| 1 | 1 | B * K greedy | 8 | 524288 | 8 | 0.010406 | 0.056222 | 0.045427 | -0.010796 |
| 1 | 1 | K greedy | 8 | 524288 | 8 | 0.010381 | 0.056222 | 0.045427 | -0.010796 |
| 4 | 1 | beam | 32 | 2097152 | 8 | 0.012197 | 0.053429 | 0.043529 | -0.009901 |
| 4 | 1 | B * K greedy | 32 | 2097152 | 32 | 0.040887 | 0.061796 | 0.051029 | -0.010767 |
| 4 | 1 | K greedy | 8 | 524288 | 8 | 0.010310 | 0.056222 | 0.045427 | -0.010796 |
| 4 | 2 | beam | 60 | 3932160 | 16 | 0.018220 | 0.051225 | 0.042509 | -0.008715 |
| 4 | 4 | beam | 116 | 7602176 | 32 | 0.030990 | 0.050119 | 0.041985 | -0.008133 |
| 16 | 1 | beam | 128 | 8388608 | 8 | 0.017242 | 0.048154 | 0.040337 | -0.007817 |
| 16 | 1 | B * K greedy | 128 | 8388608 | 128 | 0.163632 | 0.083977 | 0.070332 | -0.013645 |
| 16 | 1 | K greedy | 8 | 524288 | 8 | 0.010360 | 0.056222 | 0.045427 | -0.010796 |
| 16 | 2 | beam | 240 | 15728640 | 16 | 0.027251 | 0.046548 | 0.039665 | -0.006883 |
| 16 | 4 | beam | 464 | 30408704 | 32 | 0.049115 | 0.044838 | 0.038839 | -0.005999 |

The 16 deep MLPs reached pooled fidelity 0.552318 at validation-selected depth three. No prefix reached 0.98. Peak test fidelity was 0.554950 at depth four, a descriptive comparison only.

## Development freeze

The [manifest](results/dev_freeze_manifest.json) binds [settings](configs/study_config.json), package and runner sources, raw contiguous float32 SHA-256 digests, teacher identities, all candidate validation results and thirteen external checkpoints. Development generates test inputs only for identity, overlap and hash checks. It drops the tensor before training. Test teacher seeds are reserved without constructing those teachers. The development manifest contains no test scores.

A fixed encoder embeds 16 inputs in 32 coordinates. Four output coordinates receive rank-four residual updates. For levels indexed from zero, read slopes grow as `0.45 * 1.45^k` and gates decay as `0.55 * 0.52^k`. Each teacher perturbs the coarse axes and supplies independent signed details. On 512 independent screening rows, the task is to recover the shared unperturbed coarse response. Skill is one minus MSE divided by the smaller zero or constant-mean MSE. The run stops if any teacher falls below 0.35. All 128 training and 32 validation teachers passed, with minima 0.519 and 0.556. Mean planted prefix MSE decreased through depth eight.

The same seeded epoch pairs each training teacher once with 32 rows, covering all 4,096 fit rows. The only conditioning inputs come from 128 probes, with the last coordinate fixed at zero. The refiner checkpoints the fit state, probe state and weight summary. The parallel decoder checkpoints the same eight prefix losses on prebuilt blocks. Each arm receives 128 Adam steps per rate with identical draws. We select by mean teacher MSE on 1,024 validation rows over depths 1, 2, 4 and 8. All eight arms selected 0.001. Each allocates 75,857 parameters. Enabled branches have different active counts.

| Decoder | Active | Rate 0.001 | Rate 0.003 |
| --- | ---: | ---: | ---: |
| Open loop | 39,569 | 0.058330 | 0.337959 |
| Weight only | 45,041 | 0.056817 | 0.113122 |
| Residual only | 66,497 | 0.056795 | 0.115200 |
| Dual state | 71,969 | 0.054304 | 0.079767 |
| Dual state with anchors | 75,857 | 0.050527 | 0.145541 |
| One shot parallel | 75,857 | 0.060830 | 0.139741 |
| Position free, unscaled | 71,969 | 0.061149 | 0.114120 |
| Weight tied, norm scaled | 71,969 | 0.068927 | 0.103421 |

## Conditioning and controls

Only the first four rows form the factorial. All four use step positions without anchors or norm scaling. The primary contrast is dual minus weight only minus residual only plus open loop, averaged over the four selection depths. Validation yielded -0.000977 with a paired teacher bootstrap 95% interval of [-0.002467, 0.000518]. It does not resolve an interaction. We use 4,096 common resamples of teacher indices and percentile endpoints. These intervals condition on one training seed and the selected rates. Validation estimates are subject to selection bias.

| Validation MSE | 1 | 2 | 4 | 8 | 12 | 16 | 24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Open loop | .067309 | .056645 | .055012 | .054357 | .062274 | .068111 | .071314 |
| Weight only | .066260 | .054645 | .053701 | .052663 | .054671 | .056570 | .058033 |
| Residual only | .067902 | .054477 | .052138 | .052662 | .053423 | .055195 | .055504 |
| Dual state | .067540 | .050939 | .049494 | .049245 | .051130 | .054709 | .054782 |
| Dual state with anchors | .059202 | .048921 | .046816 | .047171 | .047895 | .049963 | .053469 |
| One shot parallel | .071575 | .060384 | .054915 | .056448 | .057411 | .059766 | .061119 |
| Zero | .209207 | .209207 | .209207 | .209207 | .209207 | .209207 | .209207 |
| Shuffled readings | .177713 | .169446 | .164828 | .164590 | .164506 | .165035 | .168329 |
| Sibling swap | .086194 | .072879 | .072672 | .072977 | .076060 | .080459 | .080882 |
| Position free, unscaled | .076561 | .057432 | .054611 | .055993 | .057214 | .058016 | .058939 |
| Weight tied, norm scaled | .068570 | .069187 | .068571 | .069380 | .069790 | .070013 | .070090 |

Depths above eight extrapolate without fitting. Extending the parallel position grid rescales its last interaction column to retain the trained step divisor of eight. Shuffling permutes responses across fixed probes. Swapping feeds the dual decoder the preceding competent teacher's fingerprint in cyclic order. At depth eight the swapped output was closer to the donor by 0.023732 MSE. Adjacent pairs share donors, so these intervals are descriptive.

## Sign ambiguity

[WeightConditioning.lean](../../B_theory/BehavioralRefinement/WeightConditioning.lean) fixes the first weight to a sign s and the target here to one. Both first readings vanish. A blind completion c has squared losses (1 - sc)^2, mean 1 + c^2 and worst case (1 + |c|)^2. Zero attains both minima of one. Choosing c = s recovers the target exactly.

Changing which variable is fixed changes the bound. For balanced v and free w, (w^2 - 1 + vw)^2 averages to (w^2 - 1/2)^2 + 3/4. The minimum mean is 3/4. The minimax value remains one because |w^2 - 1| + |w| is at least one with equality at zero. The conditioned root w = v (sqrt(5) - 1) / 2 has zero loss and satisfies w = (1 - w^2) / v.

The neural witness restricts the completion family to isolate this obstruction. Four fixed reads use the last input, which vanishes on probes. Only the first block's writes change sign. Its signed feature appears in the first output off panel. On the probes both signs give identical hidden states, equal zero residuals and the same nonzero target from a shared bias. Every update trains on both signs with the same fit rows. The refiner sees the emitted weights only through its atom summary.

The second block reads the signed feature and rotates a unit write between a visible output and an unused coordinate. Its angle comes from one decoder output. This fixes the state norm across angles. For unsigned activation a including output normalization, the second output is s a sin(angle), with target a sin(0.8). Averaging squared error over signs and four outputs gives a blind floor of mean(a^2) sin(0.8)^2 / 4. This bound applies to the constrained receiver. An unrestricted completion can use other input coordinates.

| Validation arm | Plus MSE | Minus MSE | Mean MSE | Swapped mean MSE |
| --- | ---: | ---: | ---: | ---: |
| Open loop | .189432 | .189387 | .189409 | .189409 |
| Weight only | 2.01e-9 | 1.49e-9 | 1.75e-9 | .757564 |
| Residual only | .189380 | .189439 | .189409 | .189409 |
| Dual state | 1.00e-8 | 5.19e-10 | 5.26e-9 | .757530 |

The blind floor was 0.189409. Keeping the executed first block fixed and feeding the opposite block to the atom encoder reversed the visible write only in the two weight-aware arms. The two signs form one constructed example, so a teacher bootstrap would be inappropriate here.

## Exploratory probes

The last two rows of the prefix table compare removing positions alone and then adding residual normalization to the same dual decoder design. Both increased validation error at depth eight.

Sixteen independent width-64 residual MLPs each have 16 linear layers and 58,624 parameters. They fit 512 fit rows with noisy minibatch SGD. Recompilation uses their probe responses and the frozen dual decoder. Pooled fidelity is one minus relative squared error. **No prefix reached 0.98.** The highest validation fidelity was 0.520288 at depth three, which fixes the fallback depth for scoring. Maximum empirical output change per unit input change was 0.691043. Increases in MSE against clean subjects were -2.46e-7 and 4.53e-5 at radii 0.01 and 0.1. The scorer reports the descriptive test crossing separately.

| Collateral weight | Damping | Width four, keep one, final validation MSE |
| ---: | ---: | ---: |
| 0 | 0 | .047813 |
| 0 | 0.1 | .047811 |
| 0.5 | 0 | .047407 |
| 0.5 | 0.1 | .047511 |

Search freezes collateral weight 0.5 and damping zero. At widths 1, 4 and 16 the scorer compares depth eight with same-depth greedy and greedy at eight times the width. The matched budget counts low-rank projection operations only. Search time, actual forward blocks and atom updates are separate measurements. Retaining two or four paths at widths 4 and 16 has its own measured cost. Each trajectory records probe and evaluation losses and their differences.

## Verification and replay

From this directory, with the editable package installed, run

```sh
ruff check .
ruff format --check .
mypy --strict .
pytest -q
sha256sum -c SHA256SUMS
(cd results && sha256sum -c dev_freeze_manifest.sha256)
```

The development command is `python dev_freeze.py` in a fresh study copy with empty results and a fresh volume mounted at `/vol/refinement_state/planted_resolution_tree/`. Preserve the original volume and receipts. The CPU run used three single-threaded training workers in the L4 sandbox. A new freeze refuses to overwrite the manifest.

Scoring is a separate, one-time operation after review. It requires the independently recorded manifest digest via `--unseal-sha256`, the exact source and runtime bindings and all external checkpoints. The scorer writes an exclusive start receipt before constructing test teachers or predicting on test rows. A prior receipt or summary blocks another attempt. Keep the results directory durable across invocations.
