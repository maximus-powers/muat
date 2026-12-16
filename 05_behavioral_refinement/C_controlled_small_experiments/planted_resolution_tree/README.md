# Planted resolution tree

Can a decoder exploit the blocks it wrote, the probe errors those blocks left, or both? This controlled study separates that question from the existence of a good prefix expansion. It uses [behavioral-refinement](../../behavioral-refinement/) 0.1.1 at `dbd8fc8bdf4962d03a5e6887057f2ba44ebbcda5`. The [reading guide](../../A_related_works/README.md) explains the connection to greedy ridge approximation.

## Development freeze

The [manifest](results/dev_freeze_manifest.json) binds [settings](configs/study_config.json), package and runner sources, raw contiguous float32 SHA-256 digests, teacher identities, all candidate validation results and thirteen external checkpoints. Development generates test inputs only for identity, overlap and hash checks. It drops the tensor before training. Test teacher seeds are reserved without constructing those teachers. No test score is in this report.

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
