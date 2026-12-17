# Does causal backfitting preserve answers and stopping behavior at 1.7B?

All twelve arms missed all 16 selection answers. The fused edit changed none
of the base choices. Its forced four-gram repetition rose 0.69 percentage
points and its natural-stop repetition rose 4.37 points. It therefore missed
both the accuracy and natural-stop objectives in development. The four
paired lower counts were zero. Stage 2 is sealed.

The [earlier expansion experiment](../trust_region_repacking_and_superposition_net2wider_1b_3b/README.md)
saw higher accuracy alongside increased repetition. We combine its channel
splitting idea with [curvature compensation](../../D_reproduced_medium_experiments/second_order_obs_streaming_tree_compiler/README.md)
and [wire-conditioned search](../../D_reproduced_medium_experiments/wire_conditioned_equivariant_search_decoder/README.md).
This last-digit probe changes the task, teachers and optimizer. It cannot
reproduce the earlier accuracy estimate or establish a general tradeoff.

## Open measurements

Each repetition column is a change from Base in percentage points on four
prefixes. Perplexity ratios use six calibration sentences. See the
[raw tokens and choices](results/validation.json), [paired summary](results/summary.json)
and [independent reload](results/readback.json).

| Arm | Correct | Forced 256 | Natural | PPL ratio |
| --- | ---: | ---: | ---: | ---: |
| Base | 0/16 | 0.00 | 0.00 | 1.00000 |
| Last two blocks | 0/16 | -3.66 | +3.33 | 1.00282 |
| Cold unregularized split | 0/16 | -16.70 | +0.61 | 87.15529 |
| Global convex average | 0/16 | -1.68 | +4.37 | 0.99950 |
| Twelve high-leverage blocks | 0/16 | +0.99 | +3.33 | 0.99159 |
| Parallel S0 | 0/16 | +0.59 | +0.61 | 0.99234 |
| One S1 sweep | 0/16 | +0.79 | +0.61 | 1.00361 |
| Greedy S2 | 0/16 | -3.06 | +2.89 | 0.99990 |
| Four S1 sweeps | 0/16 | +0.30 | +0.61 | 0.99715 |
| Fused, best of four | 0/16 | +0.69 | +4.37 | 0.99924 |
| Mamba functional target | 0/16 | +1.09 | +0.61 | 0.99395 |
| Mamba terminal alignment | 0/16 | +4.45 | +0.61 | 1.00007 |

Base and fused predicted 1 seven times, 4 six times and 5 three times.
Both clusters chose Qwen Math. These data cannot isolate a benefit of
switching experts. The raw equation can elicit the first digit of the
whole result. The grader requires its last digit at the first token.
The cold control illustrates why a repetition decrease alone is insufficient.

## From observed answers to a weight update

The [configuration](../../weight-decoding/configs/fused_gauss_seidel_obs_compiler.json)
pins all four offline snapshots. The receiver is SmolLM2-1.7B-Instruct.
The two frozen Qwen 1.5B donors see no training folds. Cluster raw prompt
trigrams into two cells. Within each cell rank donors by mean correct-digit
log probability across three folds minus 1.96 standard errors. Gather the
winning ten logits without interpolation. The global control averages the
two vectors with equal weights. The Mamba-1.4B comparison uses the joint
score of a digit and period versus a FuseLLM-style alignment restricted to
the common terminal digit alphabet. The comparison covers only the terminal alignment component.

Subtract the receiver's digit logits, center and clip at three units.
On fit questions followed by the correct answer, request a two-unit EOS
increase. Live traces recompute both errors. Use the 32 channels per block
with highest squared cross-channel coactivation. Symmetric up reads add
and subtract 4% of an adjacent row. With shared gates and half outputs the
unchanged pair sums to its parent. Evaluate that sum through the original
MLP and learn the extra output on the positive read. The cold control
uses a noisy read and undamped least squares. The leverage arm ranks blocks
by normalized feature correlations with the required residual.

The [compiler](../../weight-decoding/src/weight_decoding/fused_gauss_seidel_obs_compiler.py)
uses positive-diagonal thin QR on the RMS-scaled readout transpose. Fit in
that frame before transporting back. Remove the sampled general feature
span, damp the remaining Gram matrix and invert by Cholesky. Compensate
BF16 rounding of half the canonical coefficients in the other half using
the inverse Hessian. The null space protects the sampled local features
only. Eigenvector signs use a positive largest entry. Repeated eigenvalues
can still admit different bases. Reload uses stored indices and updates.

S0 uses stale wires. S1 refreshes the entire network after each block.
Greedy S2 keeps the lowest selection cross entropy of four scales per
block. Fused selects among the four successive full-sweep endpoints by
the same criterion, keeping the first tie. Single-pass controls execute
three discarded passes to match the budget. Each full-depth schedule
uses 96 proposals and 97 traces. One fixed-shape trace per schedule was
counted with PyTorch FlopCounterMode and multiplied by the trace count.
Each totals 263,426,934,653,696 supported network FLOPs. This excludes
local solves, setup, generation and unsupported operations.

The active block plus incremental allocator peak was 246,153,728 bytes
above a baseline that excludes the counted block. The resident allocation
with the entire model was 3,429,149,696 bytes. On nonzero final-block
readout twins the maximum update discrepancies were 3.49e-10 in FP32
and 2.71e-18 in FP64. The full schedules returned exact zero edits.
These tests cover residual rotations and a local linear readout. Other
reparameterizations of the nonlinear network remain untested.

## Frozen decision and replay

Fit uses 24 questions, selection uses 16, and covariance and calibration
each use six separate sentences. Open normalized prompts are disjoint.
The benchmark-format scan found zero exact, n-gram and syntax overlaps.
The reserved integer range and prose sources are separate by construction.
The scorer checks all banks again after authorization. No reserved content
was constructed for development. A format check cannot detect all training
contamination.

The frozen comparison uses 128 questions in consecutive groups of four
and 16 unseen prose passages. Resample whole groups 10,000 times with seed
39179. Require the 100th smallest integer paired gain to exceed zero for
each of Base, shallow, cold and global. On every fourth question, record
the first greedy EOS before masking it and continuing to 256. For both
the pre-EOS prefix and forced sequence, average one minus the unique
four-gram fraction, taking zero for fewer than four tokens. Each increase
must be at most one point. Require prose PPL at most 1.010 times Base,
nonzero twin errors below 1e-6 and 1e-14 respectively and exact zero
identity. All conditions must hold together.

From this directory, run the following commands with Python 3.12.

```sh
python -S score_frozen.py
python -m pytest -q test_freeze.py ../../weight-decoding/tests/test_fused_gauss_seidel_obs_compiler.py
python stage2_scorer/evaluate_heldout.py preflight
```

The [manifest](results/dev_freeze_manifest.json) binds open evidence and
update hashes. The [scorer binding](stage2_scorer/scorer_binding.json)
pins the exact imported package files and scoring code. The CPU preflight
reads the shared volume and claim registry. A future score also requires a
separate human approval record for the reviewed binding, an unused atomic
claim and an exclusive lock. After commit and reload the worker rechecks
authorization, owner, claim and lock before constructing inputs. A spent
claim stays spent on failure. Offline replay reads the single exported
file named `results/heldout.json` if present.
