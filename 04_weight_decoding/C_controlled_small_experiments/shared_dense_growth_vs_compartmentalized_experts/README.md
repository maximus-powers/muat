# Shared dense growth versus compartmentalized experts

Does sharing additional neurons across skills help a small Transformer
execute an ordered pair of operations it never saw together? On
[validation](results/validation.md), widening solved 69 of 512 compositions
and the selected contrastive router solved 68. The one-item difference is
weak evidence. The unchanged baseline solved 72. Both routers abstained on
all 256 technical logs. These data cannot show a reduction in false firing.

The [earlier routing study](../../E_empirical_large_experiments/routed_block_growth_and_subspace_beam/README.md)
found that each selected router fired on 31 of 32 technical passages.
Here the background consists of short register logs with the same vocabulary
as the commands. The task, receiver and context length differ from the
earlier study. This is a controlled test of the proposed explanation.

## Commands and splits

Each query contains eight words. For example, `node alpha must rotate then
invert register 5` requests inversion after rotation. A single command
replaces the second operation with `keep`. A log such as `node alpha logs
rotate on input register 5` reports a register value. The correct response
copies the number without executing the mentioned operation. Firing means
admitting a residual expert anywhere on that sequence, even if the output
class stays the same.

On five-bit integers, P1 through P8 rotate left one bit, complement, reverse
bits, increment, decrement, toggle the low bit, swap the low two bits and
double. Arithmetic wraps modulo 32. For the outer operation a and inner b,
the residue of a - b modulo eight assigns each ordered pair to fit
(0, 1, 3, 6), validation (2, 7), or reserved (4, 5). Every pair has 32
inputs. For each primitive with zero-based index k, the input is
(13i + k) modulo 32. Fit uses indices 0-23, validation 24-27 and the
reserved split 28-31, each in eight contexts. Probe commands use separate
contexts on fit values. Background field offsets relative to k are 0-3
for fit, 4 for probes, 5 for validation and 6 for reserved evaluation.
The [generator](tasks.py) assigns context deterministically. No real
reserved examples are needed for development or preflight.

## Receiver and budget

The receiver uses two pre-normalized layers, full single-head attention,
18 residual coordinates, 36 SwiGLU intermediates, learned positions and a
32-class final-token head. The teacher assigns 31/32 mass to the executable
answer plus 1/32 uniform mass. We minimize cross-entropy and report forward
KL from this teacher. Background loss is the mean negative log probability
of the copied number. Each sequence supplies one prediction.

Training uses AdamW, seed 13417 and 96 examples per baseline update.
The [fit trace](results/training.json) records full-fit cross-entropy every
400 updates. We stop after at least eight windows when the best of the
last two improves on the previous minimum by less than 0.005 nats.
At 6,000 updates the improvement was 0.00343. This operational plateau
does not establish a global capacity limit. Repacking continues training
all existing gates, projections, embeddings and head from that checkpoint.
Every growth arm also updates the trunk. All new output matrices start at
zero. The maximum absolute logit change across all 640 probes was 0.0.

| Arm | Added floats | Total floats | FP32 bytes | Continuation examples |
| --- | ---: | ---: | ---: | ---: |
| Fixed-Small-Dense | 0 | 8,492 | 33,968 | 0 |
| All-layer repacking | 0 | 8,492 | 33,968 | 92,352 |
| Shared-Dense-Widening | 3,240 | 11,732 | 46,928 | 63,492 |
| Shared-Dense-Deepening | 3,240 | 11,732 | 46,928 | 61,776 |
| Compartmentalized-Routed-Blocks, cosine | 3,240 | 11,732 | 46,928 | 63,936 |
| Compartmentalized-Routed-Blocks, contrastive | 3,240 | 11,732 | 46,928 | 63,936 |

Widening adds 30 parallel intermediates to each layer, equivalent to
width 66. Deepening adds one full layer. The router stores 3,024 projection
weights, 56 gate biases, 144 key coordinates, eight thresholds and eight
slopes. It averages token cosines, selects the best of eight keys and
abstains below that key's threshold. The selected seven-channel SwiGLU
expert writes a sigmoid-scaled residual. We compute all reads and mask
before writing, so this experiment makes no sparse speedup claim.

Cosine keys start from mean normalized probe features per primitive.
Contrastive keys subtract the mean of the 64 closest background probes
before normalization. Both use a fixed fifth-percentile positive threshold
per initial key. Keys learn at 1/20 of the continuation rate of 0.0008.
The head reconstruction check uses weight-decoding 0.7.0.

Each continuation uses 660 updates on a common pseudorandom fit stream.
Different prefix lengths match exactly 31,597,682,688 forward and backward
matrix FLOPs. PyTorch's FLOP counter checks the analytical cost, including
attention products and router scoring. One multiply-add counts as two.
This accounting excludes elementwise operations, optimizer updates, probe
calibration and evaluation. Equal matrix budgets imply different batch
sizes and exposures. The model counts include floating buffers and exclude
optimizer state and serialization overhead.

## Selection and interpretation

Within each growth family choose highest validation composition accuracy,
then lowest composition KL, then lexical name. The [freeze](results/dev_freeze_manifest.json)
locks widening and contrastive routing. A asks for higher composition
accuracy and lower KL. B asks for higher pooled accuracy across 768 task
items with background loss at most 1.01 times repacking. C asks for lower
firing than cosine and an absolute rate below 5%. The summary reports
descriptive paired percentile intervals for A and B from 10,000 resamples
of whole ordered pairs and primitive skills within type. Selection and
reporting share validation data. One seed, a small register domain and
easy log syntax limit inference. Stage 2 remains sealed.

## Relation to Paper 1

In [Section \ref{sec:mixtures} Theorem \ref{thm:muat}](../../../05_papers/paper1_muat/mixtures.tex),
continuous weight selection for every finite mixture to arbitrary uniform
accuracy is equivalent to attaining the observation error infimum for
every compact problem in the paper's setting. Corollary \ref{cor:parallel}
assumes dense individual realizations and continuous parallel weighted
output mixing. For shallow networks with linear outputs, the sum of
widths suffices. A top-one router need not satisfy those hypotheses.

[Section \ref{sec:sizing} Theorem \ref{thm:size}](../../../05_papers/paper1_muat/sizing.tex)
treats linear observations and targets on a Euclidean unit ball, a fixed
output subspace and a continuous shared code. Proposition \ref{prop:mixture-size}
and Eq. \eqref{eq:inscribed} bound disjoint mixture error through the
unobservable directions and code dimension. Stored Transformer floats
do not directly measure this code dimension.
[Section \ref{sec:edit} Proposition \ref{prop:copy-edit}](../../../05_papers/paper1_muat/editing.tex)
compares copying and fixed-query editing for two specific families under
bounded two-probe noise and uniform loss. These results motivate the
controls. They do not predict a winner for nonlinear composition.

## Reproduction

Use the editable workspace package and the pinned CPU runtime. In a fresh
study without fitted states or freeze outputs, run `python develop.py`
and then `python freeze.py`. These commands refuse to replace the local
states or binding. The committed data suffice for the standalone verifier.
The [scorer instructions](stage2_scorer/README.md) describe synthetic tests
and the separate human authorization requirement.

```sh
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4
ruff check .
ruff format --check .
mypy --strict .
python -m pytest -q
python -S score_frozen.py
```
