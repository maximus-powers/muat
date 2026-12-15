# Multi-block editing and specialist merging

[Results and confidence intervals](RESULTS.md) | [Frozen protocol](dev_freeze_manifest.json)
| [Pythia observations](pythia-70m.json) | [SmolLM2 observations](SmolLM2-135M.json)

## Findings

The planted construction reached 100% target and omission flips with zero
anchor drift at every batch size. On real checkpoints, exact-prompt gains
did not carry over reliably to paraphrases or preserve general perplexity.

At 32 edits, sequential fitting yielded 27 specific flips on Pythia versus
25 for the middle layer. The paired 95% interval for the difference
included zero. On SmolLM2 the corresponding counts were 21 versus 6
(difference 46.9 percentage points, interval 25.0 to 65.6). The sequential
method flipped only 9 of 64 Pythia paraphrases and 2 of 64 SmolLM2
paraphrases. Anchor perplexity rose from 138.9 to 1,907 and from 55.2 to
510.7 respectively. A projector fitted to 32 final-token activations gives
little assurance about unseen tokens.

Reciprocal projection yielded the lowest English perplexity among the four
merges on both models. TIES had the lowest mean domain loss. Its advantage
over arithmetic on Pythia was only 0.0005 nats per byte. The two synthetic
domains and short English panel limit generalization.

## What would falsify the capacity prediction?

A small transformer reads two tokens through six uniform causal attention
blocks. Its MLPs share eight protected input coordinates. Each block also
receives a private group of four coordinates. The output stream is separate
from those inputs. All down projections start at zero. The incumbent logit
is 0.5. Each target corresponds to a distinct class.

After projecting away the anchors, the first four keys in block one are
the coordinate vectors and all later keys vanish. An anchor-preserving
linear update there can change at most the first four predictions. For each
accessible target, ridge 0.000001 gives logit 1 / 1.000001, above 0.5.
Omitting the target leaves its logit zero. Each subsequent block has the
same property for a different group of four. This explains the exact
4/M ceiling and the six-block result **for this construction**. A general
rank-four edit need not be limited to four classification flips.

The planted test fails if the sequential flip or omission rates fall
to 90% or below, or maximum absolute protected logit drift reaches 0.0001.
It exercises all six blocks to expose 24 independent directions. The real
checkpoint sweep uses the available counts among 1, 2, 4 and 8.

## Association edits

The block scores are empirical diagnostics motivated by Paper 1, Section 6,
Theorem 2. The arm label `Theorem6-SequentialMultiBlock` denotes
this heuristic. These experiments establish no theorem or certificate.

For each MLP down projection, form the active left singular basis U of
32 development anchor keys, one final position per text. A relative cutoff
on squared singular values determines which directions to protect. With
P = I - UUᵀ and development association keys K, record slack tr(P) and
energy ||PK||². Rank by energy times slack divided by input width. Run the
selected layers in forward order. The development objective is the top-1
flip fraction minus positive excess token NLL on the same development
anchors. The best eligible multi-block configuration fixes the settings for
all held-out sizes. The grid includes a one-block diagnostic. The comparison
baseline uses the middle layer, with the same relative ridge and cutoff.

The desired residual points along the centered target unembedding times
the final norm gain, scaled to the original pre-normalization hidden norm.
Each layer solves with its current keys K and remaining residual R,

```text
Z = PK
D = R (ZᵀZ + λI)⁻¹ Zᵀ
R <- R - DK
```

The ridge is relative to mean development projected key energy. Hooks apply
D at every token and expose new downstream keys. The residual tracks direct
additions in the residual stream. It does not invert nonlinear propagation.
The uniform control uses evenly spaced layers and original keys, fitting the
entire target at each layer. Random controls reuse a fixed Gaussian direction
per layer projected into the same nullspace and match each corresponding
sequential Frobenius norm, including on omission fits.

The test panel has 56 new subjects in disjoint batches of 8, 16 and 32.
All three test templates differ from development. Each association maps
to a single color token. The two paraphrases and 64 evaluation texts never
enter calibration or fitting. Each omission runs again from the base, in
the same layer and retained-item order. A flip requires a base miss and
a full-batch top-1 hit. LOEO additionally requires the omission to miss.
This measures necessity conditional on the other edits. Interference is
the mean absolute change in other target logits upon omission.

The paired percentile bootstrap uses 2,000 resamples of edit indices per
batch, keeping both paraphrases together, and separate resamples of anchor
texts. The JSON records each estimate, its interval and a paired difference
interval versus origin. Perplexity pools next-token losses over all scored
tokens, excluding each first token. There is one fitted batch per size.
Intervals describe item variation conditional on that batch and cannot
measure between-batch uncertainty. Batch sizes also differ in subject mix.

## Specialist merging

Each checkpoint supplies two independent final MLP down-projection fits.
Domain A completes a JSON boolean and closing brace. Domain B completes
the destination unit after a numerical conversion. IDs 0 to 31 train,
32 to 47 select and 48 to 63 test. The templates recur, so these are
within-task tests on new inputs. Each specialist takes 12 full-batch
gradient steps on teacher-forced completion NLL. Each step scales the RMS
hidden change to 4% of median hidden norm. The cached final-layer
calculation is checked against a live development forward.

The two activation spans use only unlabeled training prompts. For each
delta D, subtract DX(XᵀX + 0.0001 I)⁻¹Xᵀ with X from the opposite domain
and sum the protected deltas at the base. Arithmetic scales the sum.
TIES trims each delta by magnitude, elects signs by signed sum and
averages agreeing values, with zero for ties. Dev selection minimizes
mean domain nats per UTF-8 completion byte. English perplexity uses the
48 prose texts in the evaluation panel, excluding the 16 code snippets.

## Replay

Use Python 3.12, the dependencies in the frozen manifest, NumPy, tokenizers
and safetensors. Run from the repository root in a separate copy to
preserve the recorded artifacts. The runner writes the two identical
freeze manifests and hashes before either model is scored. It verifies
the pinned file hashes, checks free space under /Users/max, reserves
headroom for concurrent transfers and deletes its dedicated scratch
directory even on failure. Model weights are never committed.

```sh
study=04_weight_editing/C_controlled_small_experiments/multiblock_editing_and_merging
export PYTHONPATH="$PWD:$PWD/04_weight_editing/weight-editing/src"
python "$study/run.py"
python "$study/report.py"
(cd "$study" && shasum -a 256 -c dev_freeze_manifest.sha256)
```

The Pythia revision comes from the decoding protocol. The SmolLM2 revision
and ordered tensor digest come from the probe saturation panel. Both models
are Apache-2.0 base checkpoints. Each is loaded locally from the pinned
Safetensors file on CPU with remote code disabled.
