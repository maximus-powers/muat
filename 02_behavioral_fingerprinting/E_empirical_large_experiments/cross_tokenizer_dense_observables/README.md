# Can dense observations improve a cross-tokenizer receiver?

The four-choice comparison uses 128 validation prompts. All receiver edits
use the same native rank-eight output projection budget. The development
choice is frozen before scoring any of the 256 reserved items.

The selected lexicon edit solved 69 of 128 items, three more than the
four-choice edit. The unmodified and shuffled receivers also solved 69.
The four-choice edit gave the smallest donor KL. The panel provides no
accuracy evidence that matching dense observations transferred knowledge
beyond the unmodified receiver. The Qwen teacher solved 76 items.

| Receiver | Correct | Forward KL | Byte NLL | Anchor ratio |
| --- | ---: | ---: | ---: | ---: |
| Four choices | 66 | 0.006086 | 1.108181 | 1.001655 |
| Lexicon | 69 | 0.007672 | 1.096094 | 1.000000 |
| Tree | 67 | 0.007286 | 1.122471 | 0.992441 |
| Spans | 67 | 0.007693 | 1.095160 | 0.998801 |
| Joint 4,096 | 65 | 0.007205 | 1.108779 | 0.990898 |
| Joint 65,536 | 67 | 0.007241 | 1.117608 | 0.985002 |
| Shuffled joint | 69 | 0.007673 | 1.096121 | 0.999951 |
| Unmodified | 69 | 0.007672 | 1.096113 | 1.000000 |

The [validation record](validation.json) contains the scale search and
[per-item data](components.json) support replay. A check during development
found the choice residual was centered after zero padding. We corrected the
offset before padding and repeated the full fit and evaluation. Only the
corrected results enter the selection.

| Observable | Mean effective rank | Between / within distance |
| --- | ---: | ---: |
| Four choices | 2.970 | 0.707 |
| Lexicon | 3.985 | 22.631 |
| Tree | 7.084 | 4.476 |
| Spans | 6.653 | 6.152 |

Paired streaming reached 526.64 and 530.74 branches per second at 4,096 and
65,536 branches. Peak allocated memory was 7,073.05 MiB at both sizes.
Shared Qwen forwards reached 984.62 branches per second against 597.83 flat
(1.65x). The largest absolute BF16 branch log probability gap was 0.476 nats.
The FP32 unit test uses a small Llama with a tolerance of 0.00001.
The measured BF16 gap limits interpretation of small fitted differences.

## Panels and scoring

Sort groups of four domain IDs by SHA-256. Assign 64 screen, 128 probe,
2,048 fit, 128 validation and 256 reserved IDs. Only development IDs are
rendered. The group index determines a distinct operand in every template.
Check raw SHA-256 digests of prompts and prompt plus continuation strings
within and between development panels and 64 general anchors. The sealed
scorer must repeat the check against reserved text after its one-use claim.

The screen describes the teacher and receiver. Fit consumes text and model
outputs only. Each Python and SQLite candidate is checked on six inputs.
Math uses exact rational arithmetic. Logic checks the truth values of two
divisibility predicates. Only the four shuffled primary choices are graded.
Repeated templates and short, combinatorial anchors limit external validity.

Use the negative UTF-8 byte NLL for each candidate, with the tokenizer BOS
when defined. Verify the prefix token IDs survive joint tokenization. The
argmax decides accuracy. Forward KL compares the teacher and receiver
softmaxes across those four scores, in nats. Byte NLL is evaluated on the
correct continuation. Scores use full sequences independently of the fit
cache. The anchor ratio compares exponentiated pooled next-token losses
on the same 64 sentences, excluding the first token.

## What the fit observes

- Four-choice byte NLL retains three contrasts per root. Remove the mean
  across the four scores before mapping them to native token positions.
- The UTF-8 lexicon uses 4,096 shared, nonspecial, single-token strings from
  17,291 intersection entries, ordered by a hash after punctuation filtering.
  Verify exact decoding and re-encoding after a fixed prefix. Subtract the
  mean logit on this panel at each branch endpoint. These are centered log
  ratios conditional on the restricted alphabet. A shared spelling does
  not guarantee a common meaning.
- The tree centers all 32 branch byte scores per root. Each microbatch
  runs eight left-padded roots once, then all 256 leaves with replicated
  prefix state. Some leaves are equivalent under their local verifier.
- The trajectory splits each branch before its last space. Check that each
  boundary is token stable, then sum conditional token log probabilities per
  span and divide by span bytes. This measures the canonical token path.
  It does not sum over alternative tokenizations of the same bytes.

The four donors are Qwen Coder, SmolLM2, TinyLlama and Pythia in roster
order. SmolLM2 and TinyLlama share the Llama implementation. Only Qwen
supplies fitting targets for SmolLM2-360M. Load BF16 checkpoints and cast
the receiver to FP32. At each prediction state use a fixed 128-dimensional
orthogonal projection with seed 71. For each token in a span or branch,
assign its native output row an equal share of the total log-score residual.
For the lexicon, regress all 4,096 endpoint residuals together. Accumulate
FP64 normal equations and solve with penalty 0.01 times the row count.
This is a local approximation to changing log probabilities. For the joint
arms sum unit-norm tree and lexicon directions before truncating. The
shuffled control rotates donors by four roots within each microbatch,
preserving domain. The small joint arm uses the first 128 fit roots.

Truncate to eight singular directions and normalize the proposed update.
Untie the vocabulary head to preserve input embeddings. Merge directly
into the output matrix. Inference requires only the receiver. Among positive
scales 0.01, 0.03, 0.1, 0.3, 1, 3 and 10, minimize probe forward KL under
the 1.01 anchor cap, breaking ties toward smaller scales. Choose the dense
candidate by validation accuracy, then lower KL and name. This compares
matched update ranks with different observation budgets. Report the
unmodified receiver separately.

## Diagnostics and replay

For each donor use the 128 probe roots. Average lexicon responses over
leaves within a root. Compare mean pairwise distances between donor
centroids to mean within-donor distance between balanced halves, dividing
Euclidean distances by the square root of feature width. Compute effective
rank from the exponentiated entropy of normalized squared singular values
after subtracting the column means per donor. These quantities describe
variation across a finite panel. They cannot establish transfer.

The L40S timing includes tokenization, both models and the streaming
updates after warmup. It excludes initial vocabulary enumeration, edit
factorization and checkpoint writes. Peak allocated memory is sampled
with PyTorch, resetting after the small edit. The separate forward benchmark
uses 20 repetitions of one 256-branch Qwen microbatch with matching output
positions. Timing and BF16 numerical deviations depend on the batch.

For a new run use Python 3.12, an editable installation of the package,
the dependency versions in the development manifest, HF_HOME=/vol/hf_cache
and a fresh study state directory. Use a clean source copy without frozen
outputs. From this directory run the following commands.

```sh
python cache_models.py
python runtime.py
python compile_edits.py
python diagnostics.py
python develop.py
python replay_native.py
python freeze_dev.py
python score_frozen.py
```

On the retained volume run only the verification command and tests.
The manifest binds source, model files, fitted factors, development reports
and the sole primary contrast. The separate scorer binding and single-use
procedure are described in [the scoring protocol](stage2_scorer/README.md).
No reserved prompts, labels or model scores are needed for verification.
