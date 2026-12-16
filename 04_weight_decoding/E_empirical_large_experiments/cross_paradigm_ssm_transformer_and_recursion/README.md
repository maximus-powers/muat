# Can a recurrent model learn an attention model's behavior?

This study transfers conditional token distributions between pretrained language models.
It also asks whether choosing new probes from the current student's largest errors
improves a third update. All results here use development data. Stage 2 is sealed.

## What is measured

The four domains cover Python arithmetic, SQLite expressions, finite state tracking
and symbolic arithmetic. Each contributes 16 screen, 32 probe, 48 validation and
64 reserved keys. The split builder checks disjoint IDs and hashes of raw integer
generator keys before any rendering. Within-domain indices determine constants
and seeds, so test generalization includes a change of numeric range.
Screen rows are reserved for diagnostics. Only probe contexts enter fits.

Accuracy is constrained executable answer accuracy. The highest logit among the
ten single digit answers must equal the computed result. No generated program
is executed. Python and symbolic expressions use exact integer arithmetic. SQLite
queries run in memory. Parity uses 72 bits, and permutation and bounded bracket
tracking use 64 steps. Independent counts or inverse transitions verify the states.

Each of 128 probes supplies a deterministic path of 64 prediction positions.
After the prompt, append a period and 62 seeded common tokens. Consecutive
nonoverlapping pairs give 32 candidate branches per path. They are correlated
teacher-forced contexts, not independent tasks. The initial permutation uses seed
821. Active rounds rank all unused pairs by mean forward KL at the current
weights, taking the top 1,024 without replacement. Random rounds take the next
1,024 from the permutation. The single solve uses the first 3,072. Mining sees more
candidates than the random control. The budget matches fitted branches and rank,
not selection compute.

For validation, compare the next token at the prompt and after a fixed period.
KL is the mean of both conditional divergences in nats, renormalized over
4,096 shared UTF-8 strings that round-trip to one token in all five tokenizers.
The lexicon fixes ten digits and the period first, then minimizes worst tokenizer
ID with lexical tie breaking. This measures conditional behavior on a restricted
vocabulary. It cannot establish free generation quality or reasoning transfer.

## Compiling the updates

Mamba 370M targets Qwen Coder 1.5B or the equal mean of centered log-ratios
from Qwen Coder, SmolLM2 1.7B Instruct and Mamba 1.4B. SmolLM2 360M targets
Mamba 1.4B directly or adds the centered difference between the two Mamba
models to its own original centered logits. Each target has an original,
a shuffled correspondence and a random subspace control. Both direct targets
also run the active, random and single-solve schedules.

Only the last Mamba mixer output projection or the last transformer MLP down
projection and the output head change. The input embedding stays fixed.
The last projection's input X and original pre-normalization residual R are
invariant to these edits. For accumulated updates D and H the new scores are
RMSNorm(R + XD) times the transpose of (W + H). This permits exact recomputation
on CPU without re-running the prefix. Each round differentiates through the
current normalization and head. Native replay unties the head, folds updates
into ordinary parameters and checks validation logits, digit decisions and
full-vocabulary anchor perplexity on Metal. No hooks, teacher, external memory
or extra inference modules are needed after folding. Mamba retains constant
recurrent state size with respect to decoded length.

Each matrix receives rank one per generation or rank three in the single solve.
In a seeded 48-dimensional Gaussian sketch the generalized SVD uses the
categorical Fisher trace as a scalar row weight and the anchor second moment
with 5% mean-diagonal damping as the denominator. This is a projected Fisher
approximation. The random control omits the generalized SVD. Variable projection
profiles a ridge fit of the centered head residual at four nonlinear step sizes
along the KL descent direction. Fit KL selects the step. CPU solves use FP64.
A common multiplier halves until the exponentiated change in token-weighted
negative log likelihood on 64 general passages is at most 1.0100 against
generation zero. The anchors combine eight templates with eight subjects.
They provide a narrow drift check.

## Stage 1 validation

The matched single solve had lower forward KL than either recursive schedule
for both students. The initial Qwen-to-Mamba fit matched the original's 42
correct answers out of 192 and increased KL. Shuffling correspondences gave
lower KL than this fit. The pooled target reduced Mamba KL but lost one correct
answer. On SmolLM2 the direct recurrent target improved KL. The emergence
delta barely changed KL and the random subspace achieved lower KL.
These results do not establish a benefit from recursion.

| Student | Schedule | Correct out of 192 | Forward KL | Anchor PPL ratio |
| --- | --- | ---: | ---: | ---: |
| Mamba | Original | 42 | 1.240994 | 1.000000 |
| Mamba | Shared first update | 42 | 1.326561 | 0.999458 |
| Mamba | Active 2 | 40 | 1.285255 | 1.008246 |
| Mamba | Active 3 | 39 | 1.249166 | 1.008389 |
| Mamba | Random 2 | 42 | 1.315861 | 1.004384 |
| Mamba | Random 3 | 39 | 1.297829 | 1.005599 |
| Mamba | Single solve | 34 | 0.402944 | 1.005868 |
| SmolLM2 | Original | 19 | 0.998511 | 1.000000 |
| SmolLM2 | Shared first update | 19 | 0.790397 | 1.000698 |
| SmolLM2 | Active 2 | 19 | 0.766090 | 1.000354 |
| SmolLM2 | Active 3 | 19 | 0.776483 | 1.001327 |
| SmolLM2 | Random 2 | 19 | 0.767292 | 1.006980 |
| SmolLM2 | Random 3 | 19 | 0.765117 | 1.006564 |
| SmolLM2 | Single solve | 24 | 0.459759 | 1.001436 |

The table uses CPU recomputation with the direct targets. Full per-domain
records include [Mamba](results/validation_mamba.json) and
[SmolLM2](results/validation_smol.json). Separate checks record the maximum
absolute logit difference, native anchor ratio and digit disagreements for
[Mamba](results/validation_native_mamba.json) and
[SmolLM2](results/validation_native_smol.json).

## Reproduction

Use the editable repository packages and the Python package versions in
[the manifest](results/dev_freeze_manifest.json). Run from this directory on the
shared Mac with a fresh study state for a new experiment. Preserve existing
frozen records. Set all three BLAS thread limits to four before launching Python.

```sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4
export PYTORCH_ENABLE_MPS_FALLBACK=1
export HF_HOME=/Users/max/muat/.local_agent_state/overnight/hf_stream_cache
python3 stream.py
python3 develop.py
python3 native.py
python3 freeze.py
python3 score_frozen.py
```

The stream uses pinned safetensors, FP32 model execution, the shared Metal lock
and a 20 GiB disk reserve. The machine retains emissions, final projection inputs,
residuals, normalization weights, student heads and low-rank factors locally.
No model binaries are in Git. The checksum lists verify the public records.
Full preflight additionally needs the original local tensors. See the
[scoring protocol](stage2_scorer/README.md) for the two frozen contrasts.
