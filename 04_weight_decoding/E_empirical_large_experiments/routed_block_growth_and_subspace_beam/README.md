# Routed residual growth and read-subspace search

Does extra rank help when a receiver can abstain on prose? Can a wider search
improve a four-block edit at a fixed projection budget? This study compares
SmolLM2-360M and Qwen2.5-0.5B on the same 192 development questions.
[All scores and router sweeps](results/validation.md) include the controls.

## What changed on validation

On SmolLM2 the selected eight-block router answered 42 questions correctly.
The rank-64 merged head answered 41 and the base answered 40. The one-question
advantage over the merged head came from logic. The merged head had lower
forward KL. Going to 16 routed blocks erased the accuracy gain. On Qwen the
eight-block router tied both the base and the merged head at 54 correct.

Width 32 with one surviving child per parent minimized validation KL among wide
beams on each receiver. On SmolLM2 it scored 0.3069 nats versus 0.3183 for
four-step greedy and 0.4552 for sixteen-step greedy. On Qwen it scored 0.3490
versus 0.4039 and 0.2137. The unmodified Qwen scored 0.1149. Shuffling fit
targets sometimes helped, and random centroids could abstain everywhere.
These results do not establish a general benefit from growing rank or width.

## Data and prediction

Each of four domains contributes 160 hashed identities. Per domain, 16 screen
questions rank search paths, 32 probes set centroids and step sizes, 48 validation
questions select configurations, and 64 identities remain reserved. The split
builder checks opaque identity digests before materialization. Screen identities
also undergo a global collision check. The separate fit stream has 128 unlabeled
prefixes per domain. The oracle rejects fit requests. Only validation uses
answers in development.

The tasks ask for one digit from 0 to 3. We execute Python range sums and SQLite
arithmetic, differentiate quadratics analytically and enumerate the eight Boolean
assignments to a modular constraint. Accuracy is constrained next-token accuracy.
This tests small templated questions, not open-ended program synthesis.

All five pinned tokenizers encode each of 4,096 shared printable UTF-8 strings as
one token. We reserve the answer digits first, then prefer short byte strings
with hash tie breaks. At each common text prefix we center the shared logits
(the centered log ratio, or CLR). The specialist log pool uses weights in the
order Qwen2.5-Coder-1.5B, Qwen2.5-Math-1.5B and SmolLM2-1.7B-Instruct.
Python and SQL use (0.6, 0.2, 0.2), math uses (0.2, 0.6, 0.2), and logic uses
(0.2, 0.4, 0.4). Forward KL is from this pool to the receiver on the shared
lexicon. It measures imitation, which can disagree with executable accuracy.

## Fitting and costs

At four residual taps we solve a generalized eigenproblem in FP64. The signal
Gram weights each RMS-normalized fit row by the teacher softmax variance of
the teacher-receiver logit difference, its categorical Fisher quadratic form.
We whiten by the anchor Gram with ridge 0.01 times its mean diagonal. Consecutive
groups of eight generalized directions define reads with unit fit RMS.

The edit adds a sum of parallel contributions to the final normalized residual.
Each contribution is a gated tanh read on the original tap followed by a ridge
write. The centered head's Cholesky factor makes least squares in its realizable
logit subspace Euclidean. We solve writes on fit residuals, then minimize squared
probe error on the line segment from zero to the proposed step. Zero is always
available. Screen error ranks partial paths. No search uses validation rows.

Probe centroids use diagonal anchor whitening and cosine similarity. Each
threshold is the maximum similarity on the 64 calibration passages plus a
numerical margin. Only the two largest positive excesses can activate blocks.
The active circuit cost is bounded by two rank-eight reads and writes. Scoring
all centroid keys still costs O(Kd). The exact 1.0000 ratio follows from
bitwise unchanged states on these calibration passages. It does not guarantee
preservation on unseen prose. We also sweep nine offsets for each K. Anchor
perplexity uses the full native head on every token after each first token.

The growth arms use the final tap. Each has 2 x 8 x K x d read and write
coefficients, plus step scalars. Router statistics are extra fixed calibration
data. The linear control evaluates the merged head in factored form,
H (I + V U) W. A test compares it with explicit matrix merging. The shuffled
control permutes specialist targets for write fitting and retains the shared
read bank. The other controls use ungated tanh reads or random unit centroids.

The search bank has four taps and 32 rank-eight groups per tap. Each depth-four
step divides 128 proposals round-robin among current parents. The root retains
the best B paths. Later steps cap each parent's surviving children at keep,
then prune globally to B. Greedy uses B = 1. Deeper greedy tests 32 rotating
proposals at each of 16 steps. All searches perform 512 equal-shape read,
projection, solve and scoring operations per receiver after shared eigensolves.
The match excludes sorting, routing setup and final replay. Wall time and
active inference cost are separate quantities.

## Freeze and replay

Among routed rows with anchor ratio at most 1.005, maximize validation accuracy,
then minimize KL and K. Pair with the same-rank merged control. For beams wider
than one, minimize admissible validation KL, then prefer higher accuracy,
smaller width and smaller keep. The two directional SmolLM2 contrasts use
10,000 domain-stratified paired draws and one-sided alpha 0.0125 each.
The primary beam measure is KL reduction. Its accuracy difference, the
deeper greedy control and the Qwen results are descriptive.

Run from this directory in the editable workspace with PyTorch, Transformers,
safetensors and the three distributions installed. Use Python 3.12 and set
OMP_NUM_THREADS, MKL_NUM_THREADS and VECLIB_MAXIMUM_THREADS to 4. Collection
uses mps:0 under the shared lock, checks free space and evicts each checkpoint.
Only compact summaries and fitted factors persist locally. To reproduce in
a fresh development workspace, run these commands in order.

```sh
python3 collect.py
python3 develop.py
python3 reporting.py
python3 seal.py
python3 score_frozen.py
shasum -a 256 -c SHA256SUMS
(cd stage2_scorer && shasum -a 256 -c SHA256SUMS_STAGE2)
```

Use only the last three checks to verify an existing freeze. The Python
verifier requires the original local summaries and factors. The checksum lists
also work in a clean checkout. No development command creates an unseal claim.
