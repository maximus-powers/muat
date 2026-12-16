# Does aligning teacher weights help a byte Transformer compiler?

This development study measures behavioral reconstruction across random
initializations. The [validation report](results/validation_report.md)
compares four nested fit sizes. [Paired vectors](results/validation_paired_vectors.json)
include every cost matrix, two example generations in hex per teacher and arm,
and both shuffled candidates. The [open diagnostics](results/open_diagnostics.json)
cover all 544 teachers. The separate 64-teacher confirmation remains sealed.

## Validation findings

Mode A won the prespecified choice between A and B at 512. Its KL of
1.1580 beat Prior (3.9001) and Shuffle (1.8413). Hungarian matching assigned
32 of 32 correctly, yet only 15 rows individually preferred the correct
teacher. A bijection can resolve competition for the same nearest teacher.
The [report](results/validation_report.md) lists each zero-based preference.

The other two contrasts failed on validation. B exceeded Unpinned by
0.1472 nats at 512. The curve fit through the first three B rungs gave
alpha 0.955 and forecast 1.0259, compared with 1.2364 observed. Its
crossover at 2.16 teachers lies below the first measurement and has
no demonstrated predictive value. A solved 201 of 512 prompts against
506 for Unpinned. Its repetition drift of 1.104 percentage points also
exceeded the limit. Selection by forward KL did not select the stronger
task solver. These results give no basis for scaling up this compiler.

## Fluency limitation

All 544 teachers cleared the controlled NLL threshold (maximum 0.0781)
and solved at least one prompt each. Across 13,056 diagnostic continuations,
two met the collapse definition. Complete fluency preservation failed.

All 544 teachers missed the target of 1.8 nats per byte on a separate
[English prose audit](results/prose_audit.json). Mean byte NLL was 6.897
(range 6.294 to 7.563). This exploratory check uses the first 96 bytes
of eight independently written passages outside the sentence grammar.
It was added after teacher training and never enters graph fitting, mode
selection or confirmation. Low NLL on the controlled panel does not
support a general fluency claim. Neither the teacher zoo nor a compiler
trained on it should be treated as ready for unconstrained prose.

## Scope and splits

The synthetic corpus contains recombinations of short English sentences and
eight finite tasks. Each model specializes in modular sums, symbolic coefficients,
a fixed SQL-style lookup table, bracket closure, repeated word induction,
two-bit XOR, meters to centimeters or register reading. Task answers have two
to four characters and a required newline. Changing the two-digit question
identifier separates prompt strings. The underlying 16 problems per task
recur. Prose openings use a checksum partition, with common vocabulary,
prefixes and follow-up sentences. These measurements test controlled English
and familiar problems. They cannot establish open-domain fluency, novel
problem solving or transfer to large pretrained networks.

Indices 0 through 511 train the compiler. The first 16, 64, 256 and 512
are balanced by domain in cyclic order. Indices 512 through 543 select A
or B by minimum mean forward KL at 512, breaking ties toward A. Confirmation
reserves 544 through 607. The model seed is 90001 plus the index. Each batch
of 32 starts a separate sampling stream. The corpus uses task group 0 and
English groups 0 through 3 for training, query groups 1 through 3, diagnostics
group 4, validation group 5 and confirmation group 6. The English query bank
can overlap the teacher training distribution. Encoder, polish and veto
sequences are disjoint from one another and from scoring sequences.

## Teacher training and alignment

Each untied 933,888-parameter Transformer has 256 byte symbols, learned
positions, four residual blocks of width 128, four causal attention heads
and 384 SwiGLU neurons per block. RMSNorm has no affine gain. Batched AdamW
trains each teacher for 1,600 updates on six task sequences and two prose
sequences of 96 predictions each. The objective is 0.65 task loss with
eightfold answer weight plus 0.35 prose loss, split 60/40 between standalone
passages and prose after answers. The learning rate starts at 0.002 and
falls to 0.0007 and 0.00025 after warmup plus 1,000 and 1,400 updates.
Two preliminary batches used the first 32 seeds to inspect prose generation.
The final run retrained all seeds with supervision immediately after answers.

The first fit teacher supplies the reference. Orthogonal Procrustes aligns
the concatenated residual traces on the encoder panel. Embeddings, positions
and readout change basis together. Every projection incident on the stream
takes the inverse or forward rotation as appropriate. RMSNorm commutes with
this rotation. Inside each block the Hungarian algorithm matches centered
head contributions to the residual, followed by a value rotation and inverse
output rotation. A second assignment matches centered SwiGLU profiles.
The ratio of reference and source activation norms scales each up column,
with reciprocal scaling of the down row. Scaling the SiLU gate would change
the function because SiLU is nonhomogeneous. These changes preserve later
residuals, allowing reuse of the initial traces. The twin test checks five
clones at both precisions, recovers planted symmetries and compares averages.
On Modal CPU the largest change was 3.69e-14 in FP64 and 4.30e-6 in FP32
(rounded up). At most 2.58e-7 of the original distance remained. Averaging
unaligned copies gave 0.494 and 0.498 nats of forward KL respectively.
These tolerances describe synthetic twins. The test also checks two
independent full-width initializations in FP64.

## What the compiler observes

Greedy log determinant selection on position-wise one-hot byte sequences
chooses 32 of 160 continuations per panel. At inference the only teacher
interface returns next-byte log probabilities. Square-root probabilities
at every fourth encoder position form graph tokens. True-target repair
uses the other two panels in every arm. Labels, domain IDs, scoring prompts
and target weights are unavailable to the decoder. Scoring uses a separate
teacher interface after decoding.

The package GraphTokenHypernet packs 57 square chunks into three graph
rows. It learns a dense prior and conditional rank-eight updates. Mode A
adds the output to the frozen first teacher with zero initial dense delta.
Mode B and Unpinned have zero external base and identical random graph
initialization. They add a weight regression loss to aligned or raw training
teachers respectively. Each graph trains for 1,600 updates with eight sampled
teachers, four specialist and two random task sequences plus three passages
per teacher. The losses combine teacher-forced forward KL, 0.3 times KL
over four greedy student steps and the next prediction, twice the squared
Frobenius gap between prose probability covariance matrices, and for the
two zero-base arms 0.15 times width times weight MSE. The pilot with short
contexts motivated training at the full 96 positions.

Prior bypasses modulation on the same frozen chassis. Shuffle cyclically
moves each selected trunk by one teacher, changing domain. All arms receive
the true target for a ridge readout correction with penalty 100 and a 12%
Frobenius radius, then three gradient steps confined to the down maps with
4% radii. Each proposal requires strictly lower KL on the veto panel. The
fixed chassis is a specialist. Average KL over all eight domains can conceal
weakness on its own domain or a bias in its favor.

## Frozen tests

Forward KL averages all positions of 128 task and 32 English sequences,
40 bytes each. Rows of each cost matrix are decoded models and columns are
teachers on this same panel. The report gives the full permutation, all row
minimizers including ties and signed diagonal margins. The identification
p-value is the exact uniform-permutation fixed-point tail for Hungarian
matches. A second calculation rematches within each domain and convolves
the eight exact nulls. This diagnostic separates domain recognition from
identification among seeds in a domain.

Each model generates 64 bytes greedily without constraints for all 16
specialist prompts and eight prose prefixes. Solve requires the full answer
and delimiter at the start of the generated suffix. Repetition counts
duplicate four-grams among 61 windows within each continuation. Collapse
means at most 15 distinct four-grams or a run of ten identical bytes.
Prose NLL averages 32 passages of 95 next-byte predictions each.

For confirmation, 10,000 paired draws resample eight domains and then
teachers within each sampled domain, using seed 92177. Five directional
tests share a Bonferroni family at 0.05. The reported one-sided limits
use order statistics 100 and 9,901. KL inputs are rounded to nanonats.
All gates apply at 512.

- A requires negative KL upper bounds against both Prior and Shuffle and
  global identification p below 0.0001.
- B requires a negative KL upper bound for B minus Unpinned.
- C requires positive solve lower bounds against Prior and Unpinned,
  prose NLL at most 1.02 times the teacher mean, repetition at most
  0.01 above the teacher mean and zero collapsed generations.

Fit Mode B mean KL to a times N raised to negative alpha plus c at
16, 64 and 256 only. Profile nonnegative a and c by least squares at
alpha from 0.001 to 3 in increments of 0.001. Predict 512 and solve
N* = (a / (Prior - c)) raised to (1 / alpha) when defined. Flat fits
have no identifiable exponent. Boundary solutions and distant inversions
are unreliable. Three calibration points give little evidence for a law.

## Verification and custody

Use Python 3.12, Modal 1.7.0 and the mounted dependency versions in
[workers.py](workers.py). Install the three editable project distributions
and pytest for the CPU tests. From this directory run

    python -S score_frozen.py
    sha256sum -c SHA256SUMS
    (cd stage2_scorer && sha256sum -c SHA256SUMS_STAGE2)
    pytest -q
    ruff check .
    ruff format --check .
    mypy --strict .
    python -m stage2_scorer.evaluate_heldout preflight

The development jobs were `python workers.py teachers 0 544` followed by
`python workers.py ladder 0 512`, `python prose_audit.py`, the scorer's `scratch` action and
`python freeze.py`. Use fresh separate storage for a reproduction.
Checkpoint creation is exclusive. GPU training can vary. The frozen
replay uses only the standard library, integer comparisons and decimal
curve fitting. A temporary synthetic fixture tests replay without Git
or any model generation.

The [manifest](results/dev_freeze_manifest.json) binds the open checkpoints
under `muat-refinement-vol/refinement_state/procrustes_gauge_pinning_and_teacher_scaling_law/`,
source files, mounted packages and validation outputs. The scorer binds
that manifest. Only explicit human authorization and its matching binding
digest permit confirmation. The scorer checks the dictionary and volume,
atomically claims the study, commits and rereads an exclusive lock, and
only then trains confirmation teachers. Failures after claiming consume
the attempt. Scratch and preflight never request a claim.
