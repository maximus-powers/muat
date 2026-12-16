# Co-scaling and gauge symmetry in planted residual circuits

Can extra queries compensate for a smaller decoder? Does a change of coordinates
alter a decoder when the teacher function stays fixed? This controlled study
tests Order 3 behavioral compilation and Order 4 allocation predictions for
one teacher family. It establishes no theorem or universal scaling law.

## Validation findings

At 16,384 probes and rank 128, the 16 validation teachers gave the following
mean squared errors. The paired [full matrix](results/validation.csv) includes
all 1,008 cells, forward KL, four error components and worst absolute drift.
[Teacher observations](results/validation_teachers.csv) retain all 16,128 rows.

| Parameterization | Coupled | One shot | Raw ridge | Active |
| --- | ---: | ---: | ---: | ---: |
| Canonical | 0.048033 | 0.051248 | 0.052677 | 0.047746 |
| Hidden permutation | 0.048033 | 0.051248 | 0.199152 | 0.047746 |
| LoRA basis change | 0.048033 | 0.051248 | 0.052851 | 0.047746 |
| RMSNorm rescaling | 0.048033 | 0.051248 | 0.050573 | 0.047746 |

Hidden permutation impaired the raw decoder. Neither non-compact change alone
produced comparable collapse. Much of the variation in this family resides in
the output projections, which both non-compact actions preserve. The largest
absolute validation drift was 7.11e-15 for teacher outputs and 7.07e-13 for
coupled and active predictions. These are tolerance checks. The floating-point
values can differ in their last bits. At small budgets, extra rank sometimes
increased error. The additive fit misses this interaction.

## Teacher, receiver and splits

Each input has 128 independent standard normal coordinates. The teacher adds
two successive residuals. For each layer let z be the RMS-normalized current
state times its learned gain, with epsilon 0.000001. Its residual is

    [SiLU(z W_gate) * (z W_up + (z A) B^T)] W_down.

There are 64 hidden channels, eight groups and LoRA rank eight. A shared
eight-dimensional normal code varies the two layers' input, adapter and
output matrices. The output rows decay as (1 + i/5)^(-0.65). The public
receiver concatenates two fixed 64-channel SwiGLU maps of the original input
as Z. It predicts x + ZW. The teacher supplies exact noiseless targets Y = f(x) - x.
Only the raw control reads individual teacher parameters.

The hidden action permutes neurons and then groups of eight, carrying both
input projections, B and the outgoing rows together. The LoRA action sends
(A,B) to (AG,BG^(-T)) with a random orthogonal basis and geometric singular
values spanning 1 to a sampled condition number between 10 and 100. The
RMSNorm action divides each gain by s and multiplies the corresponding rows
of both input projections and A by s, log-uniform on [0.05,20]. Each action
cancels algebraically. The combined action applies all three in order.

The [development cohort](results/development.csv) has 32 teachers with 512
evaluation rows each. The validation cohort has 16 other teachers and 1,024
rows each. The [seed ledger](results/seed_counts.csv) covers every generator
constructed inside the Stage 1 run. The fixed template and anchor panel use
separate initialization seeds. Each teacher uses offsets of 100 for probes,
200 for evaluation and 300 for gauge draws. Canonical development teachers
supply independent 16,384-query ridge targets for the affine raw hypernetwork
using the installed weight-decoding package's dual ridge solver. Development
uses leave-one-teacher-out fitting. Validation uses all 32 training pairs.
The raw control needs no deployment probes, so its rows repeat across budgets.

## Compilation and decomposition

The nine nested budgets and seven ranks are listed in the
[freeze](results/dev_freeze_manifest.json). Only FP64 Gram F = Z^T Z / P and
cross moment T = Z^T Y / P survive each probe batch. Working storage is
constant in probe count at fixed width and batch size. Active acquisition
builds binary trees of depth one with a shared 64-coordinate prefix and two
independent continuations. It queries only the leaf with larger feature
leverage z^T (sum Z^T Z + 32 H)^(-1) z. This is the receiver's write-Jacobian
leverage for Gaussian observations. Precision updates every 32 selections.
Candidate computation is additional work at matched teacher query counts.

H is the independent 1,024-row anchor Gram plus 0.2 I. F is the empirical
Gaussian Fisher per output. Coupled fitting minimizes the probe quadratic
with metric M = F + 0.055 H and cross moment T. For each half-width block
the definite generalized eigenproblem for (F_bb,H_bb) gives the right GSVD
directions. Rescaling by (eigenvalue + 0.055)^(-1/2) gives Q with Q^T M_bb Q = I.
For residual cross moment U = T_b - M_bo W_o, project out the writes and
take the top R/2 left singular vectors V of Q^T U. The exact conditional
update is QV (QV)^T U. Three alternating sweeps accept only strict decreases
in the full regularized loss. The open-loop control truncates the ordinary
ridge solution with penalty 0.055 I by SVD.

For either per-coordinate MSE or mean forward softmax KL in nats, denote
evaluation loss by L. Let O be evaluation-only least squares, O_R its best
rank-R approximation in evaluation Gram coordinates, and P_R the analogous
canonical i.i.d. probe fit with ridge 0.055 I. Every row records

    floor = L(O)
    rep   = L(O_R) - L(O)
    obs   = L(P_R) - L(O_R)
    sel   = L(actual) - L(P_R).

These telescope exactly. The evaluation oracles serve only as diagnostics.
They never supply a decoder, probes or an allocation. The observation term
depends on rank and includes regularization. Selection is signed and includes
the schedule and gauge. KL uses the same MSE projections and can have signed
increments. This identity does not identify independent causal effects.

## Cost and allocation

Equal-weight nonlinear least squares on the 63 canonical coupled validation
MSEs gives E = c0 + A P^(-beta) + B R^(-delta), with c0 at the nonnegative
boundary, A = 1.57818, B = 0.297959, beta = 0.650367, delta = 0.261082.
RMSE is 0.032501. The fit is descriptive and the floor estimate is unreliable.

The standalone dense linear algebra FLOP model is C = 70,778,880 + 235,520 P
+ 122,880 R. Count two FLOPs per multiply-add. The probe term charges both
teacher layers, the public features and both sufficient statistics. The rank
term charges the read projection, write solve and reconstruction six times.
The constant charges two generalized eigensystems at 15 h^3 each plus six
residual products, changes of basis, thin SVDs and full objective products.
The SVD convention is 4 h^2 d + 8 h^3 with h = 64 and d = 128. This model
excludes scalar nonlinearities, data generation, shared anchor setup, training
the control, evaluation and hardware overhead. Equal cost means equal modeled
dense work for independent i.i.d. compilations.

Writing a and b for the two marginal costs, equal marginal error reduction
per FLOP gives R = [B delta a / (A beta b)]^(1/(1+delta)) P^((1+beta)/(1+delta)).
The fitted relation is R = 0.216582 P^1.308691. Solve this increasing equation
on the cost line and clip at the feasible endpoints. The [frontier table](results/validation_frontier.csv)
covers the grid costs and the primary cost. Without capacity bounds the
large-budget exponents for P and R are 0.764122 and 1. With the tested rank
cap, further budget eventually goes entirely to probes.

At 96,778,240 modeled FLOPs the continuous solution is (77.0845, 63.8381).
The frozen integer test uses (77,64), (53,110) and (101,18). These off-grid
interpolations match cost exactly. The design centers rank near 64 and trades
24 probes for 46 channels in each direction. It compares the first allocation
with the equal mean of the other two. See the [scoring protocol](stage2_scorer/README.md)
for the second contrast and single-use claim.

## Reproduction

Use the pinned runtime from the manifest and the editable workspace packages.
From this directory, verification is read-only with respect to study artifacts.

```sh
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 VECLIB_MAXIMUM_THREADS=3 OPENBLAS_NUM_THREADS=3 CUDA_VISIBLE_DEVICES=""
ruff check .
ruff format --check .
python3 -m mypy --strict .
python3 -m pytest -q
python3 score_frozen.py
shasum -a 256 -c SHA256SUMS
(cd stage2_scorer && shasum -a 256 -c SHA256SUMS_STAGE2)
```

For a fresh Stage 1 reproduction in a separate copy, run `python3 run_study.py`
then `python3 protocol.py`. The latter regenerates the freeze and binding.
Compare with independently recorded digests before relying on a reproduction.
All tensors are on CPU. No network, checkpoint or accelerator is required.
