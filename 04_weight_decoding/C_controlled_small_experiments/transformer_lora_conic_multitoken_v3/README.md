# Can longer probes or more adapter mass improve held-out answers?

Study 0.5.2 compares two probe designs and two coefficient budgets on a
frozen Pythia-70m. **Against Base, the six-step design reduced disjoint
byte NLL by 0.37918, entirely from unit conversion.** Against Pos0 at cap 1,
it reduced mean loss by 1.31958 by abstaining on the other three domains.
On unit conversion itself, six-step loss was 0.05539 higher than Pos0.
Horizon and token support changed together. On disjoint domains, Pos0
at cap 1 also selected a different penalty (1 versus 0.0001).

On skill pairs, the six-step decoder at cap 1 improved three pairs but
lost 1.63553 nats per byte on parentheses plus path. Against Base, mean
byte NLL rose by 0.13561 even as teacher-forced token accuracy rose by
11.82 percentage points. No arm produced an exact answer on either panel.

At six steps, only 1 of 16 outputs changed when the cap was relaxed
from 1 (S3+S7, seed a, mass 1.00769). Relaxing the cap gave no observed
mean byte NLL gain on these reused panels. This experiment gives little
evidence about much larger *accepted* updates.

## Held-out results

NLL is the sum of natural log losses divided by UTF-8 answer bytes,
including the leading space. Token accuracy counts teacher-forced argmax
matches. Exact accuracy requires every answer token to match, without an
end-of-sequence check. Each target has 32 answers. Pairs pool bytes and
tokens across 16 examples of each component. Average seeds a and b within
each unit, then weight the four units equally. The panels stay separate.

Raw and gated columns are mean coefficient sums before and after checking
KL. The last three columns count fits out of eight. Active means raw mass
within 0.000001 of the cap. Above one means gated mass greater than
1.000001. Abstention means zero gated mass. Dots mark inapplicable entries.

### Disjoint domains

| Arm | Byte NLL | Token | Exact | Raw | Gated | Active | Above one | Abstain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 2.51969 | 37.24% | 0% | . | . | . | . | . |
| Pos0, cap 1 | 3.46009 | 27.07% | 0% | 0.7820 | 0.7820 | 4 | 0 | 0 |
| Pos0, cap 1.5 | 3.51715 | 26.35% | 0% | 1.0195 | 1.0195 | 3 | 5 | 0 |
| Six steps, cap 1 | 2.14051 | 37.60% | 0% | 0.8944 | 0.1611 | 5 | 0 | 6 |
| Six steps, cap 1.5 | 2.14051 | 37.60% | 0% | 1.1767 | 0.1611 | 4 | 0 | 6 |
| MeanProbe | 2.51969 | 37.24% | 0% | 1.5000 | 0.0000 | 8 | 0 | 8 |
| ShuffledProbe | 2.48031 | 37.04% | 0% | 1.1767 | 0.1611 | 4 | 0 | 6 |
| ProjectedBank | 2.64259 | 36.98% | 0% | . | . | . | . | . |
| CheckedLogitRidge | 3.94621 | 34.94% | 0% | . | . | . | . | . |
| ConditionalPrefix | 2.54151 | 31.47% | 0% | . | . | . | . | . |

### Opposite skill pairs

| Arm | Byte NLL | Token | Exact | Raw | Gated | Active | Above one | Abstain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 2.81516 | 18.72% | 0% | . | . | . | . | . |
| Pos0, cap 1 | 2.95177 | 24.75% | 0% | 0.7719 | 0.4694 | 2 | 0 | 3 |
| Pos0, cap 1.5 | 3.00968 | 23.98% | 0% | 0.7958 | 0.4907 | 0 | 1 | 3 |
| Six steps, cap 1 | 2.95077 | 30.54% | 0% | 0.6847 | 0.5980 | 1 | 0 | 1 |
| Six steps, cap 1.5 | 2.95181 | 30.54% | 0% | 0.6857 | 0.5990 | 0 | 1 | 1 |
| MeanProbe | 2.81516 | 18.72% | 0% | 1.2647 | 0.0000 | 0 | 0 | 8 |
| ShuffledProbe | 4.46371 | 16.77% | 0% | 0.6857 | 0.5990 | 0 | 1 | 1 |
| ProjectedBank | 2.89498 | 23.62% | 0% | . | . | . | . | . |
| CheckedLogitRidge | 3.40676 | 22.54% | 0% | . | . | . | . | . |
| ConditionalPrefix | 2.72361 | 26.45% | 0% | . | . | . | . | . |

### Paired changes in nats per byte

Negative values favor the first method. Interaction subtracts the Pos0
cap effect from the six-step cap effect. The [domain](part1_v3_results.json)
and [pair](compositional_v3_results.json) records include all seed scores,
per-unit contrasts, mass summaries and accuracy contrasts.

| Difference | Disjoint | Pairs |
| --- | ---: | ---: |
| Pos0, cap 1 minus Base | +0.94040 | +0.13661 |
| Pos0, cap 1.5 minus Base | +0.99746 | +0.19452 |
| Six steps, cap 1 minus Base | -0.37918 | +0.13561 |
| Six steps, cap 1.5 minus Base | -0.37918 | +0.13665 |
| Cap 1.5 minus 1 at Pos0 | +0.05706 | +0.05791 |
| Cap 1.5 minus 1 at six steps | 0.00000 | +0.00104 |
| Six steps minus Pos0 at cap 1 | -1.31958 | -0.00100 |
| Six steps minus Pos0 at cap 1.5 | -1.37664 | -0.05787 |
| Interaction | -0.05706 | -0.05687 |

## What changed

The [disjoint roster](../transformer_lora_synthesis/domains.py) has four
training domains with four variants each and a fifth variant for validation.
The four unseen domains are logic, CSV, lookup and unit conversion. The
[skill roster](../transformer_lora_hillclimb_v2/skills.py) has eight singles
and eight cycle edges for training. Validation pairs are (0,2), (1,3),
(4,6), (5,7). Tests pair each of 0 through 3 with its opposite at distance
four. These are balanced mixtures of two tasks. No additivity assumption
about their fitted operators is needed.

The model is EleutherAI/pythia-70m at
`a39f36b100fe8a5377810d56c3f4789b9c53ac42`. Each teacher uses the v2
CPU fitter, 48 examples, rank eight, scale 16/8, and 24 AdamW steps at
0.003 in batches of eight. Seeds start at 20261215 plus zero-based roster
index. Both panels reproduced all v2 fit hashes, seeds and original Pos0
signature hashes. The two training banks also matched exactly.

**Factor A changes horizon and token support together.** Pos0 observes
only the next token of each of the same 64 prompts on the original Base
top 32. Six steps uses a fixed greedy Base continuation, conditioning on
zero through five of its tokens. Each of 384 positions retains the 32
tokens with highest maximum probability across Base and the 16 training
teachers. Each [domain grid](part1_grid.json) and [pair grid](compositional_grid.json)
was written before fitting validation teachers. No evaluation text enters
grid construction. Each signature uses natural log probabilities for the
32 active tokens and the pooled remaining mass, normalized together in
float64. Each row uses its own features throughout fitting, selection and
checking. The two raw KL scales have different supports.

**Factor B changes the permitted sum of nonnegative weights.** With
`P = 33 times positions`, each column of D is a finite operator secant
`phi(update_k) - phi(Base)`. The [solver](secants.py) minimizes

```text
||D w - (phi(target) - phi(Base))||^2 / P + lambda ||w||^2
subject to w >= 0 and sum(w) <= M.
```

There is no intercept, feature rescaling or learned gate. The float64
active-set solve adds an unpenalized slack for unused mass and checks KKT
residuals at tolerance 1e-10. Emission mixes full scaled BA matrices for
final-block Q, V and MLP output, then casts to float32. Each cell compares
the full candidate with exact Base by mean grouped KL from the observed
target to the prediction, including the residual. Base wins whenever
candidate KL is at least Base KL minus 1e-12. **This safeguards observed
probe KL only. It offers no held-out answer-loss guarantee.** For example,
on skill pairs the relaxed six-step arm reduced mean probe KL from 2.03350
to 1.25552 while increasing answer loss.

Each panel and cell minimizes mean post-check probe KL over four validation
teachers, breaking ties by smaller cap then smaller penalty. Penalties are
0.0001, 0.001, 0.01, 0.1, 1 and 10. The fixed cap is 1. The other column
searches 1.5, 2, 2.5, 3 and 4. All relaxed cells selected 1.5. Both
six-step cells selected 0.0001 on domains and 10 on pairs. Pos0 selected
0.0001 except for cap 1 on domains, where it selected 1. That contrast
includes the effect of retuning the penalty.

MeanProbe uses the arithmetic mean of the 16 training distributions.
ShuffledProbe takes the next held-out unit cyclically at the same seed.
Both use the selected relaxed six-step solver and check KL against the
assigned signal. MeanProbe abstained everywhere. The shuffled control
preserves the multiset of updates and changes their assignment.

## Finite separation

For every non-test pair, divide target distance by the RMS difference of
the two grouped log signatures (2,112 or 12,672 coordinates). The largest
ratio is the finite lower bound L_min at epsilon zero. The first target is
the joint Frobenius distance across the three full updates. The second
is RMS distance across the same four validation byte NLLs per teacher.
The [diagnostic](diagnostics.py) imports the shared Gate 1 function
`separation` as `evaluate_probe_separation`. A positive target gap with
probe RMS at or below 1e-12 gives math.inf, serialized as "Infinity".
There were no violations. [Pairwise distances and profiles](probe_separation_lmin.json)
preserve the common targets for both budgets.

| Panel and adapters | Operator, 64 | Operator, 384 | NLL, 64 | NLL, 384 |
| --- | ---: | ---: | ---: | ---: |
| Disjoint, 16 train | 2.50111 | 1.47382 | 0.59117 | 0.33400 |
| Disjoint, 20 train and validation | 3.24039 | 2.08193 | 1.01424 | 0.44779 |
| Pairs, 16 train | 2.77610 | 0.87381 | 0.82445 | 0.49775 |
| Pairs, 20 train and validation | 2.77610 | 1.34730 | 1.04715 | 0.53503 |

Lower finite bounds on these observed adapters do not establish general
recovery. Each panel has just four independent test units, and both panels
were previously evaluated in v2. The results describe these tasks and seeds.

## Three notes on the v2 comparisons

1. **ProjectedBank** uses the exact coefficients and step chosen for the
   unprojected bank. It does not repeat the KL check after projection.
   The original softmax forces unit mass, which still allows cancellation
   between operators. Distinct coefficient hashes can represent nearly
   identical predictions.
2. **CheckedLogitRidge** uses derivatives at zero, signed coefficients,
   an L2 norm cap and a damping grid. Those Jacobian columns differ from
   finite-step secants. Its controls choose steps on assigned signals and
   report KL against the recipient. The v3 control logs use assigned KL.
   The v2 primary ridge-minus-Base losses were +1.42652 and +0.59160.
3. **ConditionalPrefix** predicts four input embeddings. It is a behavioral
   reference outside the adapter family. The paired CPU scores here come
   from v2 at `b716cdce`. Earlier 0.5.0 scores used separate fits and
   full-vocabulary functional training. They cannot isolate a hardware or
   loss effect. No v2 reference is a column of the factorial.

## Evidence and replay

The [domain](part1_v3_val_manifest.json) and [pair](compositional_v3_val_manifest.json)
validation records precede their respective test fits. The
[emissions manifest](emissions_v3_manifest.json) stores raw coefficients,
decisions, source hashes and every final operator digest. Zero decisions
use 16 zeros. The v2 archives supply only the verified training factors
for reconstruction. The scorer checked both panels against Git commit
`fd569513aea472c2b075b0678e83f866425c9f4c` before constructing test
examples. It verified v2 results against Git and reproduced each Base score
exactly before importing the three paired references.

From the repository root, use the recorded environment and four CPU threads.
To rerun emission, use a separate copy with the generated records absent.
Commit both grids, both validation manifests, all sources and the emissions
manifest together before scoring. For score-only replay retain that history
and omit the two result files and separation output. Writes are exclusive.

```sh
study=03_weight_decoding/C_controlled_small_experiments/transformer_lora_conic_multitoken_v3
export PYTHONPATH="$PWD:$PWD/03_weight_decoding/weight-decoding/src:$PWD/03_weight_decoding:$PWD/tooling"
python -B "$study/run.py" emit
# Commit the frozen inputs here.
python -B "$study/run.py" score
```

Each stage verifies the pinned SafeTensors download, checks the 25 GiB
floor and deletes its private cache on exit. Numerical replay depends on
the CPU backend. Run `shasum -a 256 -c SHA256SUMS` in this directory to
verify the published files.
