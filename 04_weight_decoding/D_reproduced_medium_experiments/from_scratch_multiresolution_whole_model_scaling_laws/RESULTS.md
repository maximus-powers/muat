# Open development measurements

The untrained controls below use zero copied base checkpoint tensors.
A dash means no measurement. An absent task contributes neither a success
nor a failure. The panels are small and have no confirmatory status.

## Upstream tasks

Entries are correct items over scored items. Code scores require both
the base and additional tests. Each contrast uses the same task IDs.
The condition rows compare a code target, math target, midpoint and
constant mean. The Mamba rows score the generated Transformers.

| Print | MMLU-Pro | BBH | Minerva | GSM8K | IFEval | MATH-500 | HumanEval+ | MBPP+ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dense-16 | 0/12 | 4/12 | 0/14 | 0/12 | 2/12 | 0/12 | 0/12 | 0/12 |
| dense-24 | - | 2/12 | - | - | - | - | - | - |
| dense-32 | - | 4/12 | - | - | - | - | - | - |
| dense-48 | - | 5/12 | - | - | - | - | - | - |
| dense-64 | - | 3/12 | - | - | - | - | - | - |
| dense-80 | - | 3/12 | - | - | - | - | - | - |
| dense-96 | - | 3/12 | - | - | - | - | - | - |
| circuit-16 | 0/12 | 4/12 | 0/14 | 0/12 | 2/12 | 0/12 | 0/12 | 0/12 |
| circuit-24 | - | 2/12 | - | - | - | - | - | - |
| circuit-32 | - | 4/12 | - | - | - | - | - | - |
| circuit-48 | - | 5/12 | - | - | - | - | - | - |
| circuit-64 | - | 3/12 | - | - | - | - | - | - |
| circuit-80 | - | 3/12 | - | - | - | - | - | - |
| circuit-96 | - | 3/12 | - | - | - | - | - | - |
| mamba-1.4b | 0/12 | 4/12 | 0/14 | 0/12 | 1/12 | 0/12 | 0/12 | 0/12 |
| mamba-2.8b | 0/12 | 3/12 | 0/14 | 0/12 | 2/12 | 0/12 | 0/12 | 0/12 |
| condition-code | 0/12 | 4/12 | 0/14 | 0/12 | 2/12 | 0/12 | 0/12 | 0/12 |
| condition-math | 0/12 | 4/12 | 0/14 | 0/12 | 0/12 | 0/12 | 0/12 | 0/12 |
| condition-pareto | 0/12 | 4/12 | 0/14 | 0/12 | 2/12 | 0/12 | 0/12 | 0/12 |
| condition-mean | 0/12 | 4/12 | 0/14 | 0/12 | 2/12 | 0/12 | 0/12 | 0/12 |

## Generation

Each retention record uses 128 passages and 13,854 suffix tokens.
Repetition is the mean fraction of repeated token four-grams.
Recall counts successful next-token retrievals at eight offsets.
See [scoreboard.json](scoreboard.json) for unrounded values and
offset-specific results.

| Print | Parameters | Prose PPL | Natural stops | Repetition | Recall |
| --- | --- | --- | --- | --- | --- |
| dense-16 | 504,423,424 | 199,733.142 | 0/128 | 0.998035 | 0/32 |
| dense-24 | 600,921,088 | 225,570.811 | 0/128 | 0.998035 | 0/32 |
| dense-32 | 697,418,752 | 189,869.669 | 0/128 | 0.998035 | 0/32 |
| dense-48 | 890,414,080 | 167,999.749 | 0/128 | 0.998035 | 0/32 |
| dense-64 | 1,083,409,408 | 192,417.382 | 0/128 | 0.998035 | 0/32 |
| dense-80 | 1,276,404,736 | 172,031.367 | 0/128 | 0.998035 | 0/32 |
| dense-96 | 1,469,400,064 | 218,485.799 | 0/128 | 0.998035 | 0/32 |
| circuit-16 | 510,772,224 | 199,762.415 | 0/128 | 0.998035 | 0/32 |
| circuit-24 | 610,444,288 | 225,667.527 | 0/128 | 0.998035 | 0/32 |
| circuit-32 | 710,116,352 | 189,971.659 | 0/128 | 0.998035 | 0/32 |
| circuit-48 | 909,460,480 | 167,954.285 | 0/128 | 0.998035 | 0/32 |
| circuit-64 | 1,108,804,608 | 192,319.853 | 0/128 | 0.998035 | 0/32 |
| circuit-80 | 1,308,148,736 | 171,948.346 | 0/128 | 0.998035 | 0/32 |
| circuit-96 | 1,507,492,864 | 218,669.031 | 0/128 | 0.998035 | 0/32 |
| mamba-1.4b | 510,772,224 | 499,350.093 | 0/128 | 0.998035 | 0/32 |
| mamba-2.8b | 510,772,224 | 19,680,901.274 | 0/128 | 0.998035 | 0/32 |
| condition-code | 510,772,224 | 231,826.363 | 0/128 | 0.998035 | 0/32 |
| condition-math | 510,772,224 | 208,322.964 | 0/128 | 0.998035 | 0/32 |
| condition-pareto | 510,772,224 | 216,577.621 | 0/128 | 0.998035 | 0/32 |
| condition-mean | 510,772,224 | 359,709.049 | 0/128 | 0.998035 | 0/32 |

## Recurrent targets

Entropy is in nats. Both models see the same 128 prompt strings through
their own tokenizers. The printed weights were measured before conversion.

| Target size | Mean target entropy | Mean print entropy | Mean absolute error |
| --- | --- | --- | --- |
| 1.4b | 4.581640 | 10.622245 | 6.040604 |
| 2.8b | 1.628580 | 5.411613 | 3.783033 |

## Lexical sketch

One fixed dense print supplies all embedding and output rows. The
accumulator holds 8,396,800 bytes of sufficient statistics.

| Draws | Distinct IDs | Participation ratio | Peak RSS in KiB |
| --- | --- | --- | --- |
| 256 | 256 | 4.02755 | 4,604,260 |
| 4,096 | 4,052 | 3.94675 | 4,642,980 |
| 65,536 | 53,292 | 3.91338 | 4,642,980 |
| 262,144 | 124,956 | 3.91300 | 4,642,980 |
| 1,048,576 | 151,935 | 3.91168 | 4,642,980 |

## Coverage

The maximum overlap of completed jobs was 10.
Counts are based on the logged process start and finish times.
Checkpoint digests and per-suite eligible lineage counts are in the
machine-readable scoreboard.
