# Held-out functional Meta-KL results

**0 of 3 targets passed.** The experiment did not establish that adding
relational losses improved S1 top-one agreement over terminal alignment
alone for these nonzero transfers from SSM and MoE teachers to dense models.

| Target | Lower bound | Strict matches | Global gap | Within-species gap | Decision |
| --- | ---: | ---: | ---: | ---: | --- |
| Edit | 0 | 1/6 | 293,374 | 48,093,378 | Fail |
| Compile | 0 | 1/6 | 96,977 | 237,883 | Fail |
| Unseen sharing | 0 | 1/6 | 425,636 | 176,310 | Fail |

The [held-out summary](heldout_summary.json) gives a paired bootstrap lower
bound of zero on the difference in agreement counts for each target. The
gate required a positive bound. Only one of six models per target strictly
preferred its own teacher, and all six were required. Positive assignment
gaps show that the best assignments were unique in both comparisons.

## Zero-edit boundary

A separate synthetic zero-edit check before confirmation measured exactly
0.0 drift for S0. S1 and S2 refine the output even when the requested
change is zero. Without a zero-delta bypass, their measured drifts were
0.004798 and 0.012535, respectively. Exact identity at zero therefore
holds for S0 only in this check.
