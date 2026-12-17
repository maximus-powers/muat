# Screening and pool size on held-out arithmetic questions

The screened router answered 44 of 128 questions correctly at 500 repositories and 44 at 1,000. The paired change was +0 [0, 0] items.
At 1,000 repositories, screening changed the score by +0 [0, 0] items compared with unscreened routing.
The router scored three fewer correct answers with screening at 100 repositories. From 300 onward, its score was unchanged by screening and trailed the best screened single donor by 11 items. These comparisons concern one fixed roster order and one panel.

## Pool size and correct answers

| Repositories | Measured | Screened pool | Unscreened | Order only | Min-K only | Best screened single | Screened router | Change from prior prefix [95% interval] |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 29 | 27 | 36 | 33 | 36 | 33 | 33 | - |
| 300 | 80 | 77 | 44 | 44 | 44 | 55 | 44 | +11 [5, 17] |
| 500 | 119 | 115 | 44 | 44 | 44 | 55 | 44 | +0 [0, 0] |
| 1,000 | 237 | 225 | 44 | 44 | 44 | 55 | 44 | +0 [0, 0] |

At 1,000 repositories the screened router differed from the best screened single by -11 [-24, 3] items. Intervals use 10,000 paired resamples stratified by operation, holding model selection fixed. They omit uncertainty from donor sampling and shared ancestry.

## Coverage and controls

The panel included 119 open donors and 118 of 120 eligible reserved donors. The reserved cohort met the minimum of 50 measured donors and recorded 0 infrastructure failures against a limit of 12.

| Screen | Planted exposures detected | Unmodified donors flagged |
| --- | ---: | ---: |
| Order | 237/237 | 12/237 |
| Min-K with renamed twin | 237/237 | 0/237 |
| Residual | 0/237 | 0/237 |
| Union | 237/237 | 12/237 |

The union missed the joint targets of at least 95% recall and at most 5% false alarms. The union detected all 237 planted exposures but flagged 12 of 237 unmodified donors (5.063%). The 5% limit allows at most 11 false alarms at this sample size. Min-K with the renamed twin detected every planted exposure without any false alarms. These controls measure sensitivity to a planted intervention. Actual training membership remains unknown.

## Timing and replay

Across 187 adapter swaps, the median was 33.3 ms and the maximum was 297.4 ms. 0 swaps took at least 500 ms. The probe gate had a median of 61.1 ms and a maximum of 260.1 ms. 5 of 237 timings reached or exceeded 100 ms.

The paired vectors file preserves the complete scorer output byte for byte. The summary and this report derive from those measurements. The export receipt records provenance and file digests. Run the following command from the study directory.

```sh
python -S score_frozen.py --replay results/heldout_paired_vectors.json
```
