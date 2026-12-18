# Placement and routing on the open panels

Incomplete development comparison with 38 of 216 circuit conditions
and two stock receivers. **Stage 2 remains sealed.** No reserved
scores or worker outputs enter this report.

## Stock check

The initial 1.5B IFEval result is 8/24 (33.33%). Its 3.5 standard
error floor is 33.68%. This fails the prespecified check. The other
11 reference cells pass. In a separate 64-prompt diagnostic, the
1.5B and 3B models score 23/64 and 33/64. The original panel stays
in every comparison. Treat all differences as exploratory.

## Checkpoints and activity

CPU tensor inspection covered all 72 exports. All receiver tensors
matched the prescribed dense or shared path, every sink was zero,
and every real expert had nonzero gate, up and down projections.
Every recorded fit token activated eight real experts. The same
pattern did not carry over to the selection bank. For example, the
1.5B, width 256, high-placement live sink router used 0.83 million
nonzero expert FLOPs per selection token and 11.75 million per
calibration dialogue token. This reverses the intended ordering.

| Receiver | Atom width | Expert bytes per checkpoint | Checkpoints |
|---|---:|---:|---:|
| 1.5B | 256 | 1,585,446,912 | 18 |
| 1.5B | 512 | 3,170,893,824 | 18 |
| 3B | 256 | 2,717,908,992 | 18 |
| 3B | 512 | 5,435,817,984 | 18 |

## Item counts and routing

Read each circuit name as receiver, atom width, placement, routing
and compute policy. Numeric placements are seeded random masks.
MATH-500, GSM8K, ARC-Challenge, strict IFEval, HumanEval+ and MBPP+
each have 24 items. Code successes require both base and extended
passes for the same task. EOS counts natural stops out of 128.
Rep is duplicate token four-grams in percent. PPL uses prose.
MI is adjacent-depth mutual information in nats. Churn is a percent.
Values slightly below zero due to entropy subtraction display as zero.
The manifest keeps unrounded values.
Select and chat are millions of incremental nonzero expert FLOPs
per token on selection trajectories and calibration prompts.

| Arm | MATH | GSM | ARC | IF | HE+ | MB+ | EOS | Rep | PPL | MI | Churn | Select | Chat |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.5B | 17 | 16 | 10 | 8 | 9 | 12 | 128 | 0.583 | 19.266 | n/a | n/a | 0 | 0 |
| 3B | 16 | 16 | 10 | 13 | 13 | 15 | 128 | 0.963 | 17.859 | n/a | n/a | 0 | 0 |
| 1.5B-256-4402-live-sink | 15 | 16 | 10 | 9 | 9 | 13 | 128 | 0.639 | 19.303 | 0.02604 | 8.929 | 8.534 | 20.594 |
| 1.5B-256-high-independent-fixed | 14 | 15 | 10 | 10 | 9 | 13 | 128 | 0.564 | 19.282 | 0.00000 | 0.000 | 11.796 | 11.796 |
| 1.5B-256-high-independent-random | 15 | 15 | 10 | 9 | 9 | 12 | 128 | 0.717 | 19.281 | 0.00055 | 4.762 | 10.985 | 11.030 |
| 1.5B-256-high-independent-sink | 14 | 16 | 9 | 9 | 9 | 14 | 128 | 0.626 | 19.311 | 0.02829 | 5.208 | 1.309 | 11.081 |
| 1.5B-256-high-live-fixed | 16 | 15 | 10 | 9 | 9 | 14 | 128 | 0.596 | 19.278 | 0.00000 | 0.000 | 11.796 | 11.796 |
| 1.5B-256-high-live-random | 16 | 16 | 10 | 8 | 9 | 13 | 128 | 0.556 | 19.270 | 0.00125 | 5.283 | 11.465 | 11.758 |
| 1.5B-256-high-live-sink | 15 | 15 | 10 | 10 | 10 | 13 | 128 | 0.578 | 19.276 | 0.01479 | 4.464 | 0.829 | 11.748 |
| 1.5B-256-high-momentum-fixed | 15 | 15 | 10 | 10 | 9 | 13 | 128 | 0.591 | 19.275 | 0.00000 | 0.000 | 7.078 | 7.078 |
| 1.5B-256-high-momentum-random | 18 | 15 | 10 | 9 | 9 | 14 | 128 | 0.555 | 19.269 | 0.00045 | 2.679 | 5.990 | 6.945 |
| 1.5B-256-high-momentum-sink | 16 | 16 | 10 | 9 | 9 | 12 | 128 | 0.594 | 19.282 | 0.00633 | 2.307 | 0.387 | 6.885 |
| 1.5B-256-low-live-fixed | 16 | 15 | 9 | 8 | 9 | 12 | 128 | 0.571 | 19.284 | 0.00000 | 0.000 | 21.234 | 21.234 |
| 1.5B-256-low-live-random | 16 | 15 | 10 | 10 | 9 | 13 | 128 | 0.593 | 19.310 | 0.00061 | 7.440 | 21.178 | 21.706 |
| 1.5B-256-low-live-sink | 15 | 16 | 10 | 9 | 9 | 13 | 128 | 0.655 | 19.512 | 0.02682 | 9.152 | 8.903 | 21.655 |
| 1.5B-256-uniform-live-sink | 13 | 14 | 10 | 9 | 10 | 12 | 128 | 0.632 | 19.312 | 1.44046 | 73.847 | 521.533 | 452.990 |
| 1.5B-512-4403-momentum-fixed | 16 | 16 | 10 | 9 | 9 | 12 | 128 | 0.587 | 19.258 | 0.00000 | 0.000 | 51.905 | 51.905 |
| 1.5B-512-4403-momentum-random | 17 | 15 | 10 | 9 | 9 | 12 | 128 | 0.662 | 19.276 | 0.01751 | 9.747 | 51.094 | 52.282 |
| 1.5B-512-4403-momentum-sink | 14 | 16 | 10 | 9 | 9 | 12 | 128 | 0.606 | 19.289 | 0.11915 | 10.938 | 38.818 | 52.189 |
| 1.5B-512-low-live-fixed | 17 | 15 | 10 | 9 | 9 | 13 | 128 | 0.677 | 19.281 | 0.00000 | 0.000 | 47.186 | 47.186 |
| 1.5B-512-low-live-random | 17 | 16 | 10 | 9 | 9 | 13 | 128 | 0.589 | 19.284 | 0.00090 | 8.185 | 48.181 | 49.420 |
| 1.5B-512-low-live-sink | 14 | 16 | 10 | 9 | 9 | 12 | 128 | 0.655 | 19.277 | 0.02531 | 7.664 | 24.072 | 49.398 |
| 3B-256-4401-live-fixed | 18 | 17 | 10 | 13 | 12 | 15 | 128 | 1.038 | 17.859 | 0.00000 | 0.000 | 12.583 | 12.583 |
| 3B-256-4401-live-random | 17 | 17 | 10 | 14 | 13 | 15 | 128 | 1.027 | 17.858 | 0.00015 | 2.373 | 11.010 | 11.406 |
| 3B-256-4401-live-sink | 16 | 16 | 10 | 13 | 13 | 16 | 128 | 1.015 | 17.855 | 0.00000 | 0.463 | 0.147 | 11.283 |
| 3B-256-high-independent-fixed | 16 | 15 | 10 | 12 | 12 | 15 | 128 | 1.026 | 17.801 | 0.00000 | 0.000 | 15.729 | 15.729 |
| 3B-256-high-independent-random | 17 | 16 | 10 | 12 | 13 | 15 | 128 | 0.994 | 17.877 | 0.00019 | 3.646 | 15.065 | 15.794 |
| 3B-256-high-independent-sink | 15 | 15 | 10 | 13 | 12 | 16 | 128 | 1.014 | 18.191 | 0.00575 | 2.431 | 0.885 | 15.656 |
| 3B-256-high-live-fixed | 17 | 15 | 10 | 12 | 13 | 15 | 128 | 1.026 | 17.873 | 0.00000 | 0.000 | 15.729 | 15.729 |
| 3B-256-high-live-random | 14 | 15 | 10 | 13 | 11 | 15 | 128 | 1.018 | 17.882 | 0.00021 | 3.646 | 15.901 | 16.504 |
| 3B-256-high-live-sink | 17 | 15 | 10 | 11 | 12 | 15 | 128 | 1.028 | 17.934 | 0.00940 | 3.183 | 1.622 | 16.398 |
| 3B-256-high-momentum-fixed | 15 | 15 | 10 | 12 | 11 | 15 | 128 | 1.054 | 17.852 | 0.00000 | 0.000 | 9.437 | 9.437 |
| 3B-256-high-momentum-random | 16 | 15 | 10 | 13 | 13 | 16 | 128 | 0.967 | 17.870 | 0.00010 | 2.199 | 7.717 | 8.111 |
| 3B-256-high-momentum-sink | 17 | 16 | 10 | 12 | 12 | 16 | 128 | 1.038 | 17.854 | 0.00485 | 2.315 | 1.327 | 7.971 |
| 3B-256-low-live-fixed | 17 | 16 | 10 | 12 | 10 | 15 | 128 | 1.046 | 17.856 | 0.00000 | 0.000 | 50.332 | 50.332 |
| 3B-256-low-live-random | 15 | 16 | 10 | 13 | 13 | 15 | 128 | 1.024 | 17.847 | 0.05569 | 14.699 | 52.519 | 50.895 |
| 3B-256-low-live-sink | 16 | 16 | 10 | 12 | 12 | 15 | 128 | 0.983 | 17.856 | 0.00386 | 5.498 | 20.496 | 50.922 |
| 3B-512-4401-live-sink | 16 | 15 | 10 | 13 | 11 | 15 | 128 | 1.020 | 17.857 | 0.00000 | 0.289 | 0.246 | 17.831 |
| 3B-512-high-live-sink | 14 | 16 | 10 | 13 | 12 | 15 | 128 | 1.024 | 17.928 | 0.00206 | 0.579 | 0.442 | 31.573 |
| 3B-512-low-live-sink | 19 | 15 | 10 | 11 | 13 | 15 | 128 | 1.063 | 17.863 | 0.00000 | 4.803 | 27.574 | 61.980 |

## Limitations

One canary pair per suite can miss memorization. Rare-template
sampling limits generalization. Non-benchmark reasoning traces are
short, and the fitted gates can send most unseen reasoning tokens to
sinks. Stored expert capacity does not measure actual use. Matching
expected dialogue activity does not ensure matched activity on every
suite. No timing or general capability claim follows from these data.

## Verification

- Development manifest SHA-256 `5be1cc41e26d1f6412f850bb10b85e51ee65725b0ac3b1f5f64c140dab109010`
- Scorer binding SHA-256 `b791ba768a238b9ba4a57031c201f52362c986d8e8bb8793e5d14c292ca00cef`
