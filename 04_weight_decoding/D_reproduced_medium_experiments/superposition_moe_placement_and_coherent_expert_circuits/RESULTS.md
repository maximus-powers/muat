# Placement and routing on the open panels

Incomplete development comparison with 3 of 216 circuit conditions
and two stock receivers. **Stage 2 remains sealed.** No reserved
scores or worker outputs enter this report.

## Stock check

The initial 1.5B IFEval result is 8/24 (33.33%). Its 3.5 standard
error floor is 33.68%. This fails the prespecified check. The other
11 reference cells pass. In a separate 64-prompt diagnostic, the
1.5B and 3B models score 23/64 and 33/64. The original panel stays
in every comparison. Treat all differences as exploratory.

## Item counts and routing

Read each circuit name as receiver, atom width, placement, routing
and compute policy. Numeric placements are seeded random masks.
MATH-500, GSM8K, ARC-Challenge, strict IFEval, HumanEval+ and MBPP+
each have 24 items. Code successes require both base and extended
passes for the same task. EOS counts natural stops out of 128.
Rep is duplicate token four-grams in percent. PPL uses prose.
MI is adjacent-depth mutual information in nats. Churn is a percent.
Select and chat are millions of incremental nonzero expert FLOPs
per token on selection trajectories and calibration prompts.

| Arm | MATH | GSM | ARC | IF | HE+ | MB+ | EOS | Rep | PPL | MI | Churn | Select | Chat |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.5B | 17 | 16 | 10 | 8 | 9 | 12 | 128 | 0.583 | 19.266 | n/a | n/a | 0 | 0 |
| 3B | 16 | 16 | 10 | 13 | 13 | 15 | 128 | 0.963 | 17.859 | n/a | n/a | 0 | 0 |
| 1.5B-256-high-live-fixed | 16 | 15 | 10 | 9 | 9 | 14 | 128 | 0.596 | 19.278 | 0.00000 | 0.000 | 11.796 | 11.796 |
| 1.5B-256-high-live-random | 16 | 16 | 10 | 8 | 9 | 13 | 128 | 0.556 | 19.270 | 0.00125 | 5.283 | 11.465 | 11.758 |
| 1.5B-256-high-live-sink | 15 | 15 | 10 | 10 | 10 | 13 | 128 | 0.578 | 19.276 | 0.01479 | 4.464 | 0.829 | 11.748 |

## Limitations

One canary pair per suite can miss memorization. Rare-template
sampling limits generalization. Non-benchmark reasoning traces are
short, and the fitted gates can send most unseen reasoning tokens to
sinks. Stored expert capacity does not measure actual use. Matching
expected dialogue activity does not ensure matched activity on every
suite. No timing or general capability claim follows from these data.

## Verification

- Development manifest SHA-256 `f0aaea191d087294a06bad29bbbb8719b834b1d82daef110c6cd0687e7118f56`
- Scorer binding SHA-256 `49e97c2582039e6324e4a5c7313db325825a1ddb6c045975b3345d7cba471b97`
