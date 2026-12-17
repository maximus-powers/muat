# Held-out results for the two-block SmolLM2-360M edit

Base and all 17 eligible edits chose digit 1 on every item. Each scored 8/32. No edit changed a correct or incorrect response, so every paired lower count was zero. None met the joint criterion. The custom causal stream exceeded the open perplexity limit and was excluded before scoring.

The in-place tree reduced repetition by 4.35 percentage points but exceeded the perplexity limit. The custom tree met both retention limits, as did the custom best-of-four control. Neither improved choice accuracy. These results concern a balanced four-choice residue task with eight groups. They do not establish how these edits would perform on general reasoning tasks.

## Comparisons with Base

Each row compares one edit with the same Base predictions. The perplexity ratio must be at most 1.010. Repetition drift must be at most +1 percentage point. Retention requires both. The joint decision also requires a positive paired lower count and a unique, correct digit assignment with positive gaps within each parity group. Every assignment had positive gaps, but none mapped the four digits to 0123 in order.

| Receiver | Solver | Correct | Lower count | Assignment | PPL ratio | Repetition drift (pp) | Retention | Joint |
|---|---|---:|---:|---:|---:|---:|---|---|
| In-place | Ridge | 8/32 | 0 | 0132 | 1.050542 | -12.80 | Fail | Fail |
| In-place | Curvature | 8/32 | 0 | 0132 | 1.008169 | -18.58 | Pass | Fail |
| In-place | Curvature with projection | 8/32 | 0 | 0132 | 1.012679 | -4.35 | Fail | Fail |
| In-place | Teacher forcing | 8/32 | 0 | 0132 | 1.009871 | -7.86 | Pass | Fail |
| In-place | One shot | 8/32 | 0 | 0132 | 1.007619 | +0.00 | Pass | Fail |
| In-place | Causal stream | 8/32 | 0 | 0132 | 1.014387 | -7.86 | Fail | Fail |
| In-place | Tree | 8/32 | 0 | 0132 | 1.017783 | -4.35 | Fail | Fail |
| In-place | Four sweeps | 8/32 | 0 | 1032 | 1.043753 | -10.67 | Fail | Fail |
| In-place | Best of four | 8/32 | 0 | 0132 | 1.013396 | -19.27 | Fail | Fail |
| Custom | Ridge | 8/32 | 0 | 0132 | 1.049086 | -14.03 | Fail | Fail |
| Custom | Curvature | 8/32 | 0 | 0132 | 1.014854 | -5.39 | Fail | Fail |
| Custom | Curvature with projection | 8/32 | 0 | 0132 | 1.002263 | -1.53 | Pass | Fail |
| Custom | Teacher forcing | 8/32 | 0 | 0132 | 1.004678 | -2.32 | Pass | Fail |
| Custom | One shot | 8/32 | 0 | 0132 | 0.998704 | -2.32 | Pass | Fail |
| Custom | Tree | 8/32 | 0 | 0132 | 0.993417 | -1.53 | Pass | Fail |
| Custom | Four sweeps | 8/32 | 0 | 0132 | 1.028932 | -2.32 | Fail | Fail |
| Custom | Best of four | 8/32 | 0 | 1032 | 0.989912 | -6.67 | Pass | Fail |

The lower count is the 100th smallest of 10,000 paired bootstrap sums across eight groups. Repetition is the mean fraction of repeated four-grams in eight forced 256-token generations. It does not measure natural stopping time.

## Replay

The [paired vectors](heldout_paired_vectors.json) preserve the complete scorer export byte for byte. The [summary](heldout_summary.json) contains its summary object. The [receipt](heldout_receipt.json) records their hashes and the checks made before scoring. From the study directory, run the following command with Python 3.12.

~~~sh
python -S score_frozen.py --replay results/heldout_paired_vectors.json \
  --human-authorization "$(python -S -c 'import json; print(json.load(open("results/heldout_paired_vectors.json"))["reservation"]["human"])')"
~~~
