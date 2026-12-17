# Evaluation protocol

## Prior exposure and custody

The first reservation, `upstream_v1`, completed GSM8K-CoT on the unmodified
Qwen2.5-1.5B base model. In the four-shot MATH-500 call, LightEval 0.13.0
attempted to concatenate a list containing the end-of-sequence token with
the task's tuple of stop sequences in
`TransformersModel._padded_greedy_until`. The resulting TypeError occurred
before generation. No edited checkpoint reached reserved evaluation.
That reservation stays spent. Its approval, claim, lock and partial output
remain in place for audit.

The [previous freeze](upstream_v1/dev_freeze_manifest.json) identifies the
twelve captures and 66 exported files reused by `upstream_v2`. The two
versions have separate custody keys. The new evaluation reads the original
artifacts and writes only under its own key. Reloading the volume and
checking each SHA-256 digest covered 29,002,069,967 bytes. No weights,
projection parameters, fit items or calibration items changed.

## Sampling and screening

For each task separately, exclude both panels in the [previous
split](upstream_v1/splits.json). Order the remaining even indices by the
SHA-256 digest of the UTF-8 string `upstream_v2/{task}/{index}`. Process
GSM8K-CoT first. Test each candidate question against the four fixed
banks and all accepted questions. Take the first 16 accepted examples
per task for development and the next 32 for reservation. The [draw
code](cone_eval/draw.py) uses no evaluation scores or reserved solutions.

A [preliminary draw](results/lexical_draw.json) passed lexical screening
but had [two shared token eight-grams](results/lexical_draw_semantic.json)
for each of four tokenizer checks. Before scoring, we added an eight-gram
exclusion during sampling and repeated the draw in the same order.
The [final panels](splits.json) have zero index overlap with either prior
panel or with one another within each benchmark.

Before freezing, we extended screening to compare reserved questions
with both previous panels by text as well as by index. The [first
comparison](results/before_cross_version.json) found nine shared token
eight-grams per tokenizer against the prior reserved panel. Lexical
cosines reached 0.5279 and 0.7484 against the prior open and reserved
panels. With every [open item](results/before_cross_screen.json) fixed,
we applied the same lexical and token exclusions to previous questions
when selecting reserved items. The same hash ordering replaced two
GSM8K-CoT items and seven MATH-500 items. No reserved answer or model
prediction entered this selection.

The [final comparison](results/cross_version.json) checked 2,048 pairs
against the previous open panel and 4,096 against the previous reserved
panel. All collision counts were zero. Maximum lexical cosines were
0.4825 and 0.4987, and maximum dense cosines were 0.6500 and 0.6836,
respectively. Freezing requires both comparisons to pass.

Apply exact, word n-gram, 50-character, syntax and hashed lexical cosine
checks at the original lexical cutoff of 0.50. Independently compare all
15 bank pairs using mean-pooled MiniLM embeddings at the preregistered
0.85 cutoff. A single collision or a cosine at or above its cutoff fails
the corresponding screen. The [CPU report](results/semantic.json) records
the maxima and the token eight-gram checks. These are diagnostics for
overlap within this study. They cannot establish absence from pretraining.

The original two public canaries remain separate from both new panels.
They are question 378 of GSM8K and problem 414 of MATH-500. Replace
Lindsay with Marissa and the variable a with b, respectively. Subtract
the renamed question's mean bottom 20% token log probability from the
original's. Only a gap strictly below 2.0 passes. Compute these decisions
before any claim. An edit requires passes by its own checkpoint, its
base and instruction references and both endpoints of the 32B contrast.
The seven and fourteen billion parameter models in the scale span lack
independent canary measurements. One pair per task gives limited evidence.

A [CPU replay](results/mink_replay.json) of the archived token log
probabilities determined eligibility before open scoring. A separate
[CPU measurement](results/mink.json) from the same weights began before
that replay and finished after GSM8K-CoT scoring. The gaps differ
numerically. For example, the 32B base MATH-500 gap was 2.0198 in the
replay and 2.1327 in the new measurement. We did not resolve the source
of this difference. The same 15 of 16 cells passed in both computations.
Freezing requires agreement on all decisions.

## Scoring and interpretation

Use the same evaluator function in both stages. GSM8K-CoT uses lm-eval
0.4.13, eight examples, native chat rendering for instruction models and
flexible exact match. For MATH-500 use the LightEval 0.13.0 vLLM command
with the unmodified upstream prompt, stop behavior and pass-at-one metric.
The task configuration selects the pinned rows and generation budget.
For base checkpoints it supplies the four published Minerva demonstrations
in order. For instruction checkpoints it supplies no examples and enables
the native chat template. LightEval 0.13.0 expresses this choice through
`override_chat_template`. Both upstream commands request 1,536 generation tokens. On the 3B base
GSM8K-CoT run, Transformers reported that the exported setting of 2,048
new tokens took precedence over the calculated maximum length. We kept
the same checkpoint and command for both stages. The requested budget
is therefore not a verified hard cap for GSM8K-CoT.

LightEval treats an absolute model name as a cache path. An initial
compatibility check on prior open examples stopped at the read-only
mount before evaluation. The evaluator now copies only the verified
export files to temporary storage, checks their hashes again and
discards the local cache with that copy. The source export stays intact.
Each receipt binds the input rows, checkpoint, command, process log,
per-item output and aggregate result. No local answer grader is used.

The development sanity checks use 10% for GSM8K-CoT and 1% for MATH-500.
For reserved results, let p be the corresponding open stock score and
n the reserved sample size. Record the smaller of the development floor,
0.65 p and p minus 3.5 times the square root of p(1-p)/n, clipped at
zero. Flag results below this value only after all eligible cells finish.
This descriptive check cannot stop a run, change eligibility or select a
different checkpoint. The small panels support a pipeline check and a
paired comparison against the corresponding base at each scale.
