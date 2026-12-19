# Whole-model printing protocol

## Scope and evidence

This is a development record. The experiment asks whether the output of
a weight generator can stand alone when there is no base checkpoint.
A randomly initialized generator provides a measurable floor. Scores on
a forced-choice task can exceed zero even when generation degenerates.
There is one seed per design. The small open panels support diagnostics
only. No model was selected for confirmation.

The code uses weight-decoding 1.1.0 at commit
`759a208a08e502a9473e563265b8e640ea4248f8`. The canonical JSON map of
115 source paths to SHA-256 values is in [packages.json](packages.json).
No checkpoint in this record contains a fitted hypernetwork. No language
model optimization or reinforcement learning was run. The tokenizer
artifacts are from the 3B Qwen development cache. Model weights are
generated independently of that checkpoint. Padded vocabulary size
is 152064. Some output IDs need not have a printable string.

## Controls

- The blank control uses the package's `blank_init_floor` initialization.
  It emits a model from a fresh random decoder and a zero latent. This is
  a structured random initialization. Different depths do not share all
  random draws.
- The dense and circuit controls use 16, 24, 32, 48, 64, 80 or 96 layers,
  width 1024, 16 query heads, four key/value groups, SwiGLU width 3072
  and rotary base 10000. Dense export converts interleaved rotary pairs to
  split halves, transposes output projection weights, zeros the three
  absent projection biases, checks relative logit error on six tokens
  before bfloat16 conversion and calls Hugging Face `save_pretrained`.
  The circuit export uses the package's native tensor layout, a saved
  configuration and safetensors. Even layers are dense. Odd layers use
  16 experts of rank 16, two selected addresses and zero momentum.
- The four fingerprint contrasts hold printer seed 51, geometry and the
  empty retrieval bank fixed. [conditioning.py](conditioning.py) pools
  each measured fit coordinate vector into 128 contiguous means and
  scales each coordinate by its root mean square over 36 causal text
  donors. The two target vectors are the 7B instruction-tuned Qwen2.5
  Coder and Math fingerprints. The balanced vector is their arithmetic
  midpoint. The constant control replaces the midpoint with the fit mean.
  A midpoint has no guarantee of Pareto optimality. These are input
  contrasts in an untrained printer. A distinct output hash alone cannot
  establish functional specialization.
- The recurrent targets are state-spaces/mamba-1.4b-hf and
  state-spaces/mamba-2.8b-hf, pinned and checked against atlas shard hashes.
  Both belong to held-out atlas components absent from fit. The model
  type and tensor names are checked for attention. On each of 128
  synthetic archive prompts the target returns next-token entropy in
  nats. The standardized entropy vector is the only behavioral input
  to the same randomly initialized circuit printer. Source weights
  are never passed to the printer. The target and printer run in the
  same process, so isolation is by interface. Raw entropy comparison
  uses the in-memory float32 print before export and different vocabulary
  sizes. It cannot establish distributional equivalence or task transfer.

## Measurements

All benchmark inputs are open development rows. [splits_manifest.json](splits_manifest.json)
lists the explicit item IDs. Seven suites reuse the existing selection
panel with its Arrow projections and task IDs. GSM8K uses test indices
0 through 11 at revision `740312add88f781978c0658806c59bc2815b9866`.
The complete GSM8K dataset is cached for native few-shot selection.
No confirmation split was drawn or scored.

| Package | Native statistic |
| --- | --- |
| lm_eval 0.4.13 | MMLU-Pro exact match, BBH normalized accuracy, Minerva math verification, GSM8K strict exact match, IFEval strict prompt accuracy |
| LightEval 0.13.0 | MATH-500 pass at one using the existing question filter, upstream task and metric |
| EvalPlus 0.3.1 | Greedy HumanEval+ and MBPP+ pass at one requiring both native test statuses to pass |

All three run via vLLM 0.10.1.1 in pinned offline images. The evaluation
packages are used as installed. The only plugin supplied is the package
model registration. The recorded command, image ID, installed package
manifest digest, item scores and artifact hashes accompany each result.
Aggregates count individual selected items. No missing task is imputed.
The eight 16-layer prints have the eight-task development panel. The
other depths have BBH, retention and induction only. BBH was added to
the deeper controls after inspecting the 16-layer floor. This is an
exploratory comparison.

For each model, 128 WikiText-2 raw validation passages are selected in
source order at revision `b08601e04326c79dfdd32d625aee71d232d685c3`.
Admit 85 to 160 words, excluding equals signs and unknown placeholders.
Give the first 30 words as a continuation prompt. Score the remaining
text independently, skipping its first token. Pool all suffix token
log probabilities before exponentiating the negative mean. Greedy
generation uses a 512-token cap and stop IDs 151645 and 151643. Validate
the full token witness with the package. An EOS at the cap with a length
finish counts as a length stop. Remove any terminal EOS before calculating
one minus distinct over total four-grams. Average over passages, using zero
for fewer than four tokens.

Induction trials draw distinct token IDs without replacement from
[1000, 140000), append the initial pair, and test the next greedy token
against the original third token. Four trials per offset share the same
deterministic prompt stream across models. The offsets double from 64 to
8192. These are mechanistic probes, outside the benchmark aggregates.

The lexical diagnostic samples IDs uniformly with replacement from the
padded vocabulary of the fixed 16-layer dense print. It accumulates a
float64 embedding Gram matrix and the cross moment against the matched
input-output dot product. Participation ratio is squared trace divided
by squared Frobenius norm. Token budgets are nested. Process peak RSS
includes libraries, weight access and workspace. This diagnostic does
not change weights or measure the effect of more printing probes.

## Limits on certification

The four catalogue shards contain 115060 fit, 22390 validation and
22550 held-out records. [atlas.py](atlas.py) joins all 48 clean donor
identities to fit by revision and component. It checks direct screen
records and constructs admissible address blocks with the package router.
This is an eligibility upper bound. No attribution is inferred from it.

The catalogue lacks complete depth, width and expert-count tuples. The
stored donor coordinates are behavioral summaries. They do not supply a
matched vocabulary, width, GQA chart, SwiGLU bank or complete donor tensor
inventory. A ten-lineage certificate cannot be issued for every task.
No call with an empty inventory or empty donor list is accepted as evidence.
Raw, aligned and gauge peaks and leave-one-out effects are unmeasured.
Reusing validation or held-out components to reach 160000 fit rows would
break the split.

The closed-loop transport comparison with four causal sweeps, open-loop
and naive average controls, GHN-3 and P-Diff reproductions, hypernetwork
training at multiple corpus sizes, full probe decontamination and a
scaling-law fit remain outside the measured results. No claim about a
trained method, a 70B model or a theoretical guarantee follows.

## Custody

[confirmation.py](confirmation.py) validates the disabled production
state, named human approval, independent referee path and intended
12 to 20 worker range. No production dispatcher is enabled. A later
confirmation requires a complete frozen design, independent review,
single-use authorization and an explicitly disjoint sealed panel. The
development code has no production mount.
