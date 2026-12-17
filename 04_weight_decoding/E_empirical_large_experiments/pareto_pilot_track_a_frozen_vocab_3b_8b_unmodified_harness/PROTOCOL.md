# Does a cluster winner survive compilation into a fixed vocabulary?

The question is whether a prompt-specific donor target can improve a stock receiver on independent tasks after the donor selection machinery has been removed. Accurate fit on the synthesis prompts alone cannot establish this. The output of interest is an ordinary Qwen2 checkpoint loaded through the upstream Hugging Face adapter.

## Development and selection

Both Qwen2.5 base receivers keep their entire vocabulary, embedding, readout, depth and width. Only the attention output projections in the last two blocks may change. All arms use bfloat16 weights. Model identifiers, revisions, license metadata and upstream hashes are in [models.json](models.json). Missing license metadata is recorded as null. No checkpoint is redistributed.

The first English synthesis design shared eight-character strings with the open harness prompts. The rejected inputs included the answer marker. The retained probe bank uses Chinese for the four prompt families and the two guard panels. The benchmarks are in English. This tests transfer across languages and across prompt formats. Donor selection uses 32 distinct core prompts, with one independent observation per fold for frozen models. The compiler uses 24 fit prompts, 16 separate selection prompts and eight covariance sentences. Four calibration sentences are screened but do not tune any parameters. The overlap scan includes each rendered question, choices, target and serialized document. It runs before scoring. The sealed scan can only run after authorization.

Min-K screening compares the bottom 20 percent of next-token log probabilities of a public GSM8K training question and an isomorphic rewrite. A gap above 2 nats removes a specialist before any merging. This is one memorization diagnostic. Passing it cannot certify the absence of training leakage. GSM8K is absent from both evaluation panels. The screening pool was extended before validation because too few of the initial specialists passed. The same eligible set supplies every donor-based arm at both widths. A compatible donor provides its original two matrices. A donor of another width first receives an individual fit in the receiver's coordinates for the parameter merging controls. The resulting comparisons are constrained adaptations. They do not replicate the original papers' datasets, full training budgets or headline scores.

The fixed 32B base and reasoning contrast is measured separately from the specialist pool. Its canary gaps are reported for diagnosis. Neither model can compete for a cluster. Both model snapshots run once through the existing Qwen2 single-layer streamer. Their two-continuation log probabilities are cached on the volume. The contrast is projected by nonnegative least squares onto the leading ray of the receiver's two-row readout Gram matrix. The largest-magnitude coordinate is positive, with the first coordinate winning ties. This is a local output approximation and can discard meaningful teacher behavior.

The champion maximizes a fold-level lower confidence bound within each of four clusters. The target adds the projected contrast to the selected donor's log probabilities for the continuations printed as a space followed by A or B. The two-by-two comparison crosses cluster winner versus uniform convex log-probability mixture with projected contrast present versus absent. The four S1 sweeps recompute the model after each edit. The local inverse uses the final RMSNorm and log-softmax Jacobian and approximates intervening residual paths by the identity. The solver uses the 256 highest-energy input coordinates, an OBS-style damped inverse covariance, removal of four leading guard directions and a soft EOS penalty. There is no quantization pass. Four step sizes compete on negative binary cross entropy on the selection panel. A zero requested change bypasses the search.

## Controls

All trained arms use the same prompts and four selection opportunities. Training operations and elapsed times differ. The unmodified base has no selection. Each saved model is run with the same harness configuration.

| Method | Operation in this experiment |
| --- | --- |
| [Task Arithmetic](https://arxiv.org/abs/2212.04089) | Average the two-block task vectors and select a common scale. |
| [TIES](https://arxiv.org/abs/2306.01708) | Keep the top fifth by magnitude per matrix, elect signs and average agreeing nonzero entries. |
| [DARE](https://arxiv.org/abs/2311.03099) | Drop half of each task vector in expectation, rescale survivors and average. |
| [DELLA](https://arxiv.org/abs/2406.11617) | Use within-row magnitude ranks, retention from 0.2 to 0.8, inverse probability scaling and sign election. |
| [Model Stock](https://arxiv.org/abs/2403.19522) | Estimate the angle by mean pairwise cosine per block, truncate negative alignment and scale the center. |
| [Evolutionary merging](https://arxiv.org/abs/2403.13187) | Run four CMA-ES generations with four candidates each over blockwise coefficients on fit prompts. |
| [FuseLLM](https://arxiv.org/abs/2401.10491) | Select the lowest cross-entropy teacher per fit prompt and distill its binary distribution for eight steps. |
| [LoReFT](https://arxiv.org/abs/2404.03592) | Train an eight-dimensional, zero-bias intervention with fixed orthogonal rows on the mean teacher probabilities. Fold it into the output projection. |
| [Transformer-Squared](https://arxiv.org/abs/2501.06252) | Train eight singular gains per matrix by policy gradient with donor probability as reward. Save one static set of gains. |

## Measurement and decision

[EleutherAI lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) runs through its unmodified Python entrypoint with the HF adapter, a local pretrained directory, remote code disabled, bfloat16, batch size two, zero shots and seed 4061. A wheel hash check precedes installation. The configuration records observed Hub revisions. The worker checks content hashes of the complete open panel before fitting. The first 16 items per open task give 80 paired items. The task means are raw accuracy. Mathematics uses elementary mathematics from MMLU. Code uses BIG-Bench code line description. ARC-Challenge tests reasoning, SciQ tests supported science questions and BIG-Bench navigation tests following movement instructions. These multiple-choice scores cannot establish code synthesis or general instruction adherence.

Confirmation uses different datasets. It reserves indices 100 through 163 for each of algebra exact match, Python code summarization smoothed BLEU divided by 100, Winogrande accuracy, OpenBookQA accuracy and IFEval strict prompt accuracy. A separate WikiText panel uses the first twelve passages of 256 to 512 characters, eight for perplexity and four for rollout prefixes. No protected item is used to choose a method.

Round each normalized item score to integer millionths, pair by document, prompt and target hashes and average tasks equally. Resample items within each task 10,000 times with seed 4061. At each size the candidate must have a strictly positive one-sided lower bound against every control, with a 5 percent family budget divided across both sizes and 13 comparisons per size. Zero fails. The candidate must also have prose perplexity at most 1.010 times its base and a four-gram repetition increase at most 0.010. Repetition counts duplicate four-grams among 253 overlapping windows per 256-token greedy rollout. Forced length can amplify repetition after a natural stopping point. The pilot establishes no theorem.
