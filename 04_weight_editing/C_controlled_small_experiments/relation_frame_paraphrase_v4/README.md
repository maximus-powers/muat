# Do different relation endings improve paraphrase transfer?

Study 0.5.2 changes the words after the subject in five of six training
contexts. Both models lost development paraphrase flips. All four fits
met the feasibility thresholds. The development sample contains 12 edits
per model and cannot establish a general effect.

**Source exposure.** Source inspection displayed the first line of evaluation
subject names and the 32 control names before fitting. This breaks strict
source blindness. No evaluation panel was constructed or scored, no evaluation
anchors were inspected and no historical evaluation results were read.
The manifest distinguishes these program-level access flags from source
exposure. The original evaluation split is reused from an earlier study.

## Development results

| Model | Arm | Strict LOEO | Paraphrase flips | Anchor PPL | Preserved | Control intrusions | Cross-edit intrusions |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pythia-70M | PrefixOnly-1Frame | 12/12 | 15/24 | 148.448 | 16/16 | 0/16 | 0/124 |
| Pythia-70M | SuffixDiverse-6Frame | 11/12 | 14/24 | 146.683 | 16/16 | 0/16 | 0/124 |
| SmolLM2-135M | PrefixOnly-1Frame | 12/12 | 12/24 | 72.456 | 16/16 | 0/16 | 0/124 |
| SmolLM2-135M | SuffixDiverse-6Frame | 10/12 | 10/24 | 72.349 | 16/16 | 0/16 | 0/124 |

Base perplexity on 32 development anchors was 147.727 and 72.855,
respectively. A strict leave-one-edit-out (LOEO) flip requires a Base miss,
a full-fit hit and a miss when the corresponding edit is omitted and the
weights are refit. A paraphrase flip requires a Base miss and a full-fit hit.
Cross-edit intrusions count new hits on another edit's prompt relative to
the omission fit, excluding pairs with the same target.

## Intervention and checks

The shared exact prompt ends in ` is`. In prefix order, the other five
endings become ` looks`, ` appears`, ` seems`, ` stays` and ` remains`.
All stems retain the original prefixes, article, relation and subject.
The unchanged exact template already shares "the official color" with a
paraphrase. The screen checks only newly introduced text, including spans
that cross into the first new letter. Unchanged letters plus the separating
space are part of the common scaffold. The five endings introduce no shared
content words or character or word trigrams. The intervention changes the
choice of linking verb as well as its diversity. This comparison cannot
separate the effect of any individual verb.

Both runs used the original 4C bounded optimizer, all-token covariance
(1,024 windows, 11,520 tokens), live sequential fits and 25% layer weight
cap. Pythia used blocks 3 and 4 with damping 0.001. SmolLM2 used blocks
5 through 12 with damping 0.1. The budget was 1.25 times each item's mean
Base subject activation norm across contexts. Every saved control field
matched the 4C development record. No hyperparameters were selected here.

Each arm used 12,960 unpadded Pythia tokens or 12,600 SmolLM2 tokens over
20 updates. The final best-iterate check brings those counts to 13,608 and
13,230. Every routed Base key, per-context budget and mean budget matched
exactly. The token traces cover 12 edits and three generic multi-word
placeholders on each tokenizer.

## Reproduction and frozen analysis

Run from this directory with the repository and weight-editing sources on
the Python path. The ordinary tests use recorded development evidence and
synthetic fixtures. The optional live test downloads the two pinned checkpoints,
checks their digests, runs on four CPU threads and removes the isolated cache.

```sh
python -m pytest -q tests
RUN_4D_DEVELOPMENT=1 python -m pytest -qs tests -k model_invariance
python freeze_v4.py
```

The frozen lead is the per-model difference in paraphrase flip rate at
32 edits, diverse minus prefix. The 8 and 16 edit batches remain separate.
Paired inference resamples subjects with both paraphrases together and
resamples the 64 anchors separately. The scorer also compares each arm
with the corresponding historical 4C fit. Exact McNemar tests use raw
any-hit and both-hit outcomes. The one-use scorer requires separate
confirmation and the approved manifest digest. Its receipt is consumed
before access to evaluation inputs, even if a later operation fails.
