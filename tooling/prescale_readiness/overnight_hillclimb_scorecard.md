# Pre-scale readiness after the paired follow-ups

## CIFAR-100 decoding

**Split 2 calibration changed from BLOCK to PASS.** The validation-selected decoder must beat zero weights on unseen residual tasks. The follow-up reused the original tasks.

| Method | Split 1 KL | Accuracy | Split 2 KL | Accuracy |
| --- | ---: | ---: | ---: | ---: |
| SANE-ChunkParallel | 1.15885 | 24.11% | 2.09561 | 13.14% |
| Origin-ZeroBase | 1.47993 | 10.00% | 1.68192 | 10.00% |
| HybridTrunk-ClosedFormProbeRidge | 0.83655 | 36.45% | 1.25847 | 28.94% |
| ReZero-StrictUnseenSkip | 0.83655 | 36.45% | 1.24865 | 29.69% |
| ReZero-SkipAugmented | 0.83521 | 36.54% | 1.25013 | 30.15% |

On Split 1, the paired change from SANE to SkipAugmented was -0.32364 KL (two-sided p = 0.0078125). Probe ridge alone beat zero weights on Split 2. Augmented minus strict was +0.00148 KL (95% interval -0.00401 to +0.00604). These comparisons do not isolate a gain from skip augmentation over probe ridge.

## Pythia-70M adapter decoding

The original 0.5.0 operator bank scored 7.00689 disjoint byte NLL. With separate CPU fits, the v2 forced mixture scored 40.75490 and its zero gate scored 2.65354. The fits and training loss changed together.

At cap 1 in 0.5.2, the byte NLL check compares six steps with Base. Exact answers require all tokens to match. Zero exact answers block that check.

| Panel | Operator L_min, Pos0 to six steps | Base NLL | Pos0 NLL | Six-step NLL | NLL check | Six-step token accuracy | Exact answers |
| --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| Disjoint | 2.50111 to 1.47382 | 2.51969 | 3.46009 | 2.14051 | PASS | 37.60% | 0% BLOCK |
| Compositional | 2.77610 to 0.87381 | 2.81516 | 2.95177 | 2.95077 | BLOCK | 30.54% | 0% BLOCK |

Six steps abstained on 6/8 disjoint fits. Mean byte NLL changed by -0.37918 against Base and -1.31958 against Pos0. Unit conversion supplied the entire gain over Base, yet six-step loss there was 0.05539 higher than Pos0. Horizon and token support changed together, and the disjoint penalty changed. Proposition 1 gives a finite lower bound on the 16 training adapters. Its decrease does not establish recovery on new tasks.

## Editing at 32 edits

Anchor perplexity returned near Base with bounded writes. Strict leave-one-edit-out (LOEO) counts exact-prompt flips lost on refitting without that edit. Paraphrase flips count new hits on two held-out phrasings per subject.

| Model | Stage | Base perplexity | Anchor perplexity | Strict LOEO | Paraphrase flips |
| --- | --- | ---: | ---: | ---: | ---: |
| Pythia-70M | SingleBlock | 138.87 | 1261.73 | 25/32 | 3/64 |
| Pythia-70M | 0.4.0 | 138.87 | 1906.89 | 27/32 | 9/64 |
| Pythia-70M | 0.5.0 | 138.87 | 142.36 | 29/32 | 8/64 |
| Pythia-70M | 0.5.1 | 138.87 | 142.62 | 29/32 | 8/64 |
| SmolLM2-135M | SingleBlock | 55.19 | 599.69 | 6/32 | 0/64 |
| SmolLM2-135M | 0.4.0 | 55.19 | 510.66 | 21/32 | 2/64 |
| SmolLM2-135M | 0.5.0 | 55.19 | 55.50 | 22/32 | 12/64 |
| SmolLM2-135M | 0.5.1 | 55.19 | 54.98 | 29/32 | 15/64 |

**HOLD for relation-invariant transfer below 150M parameters.** With 0.5.1 EarlyMidRoute, neither model got both paraphrases right for any subject. The routing comparison reused the 0.5.0 subjects.

## Behavioral fingerprinting

B1 used 512 probes. The paired development analysis used 12 families. T1 measures four-choice accuracy. T3 uses continuous contrasts on 256 items. Development R² uses nested leave-one-family-out predictions. Permutation p values use parent representatives.

| Cohort | B1 R² | B1 gate | T1 split-half r | T1 R² | T3 R² | T3 p |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| full | -0.07911 | BLOCK | 0.069 | -0.0084 | 0.8664 | 0.001 |
| parent deduplicated | -0.09581 | BLOCK | 0.149 | -0.0094 | 0.8776 | 0.001 |

**Reserved families (4)**  `pending_lockbox_unseal`

B1 already evaluated these families. Development results cannot establish transfer on the reserved comparison.

## Provenance

The JSON companion lists SHA-256 hashes for all committed inputs. These retrospective checks leave the original study decisions unchanged.

Regenerate from the repository root after new results are committed.

```sh
python -m tooling.prescale_readiness build-post-hillclimb --output-dir tooling/prescale_readiness
```
