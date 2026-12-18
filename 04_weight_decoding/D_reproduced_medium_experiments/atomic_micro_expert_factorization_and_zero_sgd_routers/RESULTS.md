# Development results

**The second confirmation run remains sealed.** These measurements concern the same 24 open items per suite used for ranking. An item changes a suite score by 4.17 percentage points and the overall mean by 0.69 points. Selection among many related checkpoints can inflate the apparent gain.

## What changed

At the original 256-token limit, stock and the selected circuit each answered 17 of 24 open GSM8K items correctly. At 1,536 tokens they answered 19 and 18 correctly. Five responses from each model went beyond 256 tokens. The longest stock response used 367 tokens. The same limit now applies to reserved GSM8K. We repeated only this suite on all 163 checkpoints. The selection rule chose the same circuit.

The selected circuit (`aligned_512_256_peer_0.5`) answered 85 of 144 items correctly (59.03%), six more than stock (54.86%). It uses 256 width-512 atoms, an expanded 16-by-16 product-key gate and one half-damped readout update at block 18. Relative to stock, eight items changed from wrong to right and two from right to wrong. IFEval gained three, HumanEval+ gained two and MBPP+ gained two. MATH exchanged one win and one loss. GSM8K lost one item. ARC was unchanged.

Natural EOS occurred in 55 of 128 rollouts for both models. Repetition fell from 13.86% to 13.19%, while prose perplexity rose from 16.201 to 16.240. The circuit used 36 MiB of active routed weights, 1,188 MiB of resident routed weights and 3.126 billion linear FLOPs per token. That is 7.42 times less resident expert memory than the full-depth mergekit control, with only one routed block. The native product-key export scores every key, so this experiment does not demonstrate a sublinear inference speedup.

The best shuffled control reached 84 correct, one behind the selected circuit, at a different geometry. Its 47.66% natural EOS rate exceeded the permitted drift. A small gap to a permuted router weakens any claim that choosing the right expert caused the observed gain.

## Stock receiver

The unedited receiver answered 79 of 144 items correctly (54.86%). Each suite cleared the lower alarm at 3.5 reference standard errors. The references for MATH and code use different task variants. See [the protocol](PROTOCOL.md) for sources and the limits of this check.

| Suite | Reference % | Alarm below % | Correct out of 24 | Open % | Difference in SE |
|:--|--:|--:|--:|--:|--:|
| MATH-500 | 55.20 | 19.67 | 16 | 66.67 | +1.13 |
| GSM8K | 73.20 | 41.56 | 19 | 79.17 | +0.66 |
| ARC-Challenge | 46.76 | 11.11 | 10 | 41.67 | -0.50 |
| IFEval | 42.50 | 7.18 | 10 | 41.67 | -0.08 |
| HumanEval+ | 61.60 | 26.85 | 11 | 45.83 | -1.59 |
| MBPP+ | 63.20 | 28.75 | 13 | 54.17 | -0.92 |

The same stock weights on the 1,024-atom runtime (`stock_32`) yielded 81 correct. Four item outcomes changed. Stock lost one MATH item and gained two IFEval and one MBPP+ item. EOS changed from 42.97% to 43.75% and repetition from 13.86% to 14.34%. Close comparisons across runtime versions and batch sizes need caution. The original stock run supplies the retention thresholds for all trajectories.

## Sweep sensitivity

The full comparison contains 163 open runs. These comprise 108 fixed sweeps, 50 additional measured adaptive proposals, three non-stock controls and two runs on the same stock weights. The controller retained stock in 14 of 36 families, accepted one step in 16 and two steps in six. All six ridge trajectories retained stock.

Averaging over all six geometries, one-step cosine scored 55.79% and one-step product keys scored 52.78%. At eight sweeps those values fell to 49.31% and 32.75%. Adaptive product keys averaged 55.79%, including three unchanged receivers. Selecting the strongest individual circuit and comparing average router performance answer different questions. The observed lead does not extend to every geometry or every sweep.

## Full-depth and static controls

The upstream mergekit build answered 12 of 144 items correctly. Matching its active routed FFN width at every block gave 7 correct for the exploratory full-depth atomic circuit. Static addition at one block gave 9. All three controls failed to stop naturally on any calibration prompt. Repeated four-grams accounted for 86.84% for mergekit and 89.38% for the full-depth circuit. Static addition had low repetition (0.04%) but prose perplexity above 295,000. Repetition alone missed that failure.

The full-depth circuit and mergekit each activated 2,205 MiB of routed weights per token. Their resident routed weights occupied 6,237 and 8,820 MiB respectively. This matched comparison yields a 1.41-fold reduction and lower open accuracy. The one-block factorial uses a different depth and narrower active FFN. Its memory savings relative to mergekit include both differences. The results do not establish a general fivefold to tenfold reduction at equal work.

## Interpretation

Twenty of 21 candidates passed all six input-only Min-K screens. The excluded Qwen2.5-Math-7B checkpoint showed a 2.979-nat gap on the MATH canaries. Only pooled input statistics were saved. The open prompts exclude canary IDs but share some text and syntax with those probes. Canaries cannot rule out prior exposure. The four pillar-specific responses of each donor are correlated, and all donors share Qwen ancestry. The code selection rule favors prompts with less shared boilerplate. Generalization beyond this development panel remains an open question.

The first confirmation stopped at the stock GSM8K alarm before commitment. Its non-stock results remain sealed. The new 340-item panel contains 256 fresh prompts and the 84 retained code prompts. Screening against the historical auxiliary banks, revised prose, open panel, admission probes, twins and retired prompts found zero ID or hard text conflicts. New items also passed comparison against retained code. Maximum TF-IDF cosine was 0.437620. Maximum MiniLM cosine was 0.485148 against auxiliary prompts and 0.828652 against the remaining references. The reserved calibration and revised prose panels had maximum MiniLM cosines of 0.499641 and 0.495129 against all 448 development examples. Only 36 HumanEval+ items met every exclusion. These counts describe prompt screening alone.

The [comparison](comparison.md) gives every checkpoint, the six router and control families, and the selected damping schedule at each geometry. [The manifest](dev_freeze_manifest.json) retains individual binary decisions, EvalPlus outcomes, calibration measurements, trial traces and per-file inventories. An independent audit of both the manifest and [scorer binding](scorer_binding.json) is required before any single-use confirmation.
