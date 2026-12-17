# Can a smaller model use a larger model's corrections?

A large post-trained model can differ from its base because it knows different facts, has learned a new response style, or solves a problem differently. This experiment asks a narrower question. Can a small, fixed change to a receiver's answer readout transfer a preference for correcting an arithmetic mistake? The experiment measures choices on supplied reasoning traces. It cannot establish how a model arrived at them.

## Open design

Each form supplies four arithmetic problems. For each problem the probes ask for the first operation, the product, whether to reverse a planted error of one unit, and the final answer after rechecking. The labels 0%, 25%, 50% and 85% mark logical checkpoints, not fractions of a generated token sequence. The two options are randomly ordered. For example, after the trace gives an incorrect product the receiver chooses between recomputing it and accepting it. We repeat that decision with the correct product in the same position. Always choosing to recompute can score perfectly on the erroneous prefix and zero on the pair.

| Split | Forms | Problems | Uses |
| --- | ---: | ---: | --- |
| Open fit | 16 | 64 | 256 probe margins, scale span and receiver readout |
| Open validation | 8 | 32 | Error, clean counterpart and final outcome |
| Reserved | 32 | 128 | Single scored evaluation after approval |

Forms use disjoint offsets and seeds. Larger offsets change operand distributions, including the prevalence of negative intermediate results. All forms share a grammar. Four separate short prose passages per split measure collateral effects. There is no selection on validation or reserved responses. Filler keeps the question, choices and think delimiters. Each token of the reasoning span becomes one punctuation token, preserving its length in the teacher's tokenizer. The empty first span stays empty.

## Observation and intervention

[Checkpoint identities and licenses](models.json) and [file digests](metadata.json) fix the Qwen2.5 base ladder, post-trained partners and two coder checkpoints. Both answer continuations round-trip to one token across all tokenizers. Each observation uses the difference in full-vocabulary log probabilities of the strings ` A` and ` B`. Equal labels have equal meaning at a given prompt. The logits are never aligned by assuming a shared vocabulary index.

A rank-two principal subspace of the six centered base vectors estimates variation with scale. Subtract its orthogonal projection from the 32B reasoning-minus-base delta. This is an empirical quotient. A reasoning direction parallel to the base ladder will be removed too. A memorized fact orthogonal to that ladder will survive. Post-training and precursor differences also remain confounded.

For a receiver, let X contain final normalized hidden states from the fit panel. Adding opposite rows +v/2 and -v/2 at the output changes the margin by exactly Xv. Input embeddings remain fixed even for tied checkpoints. Orient the first 32 right singular vectors of X by the sign of their alignment with the native instruction delta in probe space. Nonnegative least squares projects the target onto the cone of attainable changes in those directions. This cone models capacity within a restricted readout. It does not identify the full network's capacity.

Scale every candidate radially until the root mean square logit shift under the empirical prose second moment is at most 0.25. Halve again if the fit perplexity ratio exceeds 1.010. For shifts d on the two labels, the log partition changes by log(1 + sum p_i (exp(d_i) - 1)). Subtract the shift of the observed token. Exponentiating the mean gives the exact perplexity ratio for this readout. An evaluation ratio above 1.010 disqualifies a comparison. No evaluation-time shrinkage is allowed.

## Comparators and limits

These are controlled implementations of the following operations on the same answer coordinates. The original papers use different tasks, parameter sets, training procedures and budgets. No original benchmark score is reproduced here.

- [FuseLLM](https://arxiv.org/abs/2401.10491) and [FuseChat](https://arxiv.org/abs/2408.07990) motivate direct matching of the 32B target distribution and equal probability fusion of the 14B and 32B teachers. We match binary log odds by least squares.
- [LoReFT](https://arxiv.org/abs/2404.03592) supplies a rank-one representation update restricted to the two answer outputs. [Transformer-Squared](https://arxiv.org/abs/2501.06252) motivates fitting the two singular values of the receiver's answer matrix.
- [Task Arithmetic](https://arxiv.org/abs/2212.04089), [TIES](https://arxiv.org/abs/2306.01708), [DARE](https://arxiv.org/abs/2311.03099) and [Model Stock](https://arxiv.org/abs/2403.19522) combine two same-size parameter deltas from instruction and coder models. We sum, trim and elect signs, randomly drop and rescale, or interpolate using the cosine of the flattened deltas. TIES and DARE retain 20%. The native behavioral baseline separately fits the same-size instruction margin change.
- Ablations remove the quotient or cone, use the raw delta or 14B teacher, shuffle complete fit trajectories, or leave the receiver unchanged. Terminal-only fitting uses a terminal-only scale basis and the same receiver cone. The filler arm uses the 32B reasoning and base filler outputs with the fixed fit basis.

## Decision rules

A compares the projected 32B delta to native transfer and the unprojected teacher. B compares the four-step target to terminal-only and filler targets. Each contrast tests planted-error reversal, final accuracy and paired clean/error success on both receivers. Per-family rows store four checkpoint counts followed by paired successes, each out of four. Resample entire forms jointly 10,000 times using seed 3407. Among sorted integer differences use rank 21 (one-based), the ceiling of 10,000 times 0.05 divided by 24. A win requires both prose gates and a strictly positive lower bound. Family dependence, repeated templates and the small number of forms limit inference.

C requires every 14B and 32B base and reasoning run to stay below 4,000,000,000 peak active CUDA allocator bytes. This excludes the CUDA context, cached free blocks and CPU memory. The CPU prefetches a shard in shared memory, verifies its SHA-256, and unlinks it at last use. Embedding lookup and final normalization run on CPU. One decoder block and small activation batches reside on the L4. The output matrix is tiled and the partition is accumulated in FP32. No model weights are saved to the volume.

## Reproduction and custody

Use Python 3.12, Modal 1.7.0, the editable behavioral-algebra package, Transformers 4.57.3 and SciPy. Run commands from this directory on an authorized Modal driver. The first commands rebuild open artifacts and must use a fresh study state for independent replication. Mounted metadata is loaded offline and remote model code is disabled. The GPU estimate uses $0.80 per L4 hour. CPU and memory estimates use [Modal rates](https://modal.com/pricing). The receipt covers successful measurement jobs and excludes orchestration.

```sh
python prepare.py
python capture.py 0 2 8 9 10 11 4 1 3 5 6 7 12 13
python develop.py
python durability.py
python freeze.py
python stage2_scorer/evaluate_heldout.py preflight
python -S score_frozen.py
python -S synthetic_replay.py
```

The preflight checks hashes, model metadata, fitted readouts and absence of any claim, lock or output. The grader requires the binding digest and an explicit human UUID. Its atomic dictionary insertion and committed exclusive volume lock precede reserved data construction. A failed run after reservation stays consumed. A separate reader reloads the volume before export. The offline verifier checks exported counts, hashes and paired statistics with `--heldout DIRECTORY --human-authorization human:<uuid>`. It cannot independently prove who authorized a run. Synthetic replay uses artificial counts and never calls the grader.
