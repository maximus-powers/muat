# Can targeted block growth displace a larger native model?

**No displacement on open validation.** The 2.013B model answered 5 of 24
items correctly. Stock 3.086B answered 4, while both stock 1.544B and
uniform growth answered 6. The paired lower bound was -2 items. Repeated
four-grams increased by 2.77 percentage points, above the 1 point limit.
Confirmation remains sealed.

## Open measurements

Each task contributed four items. All arms scored zero on GSM8K, MATH-500
and MBPP. The other columns show counts on ARC-Challenge, MMLU-Pro and
IFEval. PPL and repetition changes use the stock 1.544B model as reference.

| Model | Parameters, B | ARC | MMLU | IFEval | Total / 24 | PPL ratio | Repetition change, pp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-1.5B | 1.544 | 3 | 1 | 2 | 6 | 1.000 | 0.00 |
| Qwen2.5-3B | 3.086 | 3 | 0 | 1 | 4 | 1.203 | +16.01 |
| Qwen2.5-7B | 7.616 | 4 | 1 | 1 | 6 | 0.978 | +3.36 |
| Uniform cloning | 2.013 | 3 | 1 | 2 | 6 | 1.010 | -0.99 |
| Cold widening | 2.013 | 2 | 0 | 1 | 3 | 6.493 | +37.55 |
| Uncompensated slicing and growth | 2.013 | 3 | 0 | 0 | 3 | 1.001 | +2.96 |
| Identity depth only | 1.684 | 3 | 1 | 2 | 6 | 1.000 | 0.00 |
| Convex weight average | 1.544 | 2 | 0 | 0 | 2 | 5.511 | +50.40 |
| TIES | 1.544 | 1 | 0 | 0 | 1 | 151857.762 | -26.48 |
| DARE | 1.544 | 3 | 0 | 1 | 4 | 1384496.986 | +54.05 |
| Model Stock | 1.544 | 1 | 0 | 2 | 3 | 165.705 | +59.49 |
| Compiled, first-token routing | 2.013 | 3 | 1 | 0 | 4 | 1.004 | -1.98 |
| Compiled, complete-answer routing | 2.013 | 3 | 1 | 1 | 5 | 0.995 | +2.77 |

The first four rows per task form a convenience sample. The entire stock
curve is nonmonotone. Neither a size advantage nor specialist competence
can be inferred from it. The primary comparison fixes complete-answer
routing against stock 3B for a possible later confirmation. Resample
paired item differences within task 10,000 times using seed 41017.
The 500th smallest integer sum must exceed zero. The stock model must be
1.5 to 2.5 times as large. The candidate must also pass both guards.

## What changed

We fixed the parameter budget and used load to locate capacity. For each
block, take differences of consecutive HF hidden states at the last token
of 15 fit prompts. The mean squared cosine over distinct pairs is
dimensionless and invariant to nonzero row rescaling. The mean was 0.478
on 1.5B and 0.448 on 3B. Shared prompt structure and final normalization
can inflate this proxy. It does not identify a count of stored skills.

The receiver keeps Qwen2's residual width. All 28 blocks grow from 8,960
to 11,264 SwiGLU channels. At the three highest loads (zero-based 0, 26,
27) duplicate channels with the largest output norms and insert identity
blocks with zero attention and FFN outputs. Elsewhere duplicate the first
2,304 channels. Equal outgoing halves with opposite small perturbations
preserve their sum before BF16 rounding. The lowest three loads lose 16
left singular directions each before cloning. Saving dense tensors retains
the full storage cost. The result has 31 layers and loads through native
AutoModelForCausalLM with remote code disabled.

These are controlled adaptations of [HyperCloning](https://arxiv.org/abs/2409.12903),
[LLaMA Pro](https://arxiv.org/abs/2401.02415) and
[SliceGPT](https://arxiv.org/abs/2401.15024). The rank ablation projects
FFN weights instead of deleting residual dimensions. Uniform growth also
omits slicing. Cold growth perturbs copied inputs. The low-load ablation
leaves the same sliced and expanded blueprint uncompensated. These
contrasts do not reproduce published pretraining budgets or published scores.

Both Qwen2.5-Coder-1.5B and Qwen2.5-Math-1.5B passed the paired variable
rename canary (20% lower tail, gap cutoff 2 nats). A single pair has
limited power. Frozen donors saw no fitting updates. Two trigram clusters
use lower confidence bounds over singleton folds. First-token likelihood
selected Math twice. Complete-answer mean log likelihood on synthetic
multiplications and Python hexadecimal expressions selected Math and
Coder respectively. The latter choice was developed after observing the
collapse. Both results are retained.

The compiler targets the union of top-five next-token coordinates from
the receiver and chosen specialist, first answer tokens and EOS. Four
causal sweeps revisit each FFN output, refreshing full-network predictions
after every update. A readout pseudoinverse approximates residual transport.
The local OBS-style damped curvature solve acts on 384 active columns,
projects against high covariance directions following
[AlphaEdit](https://arxiv.org/abs/2410.02355), and shrinks EOS movement.
This is a block approximation, without weight quantization or an exact
end-to-end Hessian. Selection maximizes negative cross entropy to donor
predictions on eight disjoint prompts. Both runs chose 0.01 from
0.01, 0.03, 0.06 and 0.10. Peak incremental allocator use was 20,217,344
bytes, excluding resident models. Keeping all candidates resident exhausted
the L4 on the first attempt. Inactive models now move to CPU.

The equal-weight average, [TIES](https://arxiv.org/abs/2306.01708)
(top 20% magnitude), [DARE](https://arxiv.org/abs/2311.03099)
(half retained and doubled) and [Model Stock](https://arxiv.org/abs/2403.19522)
(per-tensor cosine clipped to [0, 1]) use the same two donors. They share
tensor shapes but differ in training and rotary settings. The large PPL
losses limit interpretation of these direct weight merges.

## Reproduction and sealing

[Validation rows](validation.json), the [development manifest](dev_freeze_manifest.json)
and [source hashes](scorer_binding.json) retain per-item binary outcomes,
guard counts, selection scores, exact HF revisions, tensor file hashes and
the decision. The Qwen model cards list Apache 2.0 except for
[3B's separate license](https://huggingface.co/Qwen/Qwen2.5-3B/blob/3aab1f1954e9cc14eb9509a215f9e5ca08227a9b/LICENSE).
No weights are redistributed.

The [MIT-licensed harness](https://github.com/EleutherAI/lm-evaluation-harness)
runs from the unmodified lm_eval 0.4.13 wheel with SHA-256
`5daaa1973bf874005f64f28d3834b875f6886f0d6475878e6a6c821994a5286a`.
[The runner](harness.py) invokes its CLI against the saved tensors.
A local directory links the checkpoint and standardizes the native
generation cap to 128 new tokens, since the original 2,048-token setting
can override the CLI. A preliminary 1.5B run gave the same binary results.
The local YAML files inherit upstream definitions and supply only the
selected rows, zero shots and split metadata. MMLU-Pro uses the shared
template without subject filtering. This protocol differs from leaderboard
settings. Code scoring runs without network, credentials or write access
to the model volume. A Transformers tokenizer warning about the Mistral
regex appeared on local Qwen reloads. No Mistral-specific patch was applied.

The [panel](panel.py) pins dataset revisions and fetches rows 0 through 3
only, using ARC validation, IFEval train and the other test splits.
The four synthesis banks have 15, 8, 8 and 4 prompts. The last bank is
reserved for calibration and does not enter selection. Each open task
passed exact, character n-gram, syntax and cosine screening. This screen
cannot rule out pretraining exposure. Guards use four separate prose
passages and greedy continuations of exactly 256 tokens. Count duplicate
four-grams beyond their first occurrence among 1,012 windows. PPL must
stay within 1.010 times baseline and repetition within +1.0 point.

From this directory, replay needs only Python 3.12 and the four files
named in the detached replay test. For a later authorized run, copy the
Volume receipt from `/cache/confirmation/confirmation.json` to
`results/confirmation.json` beside the scorer. Replay checks the open
freeze first, then the receipt checksum, claim, overlap screen and
recomputed held-out statistics. The checksum detects changes to the
record. Only the live register can establish who reserved the run.

```sh
python -S score_frozen.py
python -m pytest -q test_study.py
env -u MUAT_CONFIRM_AUTHORIZATION python confirm.py
```

The third command needs Modal 1.7.0, the development volume and existing
register. It only validates public inputs and reports counts. For a separate
development reproduction, install the editable packages from the repository
root. Use an isolated Modal workspace to preserve the frozen volume.
Run the following from the study directory with a fresh attempt log.

```sh
config=../../weight-decoding/configs/superposition_custom_blueprint_compiler.json
python stage_models.py "$config"
python cloud.py build measure uniform cold uncompensated depth convex ties dare stock compiled sequence
python cloud.py 1.5B 3B 7B uniform cold uncompensated depth convex ties dare stock compiled sequence
python freeze.py /tmp/attempts.jsonl /tmp/weights
```

Confirmation is outside development. Rows 100 through 131 and separate
WikiText prose require a binding-specific external approval and an
exclusive claim. The worker commits, reloads and checks the canonical lock,
owner, authorization and claim. It rehashes all checkpoints before
requesting those rows. Each isolated evaluator checks the lock and hashes
its own mounted model and tokenizer again before loading them. Any overlap,
drift or failed check aborts. No confirmation score is reported.
