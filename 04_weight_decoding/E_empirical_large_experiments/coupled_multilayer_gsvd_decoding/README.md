# Can dense probe responses improve native weight realization?

The validation-selected SmolLM2 update solved 125 of 192 questions, versus 99 for the cyclic baseline. Its forward KL increased from 0.01772 to 0.02044. The apparent accuracy gain is compatible with poorer target reproduction. The unchanged Qwen receiver beat its coupled and gated variants on accuracy. The [complete ladder and grid](results/validation.md) contain development data only.

## What was measured

Use the [split and analysis rules](PROTOCOL.md). The common observation is a vector of 4,096 centered next-token logits, one per round-tripped UTF-8 string. Cache a prompt once and append each counterfactual token by ID. Independent encoding fixes a token boundary even if re-tokenizing the combined string would merge across it. The branches have no task labels. Validation instead scores four full continuations with the prior study's byte-normalized likelihood and executable or keyed verifiers. Repeated templates limit claims about task transfer. The fixed donor assignments achieved 55/64 on screen and 167/192 on validation.

The unchanged prior solver sees four short choices on each prefix. The fixed-site dense solver also changes the solver and rank budget, so the difference between those rows cannot isolate the observable alone. The dense fixed-site solve uses two late MLP output matrices and the untied output head. It restricts the head update to the common lexicon. For GSVD, compare twelve sites at the middle and final two layers. Sketch 192 input coordinates per site. Use the second moment of input rows weighted by squared local gradient norm as a sensitivity proxy for Fisher information. Use the unweighted anchor moment plus a ridge of five percent of mean diagonal and a small positive floor. Rank sites by summed leverage over 96 generalized directions and keep four. The random control substitutes orthogonal spans at those same sites.

Eliminate the output coefficients in each ridge problem and choose right directions in the whitened input span. Fit the resulting blocks jointly to all CLR coordinates. Regress local negative gradients on up to 512 calibration rows to approximate the map from CLR corrections into each projection. This stationary local approximation does not solve the full nonlinear inverse. The coupled arm seeds 64 inducing queries from the fit bank, takes one normalized step from a zero scalar readout and revisits four groups twice with reduced damping. Each trial reinstalls absolute coefficients and measures full nonlinear anchor loss against the original. All twenty cells accepted positive steps throughout. Native arms materialize the changes in existing dense tensors and require no inference hooks. Rank denotes the sum of factor capacities before BF16 rounding.

The gated arm fits four experts, then uses token-level nearest-centroid cosine similarity with all anchor keys as abstention competitors. Compare the static sum with the same factors and shared scale. The ratios of 1 on these anchors are in-sample preservation. They cannot certify unseen collateral. Gating requires runtime computation. In the [allocation check](results/attention_bytes.json) the attention reducer used 1,083,392 extra CUDA bytes for 16,384 through 1,048,576 keys with repeated 1,024-row blocks, width 64 and 64 queries. The complete regression and cached bank scale with sample count.

## Findings and limits

At 256 branches rank 256 increased KL by 0.009751 relative to rank 64. At 65,536 branches rank 4 decreased KL by 0.002524 relative to rank 64, despite lower accuracy. The [nonnegative surface fit](results/frontier.json) gives KL approximately 0.020935 + 0.007563 (P/256)^(-1.35), RMSE 0.005532. Its rank coefficient hit zero. An interior cost frontier and rank exponent are unidentified. Discrete optima use the largest feasible bank and break ties in favor of smaller rank. These are descriptive fits under a cost proxy.

The [initial stride diagnostic](results/stride_diagnostic/validation.md) overrepresented one domain when selecting calibration rows. The final results use seeded whole-domain groups. This change preceded confirmation and followed validation inspection. The [validation replay](results/validation_replay.json) rebuilt all six confirmatory configurations with zero changed answers.

## Reproduction and seal

Use the parent repository's editable packages with the Python and library versions in the [manifest](results/manifest.json). Set HF_HOME to /vol/hf_cache with the five pinned snapshots available locally. Use a fresh study state directory on the mounted volume for a new fit and a fresh output directory without prior results. Run these scripts from this study in order.

```sh
python baseline.py
python bank.py
python development.py
python analysis.py
python replay.py
python memory_check.py
python freeze.py
```

On retained state run only the integrity checks and tests.

```sh
python score_frozen.py
sha256sum -c SHA256SUMS
(cd stage2_scorer && sha256sum -c SHA256SUMS_STAGE2)
python -m pytest -q
```

The [scorer binding](stage2_scorer/scorer_binding.json) commits to both the manifest and the separate scorer. After explicit authorization, supply its independently recorded SHA-256 as the approval argument to the scorer. Run a single writer on the current volume snapshot. The exclusive file claim precedes construction of any reserved query. A failure consumes the attempt. The lock is local to the mounted filesystem view and cannot coordinate competing stale volume snapshots. Confirmation saves the item hashes, labels, all predictions and paired components in safetensors. No confirmation result is included.
