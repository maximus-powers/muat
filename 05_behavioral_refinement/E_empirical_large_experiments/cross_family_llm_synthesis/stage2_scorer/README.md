# Single-use scoring protocol

Keep Stage 2 sealed until separate authorization. Record the SHA-256 of
`scorer_binding.json` externally. It binds the development manifest, scorer,
protocol and synthetic tests. The development verifier checks the pinned sources,
weights and caches before scoring. An authorized run requires both the recorded
digest and the explicit single-use flag from the study root.

## Reading the comparisons

The `observed_billion` and `observed_large` rows contain native Pythia 1B and
1.4B measurements, including byte NLL. The `billion` and `large` rows are
directional forecasts over four choices and have no native byte NLL. Each
`scale_kl` table uses the corresponding native distribution as the reference
for forward KL in nats. It includes the directional forecast, four controls,
unmodified Pythia 410M and all eight-atom Pythia 410M receivers.

All three primary contrasts use the same 192 items. Positive differences
favor the proposed method.

- **A** compares executable accuracy of `super` with `best_single_specialist`
  (Coder, selected by pooled screen and probe accuracy). After validation
  margin calibration, the Stage 1 lead of 89/96 over 88/96 corresponds to
  one symbolic-math item. The margins are frozen. The `soft_routed_mixture`
  row retains the probe-weighted ablation.
- **B** compares the eight-atom cyclic combined analogy on SmolLM2 with its
  base. Subtract Qwen 0.5B from each donor on the choice alphabet. The
  `combined_same_scale_base` diagnostic subtracts Qwen 1.5B instead. The
  anchor perplexity ratio cap of `<= 1.01` monitors the same 64 general
  anchor passages (`X_anchor`) used for Stage 1 trust-region step gating.
- **C** computes KL from observed 1.4B to the temperature control minus KL
  from observed 1.4B to the directional forecast. A lower directional KL
  gives a positive difference.

Draw 10,000 paired bootstrap samples with seed 571, stratified by domain
and clustered by fact for prose. Report the central 95 percent interval and
the Bonferroni interval with tail probability 0.025/3. Passing requires a
positive lower adjusted endpoint and, for B, the anchor gate. Other rows
are exploratory. Native scoring uses fixed-order per-row FP32 sums.
Development replay checks 104 saved prefixes against native validation forwards.

## Receipts and offline replay

Use a single sandbox on the volume. Filesystem locking cannot coordinate
independent volume views. The scorer refuses to start if a claim or any
output already exists. It exclusively creates and syncs
`/vol/refinement_state/unseal_claims/cross_family_llm_synthesis.lock` under
a nonblocking exclusive lock. A failed run consumes the claim.

Retain these three study files in Git after authorized scoring. The repository
ignores new results by default, so explicitly stage these paths with `git add -f`.

- `results/unseal_start_receipt.json` records the binding, manifest and scorer
  digests and UTC start time. It is exclusively created and synced before
  generating a reserved item or loading a sealed checkpoint.
- `results/heldout_summary.json` is byte-identical to `single_use_results.json`
  in the study state directory on the volume. It contains the binding, metrics,
  split identity hashes, prompt SHA-256 lists and anchor hashes.
- `results/heldout.md` renders all observed rows, both scale tables, every
  receiver prefix and the three primary contrasts.

Each contrast stores 192 ordered floats in each of `left_per_item`,
`right_per_item` and `diff_per_item`. Subtract right from left in the order
of `splits.identity.heldout` and `splits.prompt_sha256.heldout`. For C the
components are the two KL losses in subtraction order. Only B has a non-null
`collateral_ppl_ratio`. To reproduce the mean, `paired_95` and
`family_adjusted` offline, pass
`torch.tensor(row["diff_per_item"], dtype=torch.double)` to `bootstrap`.
Keep double precision when reading the JSON to preserve KL differences.
This calculation requires neither the volume nor model weights.

The synthetic preflight uses invented queries, tensors and temporary files only.
