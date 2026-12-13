# weight-decoding

Fit a weighted ridge map, condition a weight autoencoder, or evaluate low-rank
adapter reconstruction errors. See `regression.ridge_dual`,
`conditioning.condition` and `adapter_losses.effective_update_mse_lowrank`.

Install with `python -m pip install -e .` from this directory. Run
`python -m pytest -q tests`. Run
`python ../C_controlled_small_experiments/adapter_reconstruction.py` for the
reference condition. Pass `--config configs/adapter_reconstruction_rank.json`
to change only `rank`.

## Behavioral conditioning

With a frozen causal language model in evaluation mode, call
`extract_behavioral_probe_features(model, tokenizer, descriptions)` and
`extract_matched_passive_features` with identical arguments. Both return a
feature matrix and an ordered list of sequence lengths. By default each
batch contains up to eight pairs. The active representation concatenates
four suffix blocks, each with three normalized hidden-state differences
and a 64-value next-token distribution summary. Use
`probe_mode="v02_lastlayer"` for a final-layer-only suffix representation.

For support conditioning, call `clip_condition` with all tokenizers and a
held-out `(stem, answer)` pair. Supply the returned description and support
fields to both extractors via `descriptions` and `support_examples`. Use
`conditioning_text` to give the text encoder the same clipped span. The
active representation appends a final answer contrast, mean log-probability
gain and the 10th, 50th and 90th percentiles of token NLL reduction.

Fit `SubspaceConsistentProjector.fit_train_only(train_features)` once, then
apply the frozen module to all splits. It masks dead coordinates, dampens
low-variance axes and returns exact zeros beyond the retained rank. With
centered data, 1,024 retained axes require at least 1,025 independent rows.

The [description](configs/t2l_sft_v03_descriptions.json) and
[support](configs/t2l_sft_v03_support.json) recipes differ only in regime.
