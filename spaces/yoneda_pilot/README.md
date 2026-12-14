# Yoneda-v1 pilot

[Open the workbench](https://maximus-powers--yoneda-v1-pilot-workbench.us-east.modal.run)

The shared encoder maps a panel of observations to 128 coordinates. The workbench combines 131 prior Atlas conditions and nine fresh measurements. Some checkpoint names occur in both groups. The 500 Hub rows form a separate stratified metadata sample. A screening label describes a candidate execution path. Only the measured targets ran on an L40S.

## Reading the results

The frozen run passed 21 of 23 checks. Qwen disagreed on one ordered expert list in 128 high-margin cases. SmolLM2 succeeded on two of eight counterfactual color edits. Keep both failures in the scorecard. Gate 1 remains open.

- Vision retrieved 13/32 captions and speech retrieved 11/32 transcripts. Both exceeded their within-source permutation cutoffs. Ridge tied each top-1 score. Query rows are disjoint from support rows. Seen means a repeated class or transcript, with 12 seen and 20 unseen queries per modality. Image cues are templated CIFAR-100 descriptions.
- Both Mistral adapters loaded from their registered revisions. The merge projects each source's input factors away from the other task and 32 protection examples, then stacks the low-rank factors. The evaluation uses normalized full-label probabilities. The OLMoE transfer file is a task-specific residual in candidate-logit space. It requires the stored protection projection and the candidate ordering in `adapters.py`.
- Routing measurements use the last non-padding token of each caption in the final block. The 128 rows occupied 17 of 64 OLMoE experts and 4 of 60 Qwen experts. Alignment tests scramble a copy of one layer. Router-row information resolves silent experts. The test covers a known symmetry of a single model.
- The editor replays 255 subsets per target with a fixed protected panel. The two halves of that panel are available for inspection. Each file stores projected rows and residual values. For final-block weighted keys in expert order apply `(keys @ projected_keys.T) @ values` to the final residual. A dense receiver has one path. Turning off the overlay restored the in-memory state hash and original predictions. The web rollback checks the receipt and restores the base selection. Tiny negative KL readings below 4e-8 in magnitude reflect numerical roundoff.
- The original auxiliary drift field compared a delta with a base vector. Discard that field in the raw edit JSON. The workbench uses a separate post-run calculation from the saved routed traces over the full 128 captions. The receipt reports the resulting change in the block output and encoder code. This diagnostic has no effect on any gate.

## Cost interpretation

The reference mix is 60% compact checkpoints, 30% LoRAs and 10% Mistral, OLMoE or Qwen backbones. Timings include a volume load, adapter attachment where applicable, and one warm 128-probe pass. The cached strategy groups adapters on one Mistral base. The comparison reloads that base for each adapter. The L40S, four CPU cores and 32 GiB memory total $2.4352 per hour. The 10k and 50k rows extrapolate sequential execution. Hub staging, queueing, incompatible repos, growing the panel and multi-node frontier models fall outside these timings. The largest measured model has 14.32B total parameters.

## Reproducibility

The registered source is commit `c8f78cd5897e12f5052bb783836e2209b01a6ded`. It pins the inputs, source checksums, splits and launch rules in [preregistration.json](preregistration.json). [pilot_receipt.json](pilot_receipt.json) holds the release file hashes and all measured gates. The CPU study uses the expanded census database from the pinned Hub snapshot. The sampling query is in `readiness.py`. Its round-robin ordering balances populated modality, size and architecture cells. Status frequencies should not be extrapolated to the entire Hub.

The private volume holds the committed seeds, media, model pins, native traces, source and release. The launch lock permits one call for the registration. Large public weight shards are temporary staging inputs. The read-only web app needs the release and UI directories only. The live check resolves the pinned public revision and replays the shared trunk from cached probe tokens, with a global allowance of 12 requests. Custom live edits are queued.

Install the behavioral package in editable mode and use the pinned environments in `dispatch.py` and `deploy.py`. Run `python -m pytest -q` and `ruff check .` in this directory. Run `python smoke.py URL` to check the three live tabs, paired queries, artifact hashes, two-rule replay, rollback and the screening filter against the mounted release.
