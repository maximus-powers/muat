# Flagship 1 v1.10 pre-dispatch addendum

This amendment preserves the [registered scientific protocol](FLAGSHIP1_HYPER_DECODER_PREREG.md),
the [frozen census](flagship1_phase1a_census.json) and all 20 historical manifest and
receipt files through v1.9 (21 frozen JSON artifacts total). The v1.9 CPU preflight
verified 114 tests across 4 test files (`flagship1_phase1a_falsifier_receipt_v1_9.json`).
This v1.10 addendum extends verification to 5 test files, adding the
[v1.10 witnesses](../../model_zoo/muat_lib/tests/test_flagship1_v1_10.py), and grants no
spending or publication approval.

## Dispatch, budget and hard resource limits

The [launcher](../scripts/modal_flagship1_hyper_decoder.py) accepts only the v1.10
manifest and receipt for live Stage-1B dispatch (`--mode cpu-preflight-v1-10` emits the
v1.10 artifacts without overwriting existing files). The CPU preflight verifies all 21
historical digests, passes all 5 test files (including the
[v1.9 witnesses](../../model_zoo/muat_lib/tests/test_flagship1_v1_9.py) and
[v1.10 witnesses](../../model_zoo/muat_lib/tests/test_flagship1_v1_10.py)) and exercises
22 real Hub nodes with 256 probes each. Dispatch checks canonical bytes, non-empty
64-hex reviewed manifest and receipt pins, and the receipt's manifest digest and
boolean success flags before binding any reservation. Each GPU worker and isolated judge
regenerates and digest-checks that v1.10 manifest.

Production decorators bind exact equal hard-limit `(cpu, cpu)` and `(memory, memory)`
tuples plus explicit `startup_timeout` ceilings verified by AST:

- `run_stage1b_fit_gpu_worker`: `gpu="L4"`, `cpu=(4.0, 4.0)`, `memory=(32768, 32768)`,
  `timeout=3600`, `startup_timeout=120` (4 workers: `$4.9020672`).
- `run_stage1b_eval_gpu_worker`: `gpu="L4"`, `cpu=(4.0, 4.0)`, `memory=(32768, 32768)`,
  `timeout=2400`, `startup_timeout=120` (3 workers: `$2.4905664`).
- `run_flagship1_isolated_cpu_code_judge_remote` /
  `run_flagship1_isolated_cpu_code_judge_stream_remote`: `gpu=None`, `cpu=(2.0, 2.0)`,
  `memory=(4096, 4096)`, `timeout=600`, `startup_timeout=120`, `block_network=True`,
  `secrets=[]`, `volumes={}` (2 workers: `$0.1600000`; production Wave-3 invocations stream
  64 KiB UTF-8 JSON slices via `remote_gen` to avoid external blob uploads under
  `block_network=True`, verified on `ap-vsSsZ7qMXpfPDjhNt2snce` with manifest
  `f168eb80d3a820d1d50c98d65d964c249f61c11335ae86e3ced6453b101228c7` and receipt
  `d0c9dc486777a6d209575e97d8a04cb51cdb9db66e96ceabfcbec00472f84b4c`).
- `run_phase1a_v1_8_cpu_preflight`: `cpu=(16.0, 16.0)`, `memory=(16384, 16384)`,
  `timeout=720`, `startup_timeout=30` (`$0.187500` ceiling-rounded reservation).

The exact published resource+startup Stage-1B upper bound is `$7.5526336`, rounded up to
an authoritative `$7.600000` reservation. Accounting for `$19.750712` reconciled study
spend (including `$0.39682456` for `ap-vGKGOip4T7jwIBGe0KovQW`), `$0.187500` for the
v1.10 CPU preflight, `$0.250000` for review and egress allowance, and `$7.600000` for
Stage-1B (`$27.788212` projected upper bound), the prospective post-review live study
and project ceilings are `$28.50` and `$61.50` (each independently bounded by its
authoritative registry counterpart). Historical builders v1.1-v1.9 retain their original
caps and byte-exact digests.

## Single-writer fit bank and Wave-2 provenance

Each launch claims a fresh directory under `/vol/stage1b_runs/<run_id>/`. An explicit
resume with a matching manifest creates a fresh attempt below that directory. Within
Wave 1, Shard 1 is the sole writer of canonical `fit_only/fit_splits.pt` and
`fit_only/fit_splits_meta.json`; Shard 2 persists and hash-verifies its fit split cache
exclusively inside a private `/tmp` temporary directory, writing zero files under
`stage_dir / "fit_only"`. Both Shard 1 and Shard 2 embed symmetric `fit_binding`
records (including `fit_bank_sha256`, `manifest_sha256`, `fit_dataset_revisions`,
`node_revisions`, and `d_eval_items_accessed == 0`), write matching sidecar `.json`
digest proofs, and return `fit_bank_sha256` for driver-level Wave-1 parity checking.
Wave-2 Shard 3 loads the existing canonical `fit_only/fit_splits.pt` read-only (never
rebuilding it silently) and validates both Shard-1 and Shard-2 bundles and sidecar
proofs against the live `fit_bank_sha256` before loading any HF subject checkpoint.

## Checkpoint, trajectory, LoRA and Atlas evidence

1. Select the native target before loading. Require checked HF loading information
   and the frozen key and shape digest. Reject missing trainable weights, mismatches,
   load errors and unknown extra weights. Allow tied omissions only with a serialized
   source and a live alias. Account separately for computed buffers and unused heads.
2. Quantize each distinct view from an immutable copy of its original storage.
   Restore original pointers, offsets, sizes, strides and bytes after every scheme,
   including interrupted runs. Release references before loading another subject.
3. For every measured node, reconcile the frozen census with executed parameters,
   serialized buffers, unused heads and duplicate tied tensors. Count each tensor
   once after the census's storage and tied-head deductions. Reject nonzero residuals.
   Report live parameter and forward dtypes separately from compression. Preserve
   the native readout, including sequence-classification logits for saved task heads.
4. Canonicalize PEFT LoRA module stems deterministically (exact stem first, optional
   `vit.`/`bert.` wrapper stripping, and legacy HF ViT `encoder.layer.<i>.*` to v5
   `layers.<i>.{attention.{q,k,v,o}_proj,mlp.fc{1,2}}` mapping) while rejecting target
   collisions. Full adapter matches proceed to full-panel measurement; partial trunk
   matches or adapters with unmatched paired stems, orphan keys, non-LoRA extra tensors,
   or unhonored `modules_to_save` task heads are explicitly excluded as
   `EXCLUDED_PARTIAL_ADAPTER_OR_UNHONORED_HEAD` (`is_full_adapter_match=False`,
   `included_in_stored_weight_edit_count=False`) with all unmatched stems and heads
   disclosed and original weights restored byte-for-byte.
