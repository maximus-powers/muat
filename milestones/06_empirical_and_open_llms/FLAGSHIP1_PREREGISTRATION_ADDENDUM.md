# Flagship 1 v1.9 pre-dispatch addendum

This amendment preserves the [registered scientific protocol](FLAGSHIP1_HYPER_DECODER_PREREG.md),
the [frozen census](flagship1_phase1a_census.json) and all 18 historical manifest and
receipt files through v1.8. It grants no spending or publication approval.

## Dispatch and storage

The [launcher](../scripts/modal_flagship1_hyper_decoder.py) accepts only the v1.9
manifest and receipt. The CPU preflight must verify 19 historical digests, pass the
[production witnesses](../../model_zoo/muat_lib/tests/test_flagship1_v1_9.py) and
exercise 22 real Hub nodes with 256 probes each. The manifest extends the pinned
v1.8 roster deterministically. Dispatch checks the canonical bytes, non-empty
64-hex reviewed manifest and receipt pins, and the receipt's manifest digest and
success flags before binding the reservation. Each GPU worker and isolated judge
regenerates that manifest.

The live study and project ceilings are $27.00 and $60.00. Each is independently
limited by its registry counterpart. The $7.35 reservation still requires explicit
approval and an authoritative entry. Historical builders retain their original caps.

Each launch claims a fresh directory under `/vol/stage1b_runs/<run_id>/`. An explicit
resume with a matching manifest creates a fresh attempt below that directory. The
launcher never reopens a prior freeze for writing. Optional shard 1 reuse requires a
v1.9 fit-only bundle, a matching digest and matching source revisions. Isolated judges
receive no volume mount. The launcher saves their results under the run directory.

## Checkpoint, trajectory and Atlas evidence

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
