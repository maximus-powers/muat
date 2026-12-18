# A six-chart atlas of public checkpoints

[Results](RESULTS.md) gives the size of each observation tier and the
validation comparisons. [Analysis plan](ANALYSIS_PLAN.md) defines the
measurements and [protocol](PROTOCOL.md) specifies custody. Repository
count, distinct weight sets, observed checkpoints and eligible donor
lineages answer different questions. Treat a header estimate as a
prediction with no measured behavioral outcome.

## Verify an archive

With Python 3.11 or later, in this directory, run

```sh
sha256sum -c SHA256SUMS
python3 -S score_frozen.py
```

The replay checks the 111-file package inventory, portable catalog,
component assignments, direct screening evidence, propagated masks,
fit identities, donor manifest and development comparisons. Compare the
two output digests with the independently recorded pair. A sealed copy
contains no reserved cases. With both exported files present the same
command replays confirmation. A local replay cannot repeat a GPU pass or
attest the contents of a remote volume.

## Reproduction

Use an independent Modal volume mounted at `/atlas` in a clean CPU
sandbox with Python 3.11, Git, espeak-ng and DejaVu fonts. Mount a new
empty spool at `/spool`. Provide the Hub secret to the CPU sandbox.
Install the three workspace packages in editable mode at the recorded
revision. Run commands from this directory. The SDK driver in step 3
needs access to the same Modal workspace. Keep production volumes out
of the replication.

1. Install the CPU dependencies, verify the archive and regenerate
   the prompt register, paired inputs and exact job list on the empty volume.

   ```sh
   python -m pip install numpy==2.4.6 scipy==1.17.1 torch==2.8.0 \
     pyarrow==26.0.1 pillow==13.0.0 requests==2.34.2 aiohttp==3.14.5 \
     huggingface-hub==2.8.0 transformers==5.27.1 safetensors==0.8.0 \
     modal==1.7.0 pytest==9.2.0 mypy==2.5.0 types-requests ruff==0.14.9
   python -m pip install -e ../../behavioral-fingerprinting \
     -e ../../../03_behavioral_algebra/behavioral-algebra \
     -e ../../../04_weight_decoding/weight-decoding
   python reproduce.py setup
   ```

2. Recheck single-file object IDs and tensor geometries against pinned
   revisions. Inspect the legacy files in transient storage. Rerunning
   these commands reuses validated batches. The original survey scripts
   `catalog.py`, `roster.py` and `headers.py` are for sampling a new
   population. A moving download ranking cannot reproduce the snapshot.

   ```sh
   python reproduce.py ranges
   python binary.py
   ```

3. Commit the input volume before dispatch. From an authorized Modal
   SDK driver set `REPLICA` to the volume name created for step 1,
   beginning with `muat-study46-replica-`. Run the isolation check on one
   synthetic case and the parity check, then collect all live and masked
   responses. The launcher terminates
   its own sandboxes. A retry skips already published responses.

   ```sh
   python isolation.py "$REPLICA"
   python dispatch.py "$REPLICA"
   ```

4. Remount or reload the volume in the CPU sandbox. Recompute the
   partition, LogDet panel, spectra, projections, eligibility and validation.
   Compare `/atlas/bundle/manifest.json` and `validation.json` to the
   published development copy. Expect differences in wall times, hardware,
   floating point results and tar metadata. The replication starts with
   the accepted snapshot and does not rerun rejected candidates. A missing upstream revision or inaccessible gated
   checkpoint prevents exact replication.

   ```sh
   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python reproduce.py analyze
   python verify_bundle.py
   pytest -q
   mypy --strict .
   ruff check .
   ruff format --check .
   ```

## Using the data

The durable volume `muat-study46-omnimodal-160k-atlas-vol` holds
`bundle/manifest.json` and all referenced bundle artifacts. Match rows
by repository and revision. The four compressed catalog parts in this
directory preserve this order, including all declared parents, OIDs,
geometry summaries, split, tier and eligible suite names. Full verified
response paths are listed in `manifest.json`. Use `paired/` for the
two-view encoder measurements and `live/` for the other families. The
original single-view encoder pilot under `live/` stays out of the analysis.

* Study 47 should read only `bundle/clean_donors_manifest.json` and
  `bundle/donor_coordinates.npz`. Keys are lowercase repository names
  joined to the chart by a vertical bar. A suite must appear in that
  donor's quality map. Never infer global eligibility from manifest membership.
* Study 49 should use `bundle/atlas.parquet` and
  `bundle/eligibility.parquet` in identical row order. Preserve component
  boundaries and check the measurement tier. The columns of the Boolean
  matrix follow the 15 suite names after the identity columns.
* The reserved payload remains in separate custody. None of these
  reproduction commands claims a production run.
