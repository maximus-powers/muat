# Can a bridge predict an unseen view?

Use one checkpoint as the unit of observation and one connected ancestry
component as the unit of separation. The question is whether matching
views of the same checkpoint helps predict a different view on another
lineage. Even a good match may have little value when choosing donors.

## Population and observations

The population contains 160,000 distinct public Hub repository names at
immutable revisions. It is a convenience sample. The download-sorted
survey favors single-file safetensors uploads. Supplement it with pinned
multifile, large and cross-modal reference checkpoints. A public card
can describe gated weights. Record gating and require successful authorized
reads. Never enable remote model code. Reject missing or private records,
hosted scripts as loaders, conflicting identities, malformed ranges and
unknown object hashes. Record tags as declarations, not proofs of training
history. Quarantine unparented declared adapters and merges from the survey.
For OLMo, connect instruction tuning to its backbone as well as the
reported intermediate checkpoint. Missing intermediate evidence still
blocks eligibility.

Use the full sorted set of weight OIDs for each multifile checkpoint. Use
the first file for geometry and the Hub aggregate for parameter count.
Header shape statistics and ranges do not measure singular values of
weights. On legacy PyTorch releases, verify every transient file and read
tensor metadata with the restricted weights-only loader. Preserve no weights.

Connect declared parents, common external parents, known tuning or shared ancestry constraints in
`population.py`, adapters, merges and exact aliases. If contracting aliases
creates a directed cycle, exclude the nonreference uploads contributing
internal edges of the cycle and replenish from the same survey. Stop on a
cycle among reference checkpoints. Preserve exclusions. Use
`LineageDisjointSplitBuilder` on live rows grouped by full components,
then on remaining independent components. Starting at seed 46 use the
first seed with at least three fit bridges and one validation and one
reserved bridge per chart. Reject a component spanning two splits.
Unreported ancestry remains a possible source of dependence.

## Screening and custody

Direct diagnostic evidence is required for each suite. A missing report,
including one from an unmeasured ancestor or alias, denies eligibility.
The mask uses all declared parents on the alias-quotiented graph.
Only fit donors with a causal decoder and at least one eligible suite
can be exported. Every consumer must reapply the per-suite mask.

Stage 1 may collect the common panel, screening pairs and raw observations
for all lineages. It may fit on fit lineages and compare arms only on
validation lineages. Serialize the reserved case vectors without computing
any paired error, ranking or utility for them. Do not report reserved
selection outcomes. Five empty paths must remain empty during development.
In order they are the claim, intent, worker entry, worker output and export.

The sole scope is `full_hub_160k_behavioral_and_superposition_atlas_stage2`.
Its single-use authorization is
`human:88988207-ed6b-428e-923a-8d3985c20ef1:full_hub_160k_behavioral_and_superposition_atlas_stage2`.
Possession alone grants no execution. Before any claim an independent
reviewer must publish `referee.json` on `muat-study46-independent-audit`.
Both processes mount that volume read-only. Require the exact object
produced by `score_frozen.audit(binding)`, with an independent preclaim
pass for this scope and these two externally reviewed digests.

Use one coordinator in one ephemeral app, never concurrent submissions.
The CPU coordinator has no retries and is nonpreemptible. Verify the
immutable directory and remote bundle before recording an exclusive
claim and dispatch intent on `muat-study46-omnimodal-160k-atlas-vol`.
The isolated GPU worker has no retries, is preemptible and blocks the
network. It rechecks bindings, reloads `muat-study46-stage2-spool`, writes
an exclusive entry, flushes, fsyncs and commits before reading cases.
A redelivery must stop. A stale volume snapshot is not a distributed
mutex. The protocol depends on serialized submission and committed volume
visibility. Any interrupted claim or ambiguous publication halts production
for independent reconciliation. Never clear the marker or spawn a replacement.

The coordinator checks the committed worker output and exports the exact
bytes and digest. After export add only `heldout.json` and
`heldout.sha256` to the frozen directory. Replay must reproduce the
committed reserved cases and every metric. The independent digest pair
anchors provenance outside Git. Offline replay alone cannot authenticate
replacement of an entire self-consistent directory.
