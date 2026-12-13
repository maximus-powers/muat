# Changelog

## 0.3.0 — Behavioral probes in functional SFT

- Evaluated four trained arms and the adapter-disabled base on 28 reused
  development tasks from 18 families. The adapted 4,000-step recipe used
  family-balanced sampling, equal example weights and uniform LoRA scaling.
  Only the description regime ran.
- The sole decision arm, `muat_probes`, missed the assignment threshold
  (+0.022277 NLL margin, $p = 0.243876$). GTE passed the specificity
  component only ($p = 0.005899$). Preemption left `passive_backbone` at
  2,000 steps and `constant` at 2,500, both unevaluated. The comparison
  ended incomplete with zero downstream items scored.
- On the training bank, undoing whitening improved family margins but
  reduced task retrieval. The consistency check failed. No SFT rerun
  followed.
- CPU replay isolated a module-order mismatch across all six checkpoints.
  The original restart logs could not establish the cause. `StepCheckpoint`
  now reports individual failures and supplies the saved order before
  hypernetwork construction.

See the [development results, diagnostic and digests](README.md#behavioral-probes-in-functional-sft-030)
and [training protocol](SFT.md).

## 0.2.0 — Functional SFT medium swap

- The adapted study evaluated four restored hypernetworks and the unadapted
  base on 28 development tasks from 18 unseen families. After 2,500 steps,
  all four produced diverse adapters and positive specificity margins.
- The decision arm, `muat_probes_concat`, scored 1.184528 matched versus
  1.225297 off-family (+0.040769). Of 10,000 random assignments, 1,258 did
  at least as well ($p = 0.125887$). This tests family specificity. The
  0.000914 lead over `gte` (1.185442) is descriptive.
- Off-family pairings retained 99.60% of the NLL reduction from `origin`
  (11.485731). Shared adaptation could explain much of the gain. The
  decision arm missed $p < 0.05$. Neither control completed training or was
  evaluated (`shuffled`, `constant`). The original worker timed out without
  saving either control, and the continuation stopped before training either
  control. The seven-arm comparison remains
  incomplete. No downstream items were opened or scored, including OpenBookQA.

See the [development results and checkpoint digests](README.md#functional-sft-medium-swap-020).

## 0.1.0

### Empirical results

- **Released checkpoint.** The full 500-item OpenBookQA evaluation scored
  74.40% versus 54.40% for the base model. Documented the head-order
  correction and vLLM adapter scale. Only OpenBookQA ran.
- **Adapted reconstruction.** All five media failed the family-disjoint
  dev gate. The runner exported description-based adapters and opened
  zero downstream items. The results include both action-error controls
  and the family permutation test.
- **Static generalist.** Gate 0 failed. On dev, the refined constant control
  (0.4572) exceeded the behavioral decoder (0.4493). The original worker
  opened the 788-item panel and disconnected before saving or returning
  scores. Replay stopped on a BF16 mismatch before generation. There are
  no confirmatory results.

See [Empirical Results](README.md#empirical-results) for the tables,
interpretation, source revisions and artifact digests.

### Reproduction

- Corrected the checkpoint layout documentation. Resume disclosures identify
  the source run and artifact hashes without a service-specific application ID.
- The runner defaults to the study ID `text_to_lora`. Existing registries can
  select their configured ID with `--study-id` or `MUAT_STUDY_ID`.
