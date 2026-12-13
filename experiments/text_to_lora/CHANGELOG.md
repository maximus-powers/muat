# Changelog

## Empirical results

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

## Reproduction

- Corrected the checkpoint layout documentation. Resume disclosures identify
  the source run and artifact hashes without a service-specific application ID.
- The runner defaults to the study ID `text_to_lora`. Existing registries can
  select their configured ID with `--study-id` or `MUAT_STUDY_ID`.
