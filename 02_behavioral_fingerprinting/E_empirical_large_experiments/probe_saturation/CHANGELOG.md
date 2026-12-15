# Changelog

## 2026-12-15

- Recorded the [inconclusive result](README.md) on 200 models and the
  120-parent sensitivity panel. Added the [ordered roster decisions](panel.json)
  and [spectral, prediction and reference summaries](study_summary.json).
- Collection began at `5516cea9b7f79ded764b126fc3ebd13f87e96fbb`.
  A tokenizer parse failure stopped loading at index 111. Revision
  `ebc7099ec3ea574abe4fafe71abc55cbc29cc95c` recorded this class of
  unsupported tokenizer before inference and checked the earlier receipts.
- A native configuration check stopped loading at index 191. Revision
  `bb178064b60128b65a0822f83790e1c2fb41a013` recorded the invalid
  combination of 512 hidden units and nine attention heads without
  altering the model. Each interrupted load was charged again on retry.
  The earlier receipts, model order, prompts, scoring and analysis stayed
  fixed. The panel records the signed changes and receipt hashes.
