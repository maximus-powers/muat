# Flagship 1 Stage-1B (`v1.10`) Execution Provenance & Multi-Pass Disclosure

- **Canonical Run Directory:** `milestones/06_empirical_and_open_llms/stage1b_runs/stage1b_v1_10_f168eb80_20261212T1719Z`
- **Pinned `v1.10` Dispatch Manifest SHA-256:** `f168eb80d3a820d1d50c98d65d964c249f61c11335ae86e3ced6453b101228c7`
- **Pinned `v1.10` CPU Preflight Receipt SHA-256:** `d0c9dc486777a6d209575e97d8a04cb51cdb9db66e96ceabfcbec00472f84b4c`
- **Sealed Pre-Eval Freeze SHA-256:** `6c35c145b455a63517dd3e7f62f0216d83aac21806b012cb23fd42a6f3704718`
- **Live Fit-Bank SHA-256:** `96b8bc540e943fecbd85a7141b853166b392386eded2b520d63137bc1e8398ef`
- **Selected Weights & Frozen Readouts SHA-256:** `e4bdb5db814ecf8455744e559d31b148daf1aaa03f292c77e91d11037610112c`
- **Pinned One-Way Quarantine Exclusion Index SHA-256:** `e6a1cb9f4e2a0202b92eb0c95154873f3e609dc45f1289167007c6244f22806d`

## 1. Assembled Output Artifacts & Verbatim SHA-256 Digests

| Artifact | Relative Path | Bytes | SHA-256 |
|---|---|---|---|
| Stage-1B Empirical Report (`543` cells verified) | `milestones/06_empirical_and_open_llms/stage1b_runs/stage1b_v1_10_f168eb80_20261212T1719Z/FLAGSHIP1_STAGE1_REPORT.md` | `14,377` | `4eda75e3c5a1295334651eb59caa2757068f1ba8abffe0e6335b30420cd6000e` |
| Stage-1B Results Bundle | `milestones/06_empirical_and_open_llms/stage1b_runs/stage1b_v1_10_f168eb80_20261212T1719Z/flagship1_stage1_results_v1_10.json` | `33,686,014` | `7a673568be246336ebf21a4c8729c95020c2f2b418766892bd5ded4c40eeb695` |
| MUAT Hugging Face Behavioral Atlas (`238` nodes: `193` measured Stage-1 + `45` Stage-2 metadata slots) | `milestones/06_empirical_and_open_llms/stage1b_runs/stage1b_v1_10_f168eb80_20261212T1719Z/muat_hf_atlas.json` | `28,149,244` | `b617cd12877f6248917971890c15fd00a272941e4c8b326476d38126cc102b81` |

Both isolated CPU code judge receipts are also persisted on private Modal Volume `muat-flagship1-hyper-decoder` at `stage1b_runs/stage1b_v1_10_f168eb80_20261212T1719Z/judge_1.json` and `stage1b_runs/stage1b_v1_10_f168eb80_20261212T1719Z/judge_2.json` (`0` public Hugging Face uploads).

## 2. Full Stage-1B Execution Chain & Post-Freeze Single-Look Integrity

1. **Prior Quarantined Attempt (`ap-IteSNFeIIYQizkRDCf615L`):**
   - `TextContaminationFirewall` aborted at Wave-3 startup on `2` exact text prompt collisions between `D_kl_train/val` and `D_eval_benchmark` (`gsm8k` + `arc_challenge`) before any held-out model forward pass or score was computed (`0` held-out scores).
   - The entire prior directory (`fit_splits.pt`, trained weights, and selected `z*`) was quarantined; only the pinned one-way SHA-256 exclusion digest index (`e6a1cb9f...22806d`, containing hashes only and zero prompt/answer strings) was carried forward to rebuild disjoint `fit_splits.pt` (`96b8bc54...`) from scratch.
2. **Primary Fit, Freeze, & Wave-3 Pass-1 Run (`ap-PExCR89JcqPQyfpuWnjn13`, Commit `a6c79e2d7d0e5c148545891be428ffcbe1faa216`):**
   - Completed Wave 1 (`Shards 0, 1, 2`) and Wave 2 (`Shard 3`) cleanly from scratch (`193 / 199` Stage-1 nodes sensed, `0` mandatory failures), sealing `pre_eval_freeze_manifest.json` (`6c35c145...`) at `2026-12-12 18:24:56 UTC` with `held_out_eval_items_scored_at_freeze_time = 0`.
   - Wave 3 (`Shards 4, 5, 6`) verified `TextContaminationFirewall` (`txt_overlaps = 0, vis_overlaps = 0, p_enc_overlaps = 0`), committed `eval_only/eval_splits.pt`, and persisted `48 / 56` (`85.7%`) 6-digest-bound arm receipts (`14 / 14` Vision arms in `eval_results/` and `34 / 42` LLM 640-prompt arms in `eval_candidates/`) before hitting the `2400s` worker timeout at `19:05:06 UTC`. Partial interrupted generation times on the `3` uncached boundary arms at timeout are unknown and labeled `unknown_interrupted_at_2400s_timeout` in Section 7 of `FLAGSHIP1_STAGE1_REPORT.md`. Wave-1/Wave-2 durations reflect logged stdout for Shard 2 (`3292.2s`) and Volume mtime deltas (`2319.0s`, `402.0s`, `666.0s`) for Shards 0, 1, and 3, with unlogged pre-timeout memory marked `unknown_pre_timeout_ap-PExCR89JcqPQyfpuWnjn13`.
3. **Wave-3 Post-Freeze Continuation Pass 2 (`ap-sUaM064XyMUFG2IhggN6Tf`, Commit `3ebf9872cf355dc342165117a636ce9886d7f67e`):**
   - Executed with `--wave3-post-freeze-only` (`0` Wave-1 or Wave-2 dispatches; `pre_eval_freeze_manifest.json` verified immutable).
   - Verified all `48` persisted receipts via 6-digest checks, completed the remaining `8` deterministic (`do_sample=False`) LLM arms (`443.1959s` on Shard 4, `1377.3500s` on Shard 5, `917.3913s` on Shard 6) to reach `56 / 56` (`14 / 14` Vision + `42 / 42` LLM), and committed `shard4_eval.json`, `shard5_eval.json`, and `shard6_eval.json`.
   - Passed `validate_wave3_cross_shard_pairing_and_roster`, completed Judge #1 (`Shard 4`, `2,880` coding jobs) in memory without persisting `judge_1.json`, and stopped before Judge #2 executed Python code when Modal's `> 2 MiB` input serializer attempted external CloudFront `blob_download` under `block_network=True`.
4. **CPU-Only Isolated Judges & Report Assembly (`ap-AZ39LPlmfIlkvEnWUVc4FU`, Commit `d58b291bcf1ef45cc194962355d79bbb435b8df9`):**
   - Executed with `--wave3-judges-only` (`0` GPUs; read-only verification of `6c35c145...` freeze, `14 + 42` receipts, `0` prior `judge_{1,2}.json`, and all `shard{4,5,6}_eval.json` arm digests).
   - Replayed Judge #1 (`2,880` coding jobs, `196.6776s`, reproducing its previously unpersisted return from `ap-sUaM064XyMUFG2IhggN6Tf`) and executed Judge #2 (`5,184` coding jobs + 1,000-draw hierarchical `0.25 x 4` paired bootstrap + LOFO + Atlas and `543`-cell verified report assembly, `440.4339s`) via LZMA/Queue pure-gRPC input and 64 KiB streaming output under `gpu=None, block_network=True, secrets=[], volumes={}`.
