# MUAT Cold-Start Handoff Packet (`HANDOFF.md`)

> **Purpose:** Single-file state snapshot in Git so any fresh agent or switched provider account can resume in `<30s` with zero chat history. Updated at the end of every wave (`wave_id` + `commit_sha`) and generation-stamped on `modal://muat-mission-control`.

## 1. Current State Snapshot
- **Updated:** `2026-12-09T21:16:00Z`
- **Active Branch:** `feat/muat-latent-adam-proof`
- **Astra Approved Plan SHA (`astra_approved_sha`):** `33427e89878f98c41d575f16083385576da686a1` (**`APPROVED`**)
- **Frozen Spec Cone (`spec_lock.json`):** `36106ee4474528a9911d75e72e85f712377d323a4b2c391d8be656bfe59385c1` (comment-stripped `Spec/*.lean` across `01..05`; `0` `: True` stubs, `0` `sorry`s in `Spec.lean`)
- **Phase:** Sprint 0 Infrastructure, Lean 4.16 Build, Zero-Trust CI & `Zoo-0` Complete (`S0-01`, `S0-02`, `S0-03`, `S0-05`, `S0-06` **DONE**) — **Running `S0-04` Astra Blind Back-Translation**
- **Cumulative Metered Modal Spend (Active Cycle):** `~$0.18` / `$3.00` dev discovery cap (`$0.00` sealed `M6` spend)
- **Sealed Split Looks:** `0`
- **Communication Route:** Max interacts exclusively via Tutor thread `mcp:launch:213670967c4d2a3252cc9e1bfdea453dc393fc2c4f8f3495eaf5c38297cd1067`.

## 2. Sprint 0 Verified Deliverables (Modal Off-Pi)
- **Pinned Lean `v4.16.0` + Mathlib `v4.16.0` Build & Zero-Trust CI (`milestones/scripts/ci_verify.py`):**
  - Replayed baseline `SymmetryCollapse.lean:25:13` failure (`OBS-006`), replaced monolithic `import Mathlib` with targeted imports on NVMe-cached Modal image (`full_build = 35.44s`, `incremental_leaf = 8.57s`, `falsifier = 15.867ms`).
  - `4` Sprint 0 declarations verified at `0 sorry` with clean `#print axioms` (`probe_gauge_and_cross_arch_invariant`, `pairwise_anchor_margin_refuted_d3` refuting `OBS-001`, `separable_b2_linear_edit_positive_control`, and `dual_mode_and_ordered_history` for `OBS-004`/`OBS-005`); `24` remaining `sorry` obligations across `01..05/lean/*/Proofs.lean`.
- **Pluggable Zoo Factory & Cached `Zoo-0` (`S0-05` & `S0-06`):**
  - `model_zoo/dataset_generation/zoo_factory.py` (`TaskSpec`, `ArchSpec`, `SignatureProtocol`, `ZooAuditGate`) passed Ruff (`exit 0`) and generated `108` audited subjects (`19` gauge-twin groups, `4`-role isolated probe banks, `0` sealed looks) cached at `modal://muat-zoos/zoo_0_v1` and uploaded privately to HF (`maximuspowers/muat-zoo-0-v1`, commit `011034db2d8455061a5b0b4e8b3ad7a91e6f5590`).
  - All 3 kickoff diagnostics recorded in `milestones/01_probe_tomography/zoo0_manifest.json`.

## 3. Immediate Next Queue (Carbon Dispatches All Execution)
See [`milestones/QUEUE.json`](QUEUE.json) for full DAG:
1. **`S0-04` (`in_progress`, `reviewer: astra`):** Receive Astra's blind back-translation on comment-stripped `Spec/*.lean` (`cone = 36106ee44745...`) and record sign-off in `milestones/spec_lock.json`.
2. **Max Gate #2 (via Tutor thread):** Report Sprint 0 + `S0-04` completion to Max via Tutor (`mcp:launch:213670967c4d2a3252cc9e1bfdea453dc393fc2c4f8f3495eaf5c38297cd1067`) before launching `M1-01` / `M2-01` Hydrogen leaf-prover waves.

## 4. One-Line Cold-Start Resume Prompt (For Switching Accounts)
```text
Read milestones/HANDOFF.md, milestones/QUEUE.json, milestones/ORCHESTRATION.md, and the tail of milestones/ledger.jsonl from Git. Verify active branch, commit SHA, and spec_lock.json; Carbon orchestrates the next ready task per ORCHESTRATION.md while consulting Astra strictly as independent verifier/sounding board and reporting milestones to Max via the Tutor thread, ending with ci_verify.py, HANDOFF/QUEUE/ledger commit, git push, and dashboard/sync.sh.
```
