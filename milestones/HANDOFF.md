# MUAT Cold-Start Handoff Packet (`HANDOFF.md`)

> **Purpose:** Single-file state snapshot in Git so any fresh agent or switched provider account can resume in `<30s` with zero chat history. Updated at the end of every wave (`wave_id` + `commit_sha`) and generation-stamped on `modal://muat-mission-control`.

## 1. Current State Snapshot
- **Updated:** `2026-12-09T21:16:00Z`
- **Active Branch:** `feat/muat-latent-adam-proof`
- **Astra Approved Plan SHA (`astra_approved_sha`):** `33427e89878f98c41d575f16083385576da686a1` (**`APPROVED`**)
- **Frozen Spec Cone (`spec_lock.json` v2.0.0):** `a5a98f432b93367770c852e40c96d7bf151b77f4c8ce2e7af2cfd191ecbb9d96` (covers `lean-toolchain`, `lakefile.toml`, `lake-manifest.json`, recursive project `Spec/*.lean` DAG, 33 1-to-1 `(theorem, *Stmt)` inventory bindings, `open_paper_obligations`, and `checker_version = 2.0.0`)
- **Phase:** Sprint 0 R2 Hardening Complete (`S0-01`, `S0-02`, `S0-03`, `S0-05`, `S0-06` **DONE**) — **Running `S0-04` R2 Astra Blind Back-Translation**
- **Cumulative Metered Modal Spend (Active Cycle):** `~$0.24` / `$3.00` dev discovery cap (`$0.00` sealed `M6` spend)
- **Sealed Split Looks:** `0`
- **Communication Route:** Max interacts exclusively via Tutor thread `mcp:launch:213670967c4d2a3252cc9e1bfdea453dc393fc2c4f8f3495eaf5c38297cd1067`.

## 2. Sprint 0 Verified Deliverables (Modal Off-Pi)
- **Pinned Lean `v4.16.0` + Mathlib `v4.16.0` Build & Zero-Trust CI (`milestones/scripts/ci_verify.py`):**
  - Replayed baseline `SymmetryCollapse.lean:25:13` failure (`OBS-006`), replaced monolithic `import Mathlib` with targeted imports on NVMe-cached Modal image (`full_build = 35.44s`, `incremental_leaf = 8.57s`, `falsifier = 15.867ms`).
  - `4` of `33` declarations verified at `0 sorry` with clean `#print axioms`; `29` remaining `sorry` obligations across `01..05/lean/*/Proofs.lean` (`blind_spec_review_done` tracked distinctly from `orthogonal_search_done`, and paper-level promotion gated on `open_paper_obligations`).
- **Pluggable Zoo Factory & Cached `Zoo-0` v1.1.0 (`S0-05` & `S0-06`):**
  - `model_zoo/dataset_generation/zoo_factory.py` (`TaskSpec`, `ArchSpec`, `SignatureProtocol`, `ZooAuditGate`) enforces 4-bank **row-level disjointness** and opaque SHA-256 `blind_view` with per-field whitelisting; `108` audited subjects cached at `modal://muat-zoos/zoo_0_v1` and uploaded privately to HF (`maximuspowers/muat-zoo-0-v1`, commit `db581e93346aedf1da57c0f80ba5b86c82e42f6c`).
  - Empirical blinded knockout & independent coupled forward-pass feasibility diagnostics (with clipping-aware `[0.05, 0.1]` gains and failing `0.50` constant / `0.00` swapped negative controls) recorded in `milestones/01_probe_tomography/zoo0_manifest.json` (`0` sealed looks).

## 3. Immediate Next Queue (Carbon Dispatches All Execution)
See [`milestones/QUEUE.json`](QUEUE.json) for full DAG:
1. **`S0-04` (`in_progress`, `reviewer: astra`):** Receive Astra's blind back-translation on comment-stripped `Spec/*.lean` (`cone = 36106ee44745...`) and record sign-off in `milestones/spec_lock.json`.
2. **Max Gate #2 (via Tutor thread):** Report Sprint 0 + `S0-04` completion to Max via Tutor (`mcp:launch:213670967c4d2a3252cc9e1bfdea453dc393fc2c4f8f3495eaf5c38297cd1067`) before launching `M1-01` / `M2-01` Hydrogen leaf-prover waves.

## 4. One-Line Cold-Start Resume Prompt (For Switching Accounts)
```text
Read milestones/HANDOFF.md, milestones/QUEUE.json, milestones/ORCHESTRATION.md, and the tail of milestones/ledger.jsonl from Git. Verify active branch, commit SHA, and spec_lock.json; Carbon orchestrates the next ready task per ORCHESTRATION.md while consulting Astra strictly as independent verifier/sounding board and reporting milestones to Max via the Tutor thread, ending with ci_verify.py, HANDOFF/QUEUE/ledger commit, git push, and dashboard/sync.sh.
```
