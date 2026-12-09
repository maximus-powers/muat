# MUAT Cold-Start Handoff Packet (`HANDOFF.md`)

> **Purpose:** Single-file state snapshot in Git so any fresh agent or switched provider account can resume in `<30s` with zero chat history. Updated at the end of every wave (`wave_id` + `commit_sha`) and generation-stamped on `modal://muat-mission-control`.

## 1. Current State Snapshot
- **Updated:** `2026-12-09T21:48:00Z`
- **Active Branch:** `feat/muat-latent-adam-proof`
- **Astra Approved Plan SHA (`astra_approved_sha`):** `33427e89878f98c41d575f16083385576da686a1` (**`APPROVED`**)
- **Frozen Spec Cone & Astra `S0-04` Lock (`spec_lock.json` v2.0.0 — `APPROVED`):**
  - `reviewed_commit_sha`: `7bc589bd540942e83a5950ebf1fb1a87ae72c375`
  - `transitive_cone_sha256`: `a5a98f432b93367770c852e40c96d7bf151b77f4c8ce2e7af2cfd191ecbb9d96`
  - `checker_source_sha256`: `90850c3ed735be6875d3fcfb6c374a53cfdb2b153e9443135e0ee8b11bc34fbb`
- **Phase:** **Sprint 0 Complete (`S0-00` through `S0-06` ALL DONE)** — **Holding at Max Gate #2** (awaiting Max's greenlight via Tutor before launching `M1-01` & `M2-01` proof waves)
- **Cumulative Metered Modal Spend (Active Cycle):** `~$0.26` / `$3.00` dev discovery cap (`$0.00` sealed `M6` spend)
- **Sealed Split Looks:** `0`
- **Communication Route:** Max interacts exclusively via Tutor thread `mcp:launch:213670967c4d2a3252cc9e1bfdea453dc393fc2c4f8f3495eaf5c38297cd1067`.

## 2. Sprint 0 Verified Deliverables & Carry-Forward Evidence Labels
- **Pinned Lean `v4.16.0` + Mathlib `v4.16.0` NVMe Build & Zero-Trust CI (`milestones/scripts/ci_verify.py`):**
  - Replayed baseline `SymmetryCollapse.lean:25:13` failure (`OBS-006`), cached NVMe Modal image (`full_build ≈ 21.6s`, `incremental_leaf ≈ 5.6s`, `falsifier ≈ 8.2ms`).
  - `4` of `33` 1-to-1 typed declarations verified at `0 sorry` under `#print axioms` whitelist (`probe_gauge_and_cross_arch_invariant`, `pairwise_anchor_margin_refuted_d3`, `separable_b2_linear_edit_positive_control`, `dual_mode_and_ordered_history`); `29` remaining `sorry` obligations across `01..05/lean/*/Proofs.lean`; Astra independently replayed all 33 kernel bindings on Modal and granted **`S0-04 APPROVED`**.
- **Pluggable Zoo Factory, Cached `Zoo-0` v1.1.0, & Blinded Kickoff Diagnostics (`S0-05` & `S0-06`):**
  - `108` audited subjects (`19` gauge groups, 4-bank **row-level disjointness**, opaque `blind_view`) cached at `modal://muat-zoos/zoo_0_v1` and uploaded privately (`private=True`) to HF `maximuspowers/muat-zoo-0-v1` (commit `db581e93346aedf1da57c0f80ba5b86c82e42f6c`).
  - Astra independently replayed Diagnostics 1 & 2 on dev subjects using `P_enc` only (`8/8` finite-difference predictor vs `4/8` constant vs `0/8` swapped; independent zeroed-weight forwards `0.0` direct vs `0.25` swapped vs `0.125` I/O midpoint).
- **Mandatory Carry-Forward Evidence Labels (`spec_lock.json`):**
  1. `modal_zoo0_sprint0.py:541-544` (`obs1_permitted_w2_ko_err`) is labeled an **exact readout control** on controlled dev fixtures; replace with independent zeroed-weight forward passes + swapped readout on fresh evaluator-only material/IDs before promoting any empirical prediction claim.
  2. M4 `SubspaceEditErrorDecompositionStmt` is labeled a **three-term comparison inequality** over arbitrary intermediate points; optimizer gap, best achievable error, and speedup claims require defined optimization problems and `M4-01` evidence.
  3. Recheck any `ci_verify.py` edits (differing from `checker_source_sha256 = 90850c3ed735be68...`) independently and compare compiler-reported dependencies before inheriting `S0-04` sign-off on later proof commits.

## 3. Immediate Next Queue (Carbon Dispatches All Execution)
See [`milestones/QUEUE.json`](QUEUE.json) for full DAG:
1. **Max Gate #2 (Pending via Tutor `mcp:launch:213670967c4d2a3252cc9e1bfdea453dc393fc2c4f8f3495eaf5c38297cd1067`):** Await Max's authorization to launch **`M1-01`** (`01_probe_tomography` 11 remaining `sorry`s) and **`M2-01`** (`02_symmetry_collapse` 4 remaining `sorry`s) bounded Hydrogen/Neon leaf-prover waves against the frozen `Spec/*.lean` cone.

## 4. One-Line Cold-Start Resume Prompt (For Switching Accounts)
```text
Read milestones/HANDOFF.md, milestones/QUEUE.json, milestones/ORCHESTRATION.md, and the tail of milestones/ledger.jsonl from Git. Verify active branch, commit SHA, and spec_lock.json; Carbon orchestrates the next ready task per ORCHESTRATION.md while consulting Astra strictly as independent verifier/sounding board and reporting milestones to Max via the Tutor thread, ending with ci_verify.py, HANDOFF/QUEUE/ledger commit, git push, and dashboard/sync.sh.
```
