# MUAT Cold-Start Handoff Packet (`HANDOFF.md`)

> **Purpose:** Single-file state snapshot in Git so any fresh agent or switched provider account can resume in `<30s` with zero chat history. Updated at the end of every wave (`wave_id` + `commit_sha`) and generation-stamped on `modal://muat-mission-control`.

## 1. Current State Snapshot
- **Updated:** `2026-12-10T08:55:00Z`
- **Active Branch:** `feat/muat-latent-adam-proof`
- **Astra Approved Plan SHA (`astra_approved_sha`):** `33427e89878f98c41d575f16083385576da686a1` (**`APPROVED`**)
- **Frozen Spec Cone & Astra `S0-04` Lock (`spec_lock.json` v2.0.0 — `APPROVED`, Untouched):**
  - `reviewed_commit_sha`: `7bc589bd540942e83a5950ebf1fb1a87ae72c375`
  - `transitive_cone_sha256`: `a5a98f432b93367770c852e40c96d7bf151b77f4c8ce2e7af2cfd191ecbb9d96`
  - `checker_source_sha256`: `90850c3ed735be6875d3fcfb6c374a53cfdb2b153e9443135e0ee8b11bc34fbb`
- **Astra Approved Core `M1–M5` SHA (`astra_core_approved_sha`):** `66b0aa8175e99950ae4868f0e302f7d0ad3eedfd` (**`CORE M1-M5 APPROVED · M4-01 APPROVED`**)
- **Astra Approved & Closed `M6-01` (`Zoo-1` Phase 1 `#1–#3`):**
  - `m6_zoo1_phase1_method_freeze_sha`: `cfffd88a4e7c88ac4cdc170b77e90103337ba66a` (`v2` bundle `46e1f1d6...`, binding `8d7abb77...`, `0` virtual teachers)
  - `m6_zoo1_phase1_dispatch_approved_sha`: `26ef145ae77ef126441cf3a4ec187dddc890bc6b` (runner SHA-256 `852b5e39d4d2b8a835665cabfb224299fbfc90064268001960e883b73aa0a73f`, commitment `4c53243b9ea0816c62b9f83a6d4a2188b513ead4d01f598e48611c63f51a2acc`)
  - `m6_01_sealed_audit_approved_sha`: **`709319a9da69fddba7a656aa66fd64f4e1302fac`** (**`M6-01 SEALED AGGREGATE AUDIT APPROVED`** — receipt `3ac13df7b930593ac799f34cf96b8b4f055471fd95d1e424a5c0aec2524d9ebd`, `117/117` gate decisions, `56/56` paired margins, `14/14` scope checks, `$4.59302134 / $12.00` provider billing verified)
- **Astra Approved `9/9` `0-sorry` Lean `v4.16.0` Extension Package (`lean_extensions/MuatExtensions/`):**
  - `lean_extensions_approved_sha`: **`f1815c9619e18102faa47db441ec4cee1b21fb8a`** (**`9/9 LEAN EXTENSION PROOFS APPROVED`** — `Spec.lean` `3389073b...`, `Proofs.lean` `6448b526...`, `AddonSpec.lean` `88a7b9da...`, `AddonProofs.lean` `ae8815ae...`; `42/42` total `0-sorry` kernel-checked theorems across Core + Extensions; 2 reviewer-checked optional post-gate extensions queued in `lean_extensions/REVIEWER_QUEUED_OPTIONAL_CUBIC_FALLBACK.md`)
- **Phase:** **`M6-02A` (`~30K` `C1–C5` Dev Method Freeze & Full `(3072, 48, 4096, 3072)` Non-Escrow Surrogate Dummy Preflight COMPLETE — Submitted to Astra for Method-Freeze, `--mode generate-sealed-only` Approval & Escrow Commitment)**
- **Cumulative Metered Modal Spend:** Core cycle `$0.58 / $3.00` (closed); `M6-01` Phase 1 `$4.5930 / $12.00` (closed); `M6-02A` `C1–C5` settled `$3.0042` + `$0.4500` unsettled reservation = **`$3.4542 / $9.20`** (`$5.7458` headroom; S-ladder smoke `$0.0016`)
- **Sealed Split Looks:** `1` (`M6-01` `P_audit_sealed` permanently claimed and locked; **`0` looks and `0` `sealed_test` checkpoints generated yet on `M6-02A` `C1–C5` and `M6-02B` `S1–S6`**)
- **Overnight Authorization Boundary:** Max authorized autonomous execution via Tutor (`mcp:launch:213670967c4d2a3252cc9e1bfdea453dc393fc2c4f8f3495eaf5c38297cd1067`) through **`10.0M` unique parameters (`M6-02B` `S6`)** ONLY, with Astra (`bb08651c-9bb8-418f-ad60-2cb7aafe4153`) co-signing and auditing every rung. `M6-03` (`100M+` LLMs), `Zoo-3`, `H0–H5`, and public releases remain **strictly at `$0.00`**.

## 2. Summary of Completed Milestones (`M1–M5` + `M6-01` One-Look Sealed Audit)
- **Core `M1–M5` (`66b0aa8`):** `33/33` `0-sorry` Lean `v4.16.0` proofs, `5/5` PDFs, `646` pytest passes, `fig1..fig4`, Fixture A & single-stage codebook negatives archived, Fixture B structure-aware KRR positive control (`0.000452` RMSE, `7.84e-17` drift, `12/12` wins) verified.
- **`M6-01` (`Zoo-1` Phase 1 `#1–#3`, `3,072`-row `P_audit_sealed`, `0` Virtual Teachers in `v2` Primary):**
  - **`Exp #1` (Surgical Multi-Behavior Editing):** Passes on `sealed_seen_triple` (`99.96%` acc, `0.05%` flip, `max_prefix_ucb = 0.10%`). On untaught `sealed_zeroshot_triple` (`(A3,B2,C2)` & `(A3,B1,C1)`), `TinyTransformer` passes cleanly (`99.59%` acc, `0.81%` flip, `UCB = 1.30%`), while `TinyMLP` (`94.27%` acc, `7.18%` flip) pulls combined `max_individual_protected_prefix_ucb_95` to `6.10% > 5.0%` (`passes_functional_gate = false`; `TIE` with `Prototype Cmd Matched Real-Only` `99.47%`/`2.27%` UCB & `v1 Distill` `99.99%`; `+70.85 pp` `SUPERIOR` to `Gauge-Aligned KRR` `26.08%`).
  - **`Exp #2A` (Blind Out-of-Sample Discovery, `n = 78`):** `MUAT z24` (`0` count prior) scores `95.14%` active-variant acc (`LCB 92.00%`), `66.82%` 4-way nuisance UCB (`> 65.0%` by `1.82 pp`), `+18.10 pp` over permuted UCB (`< +20.00 pp` by `1.90 pp`) -> `EXPLORATORY_PARTIAL_ALIGNMENT_ONLY`, whereas `Linear PCA-24` achieves `100.0%` active LCB and `50.0%` nuisance UCB on prefix-routed `M-2` (retiring nonlinear discovery claims on prefix-routed discrete factor menus).
  - **`Exp #2B` (Disjoint Arithmetic on Untaught `(0,B2,C2)`, `n = 12`):** `MUAT z24 Real-Only` (`88.98%`, `C`-acq `69.49%`, gate `false`) is `SUPERIOR` to `Linear PCA-24` (`79.25%`, `+9.73 pp`), `Git-Re-Basin` (`29.04%`, `+59.94 pp`), `Probe-NN` (`74.45%`, `+14.54 pp`), and `Wide Raw-Prob` (`73.10%`, `+15.89 pp`), while `INFERIOR` (`-8.32 pp`) to `Param-Matched Raw-Prob` (`97.30%`, `PASS`); supplied-prior `MUAT z6 Real-Only` passes (`93.99%`, `LCB 92.24%`), beating `PCA-6 Real-Only` (`79.56%`) by `+14.44 pp`.
  - **`Exp #3` (Cross-Arch Translation `MLP <-> GRU <-> Transformer`, `n = 48` zero-shot):** `MUAT 192-Query Real-Only` achieves **`97.62%` active macro acc (`LCB 96.75%`, `PASS` across all `6/6` directed pairs)**, `SUPERIOR` to `Scratch 192-KD` (`30.92%`, `+66.70 pp`), `Calibrated Warm-Start 192-KD` (`75.17%`, `+22.45 pp`), and `42.7x`-query `8,192-KD` (`87.30%`, `+10.33 pp`), and `TIE` with `Prototype 192q Matched` (`99.56%`); `CLASS_LEVEL_TRANSLATION_ONLY` on twins (`median |D12| = 0`).

## 3. Immediate Next Queue (`M6-02A` `~30K` `C1–C5` -> `M6-02B` `30K..10M`)
1. **[DONE & APPROVED] `M6-01` Confirmatory Receipt & `ZOO1_PHASE1_REPORT.md`:** Approved by Astra at `709319a9da69fddba7a656aa66fd64f4e1302fac` (`117/117` gate decisions, `$4.593021 / $12.00`); bounded precision errata applied at `6a416fe`.
2. **[SUBMITTED FOR ASTRA METHOD-FREEZE & SEALED-GEN APPROVAL] `M6-02A` (`~30K` 5-Experiment Complexity Isolation `C1–C5`, Budget `≤ $9.20`):** Frozen bundle `frozen_c_suite_v2_51f13d9465a5.pt` (`ac3f615d13c9bdf7c122c0c231cf519d6eb69126fdea2a6328fcb3432a6dde8d`), `744` `dev/cal` checkpoints (`a5fca0123ee9d75621d92516e9f74c32b3facab747f22e044fc63a482af22f25`, `664/744` accumulated vs `661/744` first-wave, all `744` retained under intent-to-test), full `(3072, 48, 4096, 3072)` non-escrow surrogate dummy preflight & 3-container race (`1` open, `1` score; `0` sealed mounts), and fail-closed lowercase provider billing receipt (`$3.0042` settled + `$0.45` reserved = `$3.4542 / $9.20`) ready for Astra sign-off.
3. **[QUEUED] `M6-02B` (`S1: 30K -> S2: 100K -> S3: 300K [Wide/Deep + 2nd Arch] -> S4: 1M -> S5: 3M -> S6: <= 9.97M`):** Hard stop at `<= 10,000,000` unique parameters (`$0` on `M6-03` `100M+` LLMs).

## 4. One-Line Cold-Start Resume Prompt
```text
Read milestones/HANDOFF.md, milestones/QUEUE.json, milestones/06_empirical_and_open_llms/ZOO1_PHASE1_REPORT.md, milestones/06_empirical_and_open_llms/ZOO1_COMPLEXITY_AND_SCALING_PREREG.md, and the tail of milestones/ledger.jsonl. Continue autonomous overnight execution of M6-02A (~30K C1-C5) and M6-02B (30K->10M, hard stop <=10,000,000 params; $0 on Zoo-2/Zoo-3/H0-H5/public releases) with Astra co-signing manifests and auditing each one-look gate.
```
