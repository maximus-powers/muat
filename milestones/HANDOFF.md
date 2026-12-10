# MUAT Cold-Start Handoff Packet (`HANDOFF.md`)

> **Purpose:** Single-file state snapshot in Git so any fresh agent or switched provider account can resume in `<30s` with zero chat history. Updated at the end of every wave (`wave_id` + `commit_sha`) and generation-stamped on `modal://muat-mission-control`.

## 1. Current State Snapshot
- **Updated:** `2026-12-10T01:28:00Z`
- **Active Branch:** `feat/muat-latent-adam-proof`
- **Astra Approved Plan SHA (`astra_approved_sha`):** `33427e89878f98c41d575f16083385576da686a1` (**`APPROVED`**)
- **Frozen Spec Cone & Astra `S0-04` Lock (`spec_lock.json` v2.0.0 — `APPROVED`, Untouched):**
  - `reviewed_commit_sha`: `7bc589bd540942e83a5950ebf1fb1a87ae72c375`
  - `transitive_cone_sha256`: `a5a98f432b93367770c852e40c96d7bf151b77f4c8ce2e7af2cfd191ecbb9d96`
  - `checker_source_sha256`: `90850c3ed735be6875d3fcfb6c374a53cfdb2b153e9443135e0ee8b11bc34fbb`
- **Astra Approved Core `M1–M5` SHA (`astra_core_approved_sha`):** `66b0aa8175e99950ae4868f0e302f7d0ad3eedfd` (**`CORE M1-M5 APPROVED · M4-01 APPROVED`**)
- **Phase:** **`M6-01` (`Zoo-1` Phase 1: Experiments #1–#3) — `224/224` `train_cal` Wave GENERATED (`TinyMLP` `100%`, `TinyGRU` `93.75%->100%`, `TinyTransformer` `100%`; `$0.46 / $3.00` Spent) & v4 Balanced/Escrow Manifest Locked (`25ee314f...`, `12,288`-Row Escrow Reserve `3aedcd90...`) — Awaiting Astra Private `P_audit_sealed` Commitment & Remaining `278`-Slot Approval** (`Zoo-1` Phase 2 #4–#5, `Zoo-2`/`Zoo-3` LLMs, `H0–H5` Horizons, and public releases remain **HELD at `$0.00`**)
- **Cumulative Metered Modal Spend:** Core cycle `$0.58 / $3.00` (closed); `M6` Phase 1 **`$0.46 / $12.00` cap** (`$0.4566 / $3.00` generation sub-cap incl. `$0.01` Astra CPU allowance)
- **Sealed Split Looks:** `0`
- **Communication Route:** Max authorized `Zoo-1` Phase 1 (`Exp #1–#3`, `≤$12.00` Modal cap) via Tutor (`mcp:launch:213670967c4d2a3252cc9e1bfdea453dc393fc2c4f8f3495eaf5c38297cd1067`) immediately following Astra's combined Core `M1–M5` approval (`66b0aa8175e99950ae4868f0e302f7d0ad3eedfd`).

## 2. Core Milestones (`M1`–`M5`) Verified & Astra-Approved Deliverables
- **`33 / 33` Machine-Verified Lean `v4.16.0` Declarations at `0 sorry` (`ci_verify.py` v2.0.0, Independently Replayed by Astra):**
  - `01_probe_tomography` (`12/12` `0-sorry`), `02_symmetry_collapse` (`5/5` `0-sorry`, sole milestone with `0` remaining paper-level obligations), `03_additive_superposition` (`7/7` `0-sorry`), `04_compute_leverage` (`4/4` `0-sorry`), `05_muat_synthesis` (`5/5` `0-sorry`), all using only `Classical.choice`, `Quot.sound`, `propext` against untouched cone `a5a98f432b933677...` and checker `90850c3ed735be68...`. `5/5` LaTeX PDFs, `646` pytest tests, docs `tsc`, and `5` root Ruff targets all pass.
- **Scoped Development Evidence & Falsifiers (`m4_benchmark_results.json`, Byte-Identical Replay of All Non-Timing Fields & 4 PNGs by Astra):**
  - **`M1` Off-Bank Internal Seismology (`x = 0.8 ∉ P_enc`, 24 fresh fixtures):** Independent zeroed-weight forward passes give `0.0` `Obs_1^ko` / `Obs_2^ko` max error vs `0.20` / `0.80` swapped controls and `0.10` / `0.40` lower-tier midpoint worst errors.
  - **`M5` Constructive ReLU-Spline Native Synthesis (`m ∈ {1..32}`):** Sampled grid maxima strictly obey certified Lean `0-sorry` upper bounds `5/(4m^2)` and `1/(8m^2)` (`m=32` certified UB `1/8192 ≈ 1.22e-4`, exact `q=v=1/128` error `1/16384 ≈ 6.10e-5`, sampled grid max `5.86e-5`), plus noisy `2η + 1/(8m^2)` stability and certified `>= 1/4` width-1 floor.
  - **`M4-01` Fixture A (`ff9f40c` Frozen-Hidden Archive — `NEGATIVE ECONOMIC RESULT`):** `16`-probe active-support frozen-L1 readout least squares reaches `4.96e-17` RMSE (`0.0` protected drift), retiring latent-chart leverage on frozen-hidden-support edits.
  - **`M4-01` Fixture B (`0aadc69` / `66b0aa8` Block-Separable `64/64` Moving-Kink MLP — Constructive Structure-Aware Native Compilation Positive Control; `Latent-GN` & Numeric `N*` Crossover Retired):** Observable unit canonicalization + `P_val`-selected Gaussian KRR from `16`-probe editable-channel `P_opt` responses to aligned editable weights + copied source protected block achieves `0.000452` holdout-check RMSE (`0.000640` target, `7.84e-17` protected drift on `seed=88293741`), winning `12/12` tasks over blind-LAP `Latent-GN` (`0.01322`), SV-scaled `K=24` white-box subspace Adam (`0.03541`), aligned `80`-ckpt linear weight combination (`0.04316`), best `80`-ckpt frozen-L1 readout ridge (`0.06863`), `2,456`-forward SPSA (`0.29400`), and `600`-step right-censored `512p` white-box Adam (`11/12` censored, `0/12` taskwise target+protected matches, `0.02989` RMSE, unseen matched cost & numeric `N*` crossover `null`). *(Carry-forward note: the `12/12` assertion is a regression check for this archived draw; future families must log either outcome.)*
  - **`M4-01` Codebook Falsifier (`Residual Retention Verified, Single-Stage Compounding Retired`):** Both residual forms preserve Stage-0 primitives within `< 2e-7` across 4 real scored checks (`7.31e-8` Living vs `1.78e-7` Equal-Info Residual Static at `148` real scored Stage-1 calls, vs `0.25625` unconstrained joint static), while Living (`0.05774`, `628` calls) loses on fresh depth-3 tasks to Equal-Info Residual Static (`0.05256`, `628` calls) and Direct Hierarchical 2-Layer Scratch Search (`0.04256`, `624` calls); single-stage compounding is retired.

## 3. Immediate Next Queue (`M6` Phase 1 Authorized `≤ $12.00`)
1. **Astra Preregistration Check (`M6-01`):** Review `milestones/06_empirical_and_open_llms/ZOO1_PHASE1_PREREG.md` with Astra (`bb08651c-9bb8-418f-ad60-2cb7aafe4153`) before training any `Zoo-1` checkpoints.
2. **Generate SGD-Trained `Zoo-1` Phase 1 Population (`train_cal/`, `dev_val/`, physical air-gapped `sealed_test/`)** across `TinyMLP`, `TinyGRU`, `TinyTransformer` on Modal + private HF (`maximuspowers/muat-zoo-1-phase1-v1`).
3. **Execute `Exp #1` (Surgical Editing), `Exp #2` (Unsupervised Discovery & Model Arithmetic), and `Exp #3` (Cross-Architecture Translation)** on `dev_val/`, freeze all encoders/decoders, run one-time `sealed_test/` audit with Astra, and report back to Max via Tutor (`M6-02` Phase 2 #4–#5, `M6-03` LLMs, `H0–H5`, and public releases strictly held at `$0`).

## 4. One-Line Cold-Start Resume Prompt (For Switching Accounts)
```text
Read milestones/HANDOFF.md, milestones/QUEUE.json, milestones/ORCHESTRATION.md, and the tail of milestones/ledger.jsonl from Git. Verify active branch, commit SHA, spec_lock.json, and astra_core_approved_sha=66b0aa8175e99950ae4868f0e302f7d0ad3eedfd; hold paid M6-01 GPU/LLM runs, H0-H5 horizons, and public releases until Max explicitly authorizes Gate #3, consulting Astra as independent verifier and syncing via dashboard/sync.sh.
```
