# MUAT Cold-Start Handoff Packet (`HANDOFF.md`)

> **Purpose:** Single-file state snapshot in Git so any fresh agent or switched provider account can resume in `<30s` with zero chat history. Updated at the end of every wave (`wave_id` + `commit_sha`) and generation-stamped on `modal://muat-mission-control`.

## 1. Current State Snapshot
- **Updated:** `2026-12-10T00:05:00Z`
- **Active Branch:** `feat/muat-latent-adam-proof`
- **Astra Approved Plan SHA (`astra_approved_sha`):** `33427e89878f98c41d575f16083385576da686a1` (**`APPROVED`**)
- **Frozen Spec Cone & Astra `S0-04` Lock (`spec_lock.json` v2.0.0 — `APPROVED`, Untouched):**
  - `reviewed_commit_sha`: `7bc589bd540942e83a5950ebf1fb1a87ae72c375`
  - `transitive_cone_sha256`: `a5a98f432b93367770c852e40c96d7bf151b77f4c8ce2e7af2cfd191ecbb9d96`
  - `checker_source_sha256`: `90850c3ed735be6875d3fcfb6c374a53cfdb2b153e9443135e0ee8b11bc34fbb`
- **Astra Decisions on `ff9f40c` & `0aadc69`:**
  - **`TRACK A M1–M5 APPROVED`** (`33/33` `0-sorry` Lean 4.16.0 proofs from the byte-identical reviewed cone, `646` pytest passes, `tsc`, `5` root Ruff targets, `5/5` PDFs, off-bank `M1` knockouts, and `M5` spline bounds).
  - **`FIXTURE A NEGATIVE & BOUNDED SINGLE-STAGE CODEBOOK NEGATIVE ACCEPTED`** at `0aadc69`.
  - **`M4-01` Bounded Reporting & Paired-Control Closure (`v3`):** Archives Astra's Structure-Aware Gaussian-KRR Native Block Compiler positive control on block-separable Fixture B while retiring `Latent-GN`-specific advantage, retiring numeric `N*` crossover claims, labeling evaluation banks truthfully as unsealed development diagnostics/checks, separating `25,600` setup decoder backward samples from `819,200` native probe pairs, scoring all 4 real residual-static retention checks, and plotting exact Lean witness-point errors & certified bounds on Figure 1.
- **Cumulative Metered Modal Spend (Active Cycle):** `~$0.58` / `$3.00` dev discovery cap (`$0.00` sealed `M6` spend)
- **Sealed Split Looks:** `0` (`zoo_volume_mounted = false`)
- **Communication Route:** Max authorized continuous execution across `M1-01 → M2-01 → M3-01 → M5-01 → M4-01` via Tutor (`mcp:launch:213670967c4d2a3252cc9e1bfdea453dc393fc2c4f8f3495eaf5c38297cd1067`), holding strictly before paid `M6` GPU/LLM runs, `H0-H5` unlocks, or public releases.

## 2. Core Milestones (`M1`–`M5`) Verified Deliverables (Modal Off-Pi)
- **`33 / 33` Astra-Approved Machine-Verified Lean `v4.16.0` Declarations at `0 sorry` (`ci_verify.py` v2.0.0):**
  - `01_probe_tomography` (`12/12` `0-sorry`), `02_symmetry_collapse` (`5/5` `0-sorry`, `0` open paper obligations), `03_additive_superposition` (`7/7` `0-sorry`), `04_compute_leverage` (`4/4` `0-sorry`), `05_muat_synthesis` (`5/5` `0-sorry`), all passing `#print axioms` against untouched `S0-04` cone `a5a98f432b933677...` and checker `90850c3ed735be68...`; `5/5` PDFs compile cleanly via `pdflatex`.
- **Scoped `M4-01` v3 Development Evaluation & Falsifiers (`m4_benchmark_results.json`, `zoo_volume_mounted=false`, `torch.set_num_threads(1)`, `0` sealed looks):**
  - **Fixture A (`ff9f40c` Frozen-Hidden Archive — `NEGATIVE ECONOMIC RESULT`):** `16`-probe active-support frozen-L1 readout least squares reaches `4.96e-17` RMSE (`0.0` protected drift) on multiply-viewed dev diagnostic `seed=601231`, retiring latent-chart leverage on frozen-hidden-support edits.
  - **Fixture B (`0aadc69` Block-Separable `64/64` Moving-Kink MLP — Structure-Aware Native Compilation Positive Control; `Latent-GN` & Numeric `N*` Crossover Retired):** Sorting units purely by observable `(argmax |w2|, supp(w1), b1)`, fitting a `P_val`-selected Gaussian kernel-ridge map from `16`-probe editable-channel `P_opt` responses to aligned editable weights across `80` `S_64`-permuted calibration checkpoints, and copying the source protected block achieves `0.000452` holdout-check RMSE (`0.000640` target, `7.84e-17` protected drift on `seed=88293741`; `0.000460` on `seed=601231`, and `0.000358` vs `0.01357` on `0aadc69`'s coupled-RNG task draw), winning all `12/12` tasks over blind-LAP `Latent-GN` (`0.01322` holdout / `0.01327` diagnostic, `113` decodes & `2,216` forwards/task), SV-scaled `K=24` white-box subspace Adam (`0.03541`), aligned `80`-ckpt linear weight combination (`0.04316`), best `80`-ckpt frozen-L1 readout ridge (`0.06863`), source frozen-L1 readout (`0.19475`), `2,456`-forward weight SPSA (`0.29400`), `128p` white-box Adam (`0.07972`), and `600`-step right-censored `512p` white-box Adam (`11/12` censored, `0/12` taskwise target+protected matches, `0.02989` RMSE, unseen matched cost `b = null`). Setup metering separates `25,600` decoder backward samples from `819,200` native probe pairs (`5.04G` MAC proxy); numeric `N*` crossover claims are retired (`numeric_crossover_N_star = null`).
  - **Codebook Falsifier (`Residual Retention Verified, Single-Stage Compounding Retired`):** Both residual forms preserve Stage-0 primitives within `< 2e-7` across all 4 real scored checks (`7.31e-8` Living vs `1.78e-7` Equal-Info Residual Static at `148` real scored Stage-1 calls, vs `0.25625` unconstrained joint static), while Living (`0.05774`, `628` calls) loses on fresh depth-3 tasks to Equal-Info Residual Static (`0.05256`, `628` calls) and Direct Hierarchical 2-Layer Scratch Search (`0.04256`, `624` calls); single-stage compounding is retired.
  - **4 Visual Figures (`milestones/figures/fig1..fig4.png`):** Figure 1 plots exact Lean witness-point errors (`0.50`, `2.00`, `1.00`) & certified Lean bounds (`>= 0.25` width-1 floor, `<= 1.22e-4` `m=32` spline bound; exact `q=v=1/128` error `6.10e-5` vs grid max `5.86e-5`); Figure 4 plots `P_val`-only trajectories, Pareto MAC-vs-RMSE without censored `N*` extrapolation, and the retired codebook compounding falsifier.

## 3. Immediate Next Queue
1. **Astra Final `M4-01` / Combined Core Closure:** Verify bounded v3 closure on `bb08651c-9bb8-418f-ad60-2cb7aafe4153`.
2. **Tutor Progress & Visual Packet + `M6` Hold Gate:** Report Astra-verified Core `M1–M5` completion + 4 `.png` figures to Max via Tutor (`mcp:launch:213670967c4d2a3252cc9e1bfdea453dc393fc2c4f8f3495eaf5c38297cd1067`) and pause cleanly before paid `M6-01` GPU / HF LLM runs.

## 4. One-Line Cold-Start Resume Prompt (For Switching Accounts)
```text
Read milestones/HANDOFF.md, milestones/QUEUE.json, milestones/ORCHESTRATION.md, and the tail of milestones/ledger.jsonl from Git. Verify active branch, commit SHA, and spec_lock.json; Carbon orchestrates the next ready task per ORCHESTRATION.md while consulting Astra strictly as independent verifier/sounding board and reporting milestones to Max via the Tutor thread, ending with ci_verify.py, HANDOFF/QUEUE/ledger commit, git push, and dashboard/sync.sh.
```
