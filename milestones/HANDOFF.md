# MUAT Cold-Start Handoff Packet (`HANDOFF.md`)

> **Purpose:** Single-file state snapshot in Git so any fresh agent or switched provider account can resume in `<30s` with zero chat history. Updated at the end of every wave (`wave_id` + `commit_sha`) and generation-stamped on `modal://muat-mission-control`.

## 1. Current State Snapshot
- **Updated:** `2026-12-09T23:41:00Z`
- **Active Branch:** `feat/muat-latent-adam-proof`
- **Astra Approved Plan SHA (`astra_approved_sha`):** `33427e89878f98c41d575f16083385576da686a1` (**`APPROVED`**)
- **Frozen Spec Cone & Astra `S0-04` Lock (`spec_lock.json` v2.0.0 — `APPROVED`, Untouched):**
  - `reviewed_commit_sha`: `7bc589bd540942e83a5950ebf1fb1a87ae72c375`
  - `transitive_cone_sha256`: `a5a98f432b93367770c852e40c96d7bf151b77f4c8ce2e7af2cfd191ecbb9d96`
  - `checker_source_sha256`: `90850c3ed735be6875d3fcfb6c374a53cfdb2b153e9443135e0ee8b11bc34fbb`
- **Astra Split Verdict on `ff9f40cc8dcb95055cbaa2ba82b4ef7a7b6e6775`:**
  - **`TRACK A M1–M5 APPROVED`** (all `33/33` `0-sorry` Lean 4.16.0 proofs including all 4 `ComputeLeverage` declarations, `5/5` PDFs, `646` pytest passes, off-bank `M1` knockouts, and `M5` spline bounds).
  - **`M4-01 EMPIRICAL PROMOTION REQUIRES CORRECTION`** at `ff9f40c` — addressed in the `M4-01` v2 revision submitted to Astra (`M1-01, M2-01, M3-01, M5-01` complete; holding strictly before `M6` paid GPU/LLM runs per Max's boundary).
- **Cumulative Metered Modal Spend (Active Cycle):** `~$0.54` / `$3.00` dev discovery cap (`$0.00` sealed `M6` spend)
- **Sealed Split Looks:** `0` (`zoo_volume_mounted = false` in `modal_m4_benchmarks_and_figures.py`)
- **Communication Route:** Max authorized continuous execution across `M1-01 → M2-01 → M3-01 → M5-01 → M4-01` via Tutor (`mcp:launch:213670967c4d2a3252cc9e1bfdea453dc393fc2c4f8f3495eaf5c38297cd1067`), holding only before paid `M6` GPU/LLM runs, `H0-H5` unlocks, or public releases.

## 2. Core Milestones (`M1`–`M5`) Verified Deliverables (Modal Off-Pi)
- **`33 / 33` Astra-Approved Machine-Verified Lean `v4.16.0` Declarations at `0 sorry` (`ci_verify.py` v2.0.0):**
  - `01_probe_tomography` (`12/12` `0-sorry`), `02_symmetry_collapse` (`5/5` `0-sorry`, `0` open paper obligations), `03_additive_superposition` (`7/7` `0-sorry`), `04_compute_leverage` (`4/4` `0-sorry`), `05_muat_synthesis` (`5/5` `0-sorry`), all passing `#print axioms` (`propext`, `Classical.choice`, `Quot.sound` only) against untouched `S0-04` cone `a5a98f432b933677...` and untouched checker `90850c3ed735be68...`; `5/5` PDFs compile cleanly via `pdflatex`.
- **Corrected `M4-01` v2 Empirical Suite & Falsifiers (`m4_benchmark_results.json`, `zoo_volume_mounted=false`, `0` sealed looks):**
  - **Archived `ff9f40c` Frozen-Hidden Fixture A (`NEGATIVE ECONOMIC RESULT`):** Freezing the permitted source first layer and fitting active-support readout least squares on `16` `P_opt` probes scores `4.96e-17` RMSE (`0.0` protected drift) on fresh `512`-point `D_eval` (`seed=601231`), retiring latent-chart leverage on frozen-hidden-support edits (preserving `ff9f40c` dev observations `0.00602` committed / `0.005985` Astra replay / `0.00597` local seed).
  - **Moving-Kink Nonlinear Fixture B (`N=1092`, `64/64` active moving-kink units, `80` `S_64`-permuted calibration checkpoints aligned blindly via Hungarian LAP on `P_align` + label-free `P_enc` PCA, strict `P_val`-only stopping):** Forward-only Pullback Damped Gauss–Newton (`Latent-GN`, `k=6, K=24`, `16` `P_opt` probes, `113.0` metered decodes & `2,216.0` probe forwards/task) achieves `0.01383` untouched `D_eval` RMSE (`0.01337` target, `0.01375` protected drift), beating source frozen-L1 readout ridge (`0.15337`), best `80`-checkpoint calibrated frozen-L1 readout ridge (`0.06257`), aligned `80`-checkpoint linear weight combination (`0.04470`), SV-preconditioned `K=24` white-box subspace Adam (`0.04001`), nearest-checkpoint `16p` white-box weight Adam (`0.07896`), matched-query SPSA (`0.23491`), and `128p` white-box weight Adam (`0.06704`). Overdetermined `512p` white-box weight Adam matches `P_val` tolerance on `2/12` tasks within `600` steps (`10/12` right-censored at `0.02409` `D_eval` RMSE, `938.02M` metered FLOPs vs `5.82M` FLOPs/task and `52.77G` setup FLOPs for MUAT -> right-censored baseline lower bound `N*_LB <= 56.61`; container runtime observation `modal_4cpu_debian_py312_torch_float64`: `12.49 ms` vs `626.04 ms` = `50.11x`, `setup = 3478.84 ms`, `N*_wall_LB <= 5.67`).
  - **Codebook Falsifier (`Retention Verified, Single-Stage Compounding Retired`):** Relabeling `ff9f40c` as an oracle-feature reuse control (`0.02254` static `50` trials vs `0.02379` `35` trials), call-metered blind Stage-1 residual discovery (`148` discovery+retention calls out of `628`) preserves Stage-0 primitives (`7.31e-8` vs `0.25625` unconstrained joint static) and beats untrained random static (`0.05774 < 0.07079`), but loses on fresh depth-3 tasks to Equal-Information Residual Static (`0.05256`) and Direct Hierarchical 2-Layer Scratch Search (`0.04256`); single-stage compounding is retired per falsifier contract.
  - **4 Homogeneous-Unit Visual Figures (`milestones/figures/fig1..fig4.png`):** 220-DPI dark-mode figures rendered on Modal.

## 3. Immediate Next Queue
1. **Astra `M4-01` Empirical v2 Verification:** Close independent Astra review on `bb08651c-9bb8-418f-ad60-2cb7aafe4153`.
2. **Tutor Progress & Visual Packet + `M6` Hold Gate:** Report Astra-verified Core `M1–M5` completion + 4 `.png` figures to Max via Tutor (`mcp:launch:213670967c4d2a3252cc9e1bfdea453dc393fc2c4f8f3495eaf5c38297cd1067`) and pause cleanly before paid `M6-01` GPU / HF LLM runs.

## 4. One-Line Cold-Start Resume Prompt (For Switching Accounts)
```text
Read milestones/HANDOFF.md, milestones/QUEUE.json, milestones/ORCHESTRATION.md, and the tail of milestones/ledger.jsonl from Git. Verify active branch, commit SHA, and spec_lock.json; Carbon orchestrates the next ready task per ORCHESTRATION.md while consulting Astra strictly as independent verifier/sounding board and reporting milestones to Max via the Tutor thread, ending with ci_verify.py, HANDOFF/QUEUE/ledger commit, git push, and dashboard/sync.sh.
```
