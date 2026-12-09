# MUAT Cold-Start Handoff Packet (`HANDOFF.md`)

> **Purpose:** Single-file state snapshot in Git so any fresh agent or switched provider account can resume in `<30s` with zero chat history. Updated at the end of every wave (`wave_id` + `commit_sha`) and generation-stamped on `modal://muat-mission-control`.

## 1. Current State Snapshot
- **Updated:** `2026-12-09T23:06:00Z`
- **Active Branch:** `feat/muat-latent-adam-proof`
- **Astra Approved Plan SHA (`astra_approved_sha`):** `33427e89878f98c41d575f16083385576da686a1` (**`APPROVED`**)
- **Frozen Spec Cone & Astra `S0-04` Lock (`spec_lock.json` v2.0.0 — `APPROVED`, Untouched):**
  - `reviewed_commit_sha`: `7bc589bd540942e83a5950ebf1fb1a87ae72c375`
  - `transitive_cone_sha256`: `a5a98f432b93367770c852e40c96d7bf151b77f4c8ce2e7af2cfd191ecbb9d96`
  - `checker_source_sha256`: `90850c3ed735be6875d3fcfb6c374a53cfdb2b153e9443135e0ee8b11bc34fbb`
- **Phase:** **Core Milestones `M1-01` through `M5-01` Built & `33/33` `0-sorry` Kernel-Verified on Modal** — **Submitted to Astra for Independent Core Sign-Off** (holding strictly before `M6` paid GPU/LLM runs per Max's boundary)
- **Cumulative Metered Modal Spend (Active Cycle):** `~$0.48` / `$3.00` dev discovery cap (`$0.00` sealed `M6` spend)
- **Sealed Split Looks:** `0`
- **Communication Route:** Max authorized continuous execution across `M1-01 → M2-01 → M3-01 → M5-01 → M4-01` via Tutor (`mcp:launch:213670967c4d2a3252cc9e1bfdea453dc393fc2c4f8f3495eaf5c38297cd1067`), holding only before paid `M6` GPU/LLM runs, `H0-H5` unlocks, or public releases.

## 2. Core Milestones (`M1`–`M5`) Verified Deliverables (Modal Off-Pi)
- **`33 / 33` Machine-Verified Lean `v4.16.0` Declarations at `0 sorry` (`ci_verify.py` v2.0.0):**
  - `01_probe_tomography` (`12/12` `0-sorry`), `02_symmetry_collapse` (`5/5` `0-sorry`, `0` open paper obligations), `03_additive_superposition` (`7/7` `0-sorry`), `04_compute_leverage` (`4/4` `0-sorry`), `05_muat_synthesis` (`5/5` `0-sorry`), all passing `#print axioms` (`propext`, `Classical.choice`, `Quot.sound` only) against the untouched `S0-04` frozen cone (`a5a98f432b933677...`) and untouched checker (`90850c3ed735be68...`).
  - All 5 LaTeX papers (`01..05/paper/main.tex`) updated to cite exact `0-sorry` Lean theorems while preserving honest disclosure of `open_paper_obligations`; `5/5` PDFs compile cleanly via `pdflatex` on Modal.
- **Upgraded `M1` Off-Bank Zeroed-Weight Scorer & `M4-01` Matched Benchmarks (`m4_benchmark_results.json`, `0` sealed looks):**
  - **Off-Bank Knockout Scorer (`x = 0.8 ∉ P_enc`, 24 fresh permuted/rescaled fixtures):** Independent zeroed-weight forward passes give `0.0` `Obs_1^ko` / `Obs_2^ko` max error vs `0.20` / `0.80` swapped negative controls and `0.10` / `0.40` lower-tier midpoint worst errors.
  - **4-Bank Subspace Pullback Latent Update (`N=1092, K=10, k=4`, 16 `P_opt` probes):** Achieves `0.00602` held-out `D_eval` RMSE (`0.00507` protected drift) in `18` verifier-only steps (`13.09 ms`), vs `0.09247` matched-query weight SPSA (`15.4×` higher error), `0.06441` same-16-probe white-box Weight Adam (`10.7×` overfit error), `0.59674` unaligned `S_64` task arithmetic, and `0.11683` Goodhart `P_enc`-reuse control; `128`-probe white-box Weight Adam needs `100.0` steps (`68.50 ms`) to match quality (`14.29×` FLOP reduction, `N* = 37.20`; `5.23×` wall-clock speedup, `N* = 53.65`).
  - **Living vs. Equal-Final-Capacity / Equal-Total-Cost Static Codebook (`dim 8`, `600` total verifier queries charged):** `0.0` retention drift on `Z^(0)`; beats `Z_static` on untouched shared-motif depth-3 tasks (`0.02379` vs `0.08921`) and fails as required on no-shared-motif control tasks (`0.57875` vs `0.53267`).
  - **4 Visual Figures (`milestones/figures/fig1..fig4.png`):** 220-DPI dark-mode figures rendered on Modal.

## 3. Immediate Next Queue
1. **Astra Core Verification (`M1-01..M5-01` `in_review`):** Complete independent Astra review on `bb08651c-9bb8-418f-ad60-2cb7aafe4153`.
2. **Tutor Progress & Visual Packet + `M6` Hold Gate:** Report Astra-verified Core `M1–M5` completion + 4 `.png` figures to Max via Tutor (`mcp:launch:213670967c4d2a3252cc9e1bfdea453dc393fc2c4f8f3495eaf5c38297cd1067`) and pause cleanly before paid `M6-01` GPU / HF LLM runs.

## 4. One-Line Cold-Start Resume Prompt (For Switching Accounts)
```text
Read milestones/HANDOFF.md, milestones/QUEUE.json, milestones/ORCHESTRATION.md, and the tail of milestones/ledger.jsonl from Git. Verify active branch, commit SHA, and spec_lock.json; Carbon orchestrates the next ready task per ORCHESTRATION.md while consulting Astra strictly as independent verifier/sounding board and reporting milestones to Max via the Tutor thread, ending with ci_verify.py, HANDOFF/QUEUE/ledger commit, git push, and dashboard/sync.sh.
```
