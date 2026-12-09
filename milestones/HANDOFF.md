# MUAT Cold-Start Handoff Packet (`HANDOFF.md`)

> **Purpose:** Single-file state snapshot in Git so any fresh agent or switched provider account can resume in `<30s` with zero chat history. Updated at the end of every wave (`wave_id` + `commit_sha`) and replayably synced to `modal://muat-mission-control`.

## 1. Current State Snapshot
- **Updated:** `2026-12-09T20:42:00Z`
- **Active Branch:** `feat/muat-latent-adam-proof`
- **Astra Approved Plan SHA (`astra_approved_sha`):** `33427e89878f98c41d575f16083385576da686a1` (**`APPROVED`** — pinned so moving branch HEAD cannot silently inherit approval for unreviewed spec changes)
- **Phase:** Behavior-First Roadmap & All Pre-Kickoff Fixes **APPROVED by Astra** — **Awaiting Max Kickoff Authorization**
- **Repo / Spend Gate:** All `.lean` files remain untouched (`18` open `sorry`s; `SymmetryCollapse.lean:25:13` baseline failure unedited). Hold all Sprint 0 proof waves & paid Modal runs until Max explicitly greenlights kickoff.
- **Cumulative Modal Spend (Active Cycle):** `$0.00` science/zoo spend (Cap: `≤$3.00/cycle` dev discovery after kickoff; `$0` sealed `M6` spend)
- **Sealed Split Looks:** `0`

## 2. Verification Distinguished by Commit Generation
- **Verified at Current Planning Revision (Modal Off-Pi):**
  - `ruff check --select E,F,I,W,UP,B,FURB,PLW dashboard/modal_app.py` → `All checks passed! (exit 0)`
  - `pdflatex -interaction=nonstopmode -halt-on-error main.tex` across all 5 updated working blueprints (`01..05`) → `5/5 OK`
  - Live Modal Mission Control routes (`/overview`, `/contracts/roadmap`, `/papers/03_additive_superposition`, `/learn/dual-mode-decoding`, `/qc`, `/api/health`, `/api/state`, `/api/ops`, `/api/milestone/03_additive_superposition/pdf`) → `9/9 HTTP 200`
- **Prior-Baseline Checks Recorded Earlier at `9e7ad67` / `85c4c2a` (Not Re-Run in This Docs Revision):**
  - `pytest -q` (`646 passed`), `@muat/docs` TypeScript check (`exit 0`), 165-file evidence checksum verification (`0` failures), and baseline Lean `4.16.0` failure reproduction at `SymmetryCollapse.lean:25:13`.

## 3. Immediate Next Queue (First Tasks After Kickoff — Carbon Dispatches All Execution)
See [`milestones/QUEUE.json`](QUEUE.json) for full DAG (`owner_role` = execution owner; `independent_reviewer` = separate verifier):
1. **`S0-01` (`owner: carbon`, `reviewer: astra`):** Freeze the two single-source edit statements + indistinguishable-pair counterexample in `Spec/*.lean` (no `: True` stubs).
2. **`S0-02` (`owner: neon`, `reviewer: astra`):** Restore pinned Lean 4.16 build (`SymmetryCollapse.lean:25:13`), wire `Spec/` vs. `Proofs/` split + targeted Mathlib imports on cached Modal `.olean` volume, and measure baseline compile/falsifier latency.
3. **`S0-03` (`owner: neon`, `reviewer: astra`):** Build `ci_verify.py` (sole writer of verified badges) + revision-stamped `checkpoint_wave.py` (verifying matching `wave_id`/`commit_sha` across Git, `ledger.jsonl`, and `modal://muat-mission-control`).
4. **`S0-04` (`reviewer_gate: astra`):** Independent blind back-translation on comment-stripped `Spec/*.lean` before any Tier-1 Hydrogen proof wave launches.
5. **`S0-05` (`owner: neon`, `reviewer: astra`):** Refactor `model_zoo/dataset_generation/` into `TaskSpec`/`ArchSpec`/`SignatureProtocol`/`ZooAuditGate` and generate cached `Zoo-0` (`~$1–$2` Modal `.map()` → Modal Vol + HF), unlocking `Zoo-0` diagnostics.

## 4. Pending Human & Independent-Verifier Gates
- **Astra Pre-Kickoff Plan Gate:** **`APPROVED`** (`astra_approved_sha = 33427e89878f98c41d575f16083385576da686a1`).
- **Max Gate #1 (Kickoff — ACTIVE):** Approve Sprint 0 execution (`S0-01..S0-06`) & `≤$3/cycle` Track B development budget.
- **Max Gate #2 (Post-`S0-04`):** Review blind back-translated `M1–M3` specs before launching Hydrogen leaf-prover waves.

## 5. One-Line Cold-Start Resume Prompt (For Switching Accounts)
```text
Read milestones/HANDOFF.md, milestones/QUEUE.json, milestones/ORCHESTRATION.md, and the tail of milestones/ledger.jsonl from Git. Verify active branch, commit SHA, and gates; Carbon orchestrates the next ready task per ORCHESTRATION.md while consulting Astra strictly as independent verifier/sounding board, ending with a revision-stamped HANDOFF/QUEUE/ledger commit, git push, and dashboard/sync.sh.
```
