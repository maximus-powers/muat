# MUAT Cold-Start Handoff Packet (`HANDOFF.md`)

> **Purpose:** Single-file state snapshot so any fresh agent or switched provider account can resume in `<30s` with zero chat history. Overwritten at the end of every wave and synced to Git + `modal://muat-mission-control`.

## 1. Current State Snapshot
- **Updated:** `2026-12-09T20:14:00Z`
- **Active Branch:** `feat/muat-latent-adam-proof` (base HEAD `9e7ad67`, Draft PR: https://github.com/maximus-powers/muat/pull/1)
- **Phase:** Behavior-First Roadmap & Robustness Locks Staged — **Awaiting Final Astra Sign-Off + Max Kickoff Approval**
- **Repo / Spend Gate:** Hold all Sprint 0 proof waves & paid Modal runs until (1) Astra approves the staged roadmap diff and (2) Max explicitly greenlights kickoff.
- **Cumulative Modal Spend (Active Cycle):** `$0.00` (Cap: `≤$3.00/cycle` dev discovery; `$0` sealed `M6` spend)
- **Sealed Split Looks:** `0`

## 2. Last Completed Wave
- **`W0-PLAN` (Roadmap & Process Lock):**
  - Converged 4-way (`Carbon × Astra × Neon × Process Architect`) on behavior-first MUAT spine (`ROADMAP.md`), witness contracts (`WITNESS_CONTRACTS.md`), 6-Lock + 3-Valve + Astra-hardened protocol (`ORCHESTRATION.md`), 4-rung empirical zoo ladder (`MODEL_ZOOS.md`), one-way `H0–H5` horizon firewall (`APPLICATION_GATES.md`, `SCALE_EXTRAPOLATION.md`), failure memory (`OBSTRUCTIONS.md`), and incubation archive (`CANDIDATES.md`).
  - Carbon is currently finalizing the Mission Control dashboard update (`dashboard/modal_app.py`, `dashboard/ui.html`) and submitting the unified diff for Astra's final pre-kickoff check.

## 3. Immediate Next Queue (First Tasks After Kickoff)
See [`milestones/QUEUE.json`](QUEUE.json) for full dependency DAG:
1. **`S0-01` (`carbon`):** Freeze the two single-source edit statements + one indistinguishable-pair counterexample in `Spec/*.lean` (hash-locked semantic cone).
2. **`S0-02` (`neon`):** Restore pinned Lean 4.16 build (`SymmetryCollapse.lean:25:13` failure), wire `Spec/` vs. `Proofs/` split + targeted Mathlib imports on cached Modal `.olean` volume, and measure baseline incremental build + falsifier latency.
3. **`S0-03` (`neon`):** Deploy deterministic `ci_verify.py` (sole writer of `project_state.json`: `lake build`, `0 sorry`, `#print axioms` whitelist, non-tautology AST check, compiling witness, sharpness falsifier) + `scripts/checkpoint_wave.py` (`git commit && git push` + `dashboard/sync.sh`).
4. **`S0-04` (`astra`):** Blind cross-family back-translation on comment-stripped `Spec/*.lean` statements before any Tier-1 proof wave launches.
5. **`S0-05` (`neon`):** Implement thin 4-interface Modal→HF Zoo Factory wrapper (`TaskSpec`, `ArchSpec`, `SignatureProtocol`, `ZooAuditGate`) and generate cached `Zoo-0` (`~$1–$2` Modal `.map()` → Modal Vol + HF).

## 4. Pending Human & Cross-Family Gates
- **Astra Gate:** Final pre-kickoff sign-off on staged `milestones/` roadmap & robustness locks (PR #1).
- **Max Gate #1 (Kickoff):** Approve Sprint 0 execution & `≤$3/cycle` Track B development budget.
- **Max Gate #2 (Post-`S0-04`):** Approve Astra's blind back-translated M1–M3 specs before launching Hydrogen leaf-prover waves.

## 5. One-Line Cold-Start Resume Prompt (For Switching Accounts)
```text
Read milestones/HANDOFF.md, milestones/QUEUE.json, milestones/ORCHESTRATION.md, and the tail of milestones/ledger.jsonl. Check git status and active branch, verify all gates, and execute the next ready task per ORCHESTRATION.md—ending with an atomic HANDOFF/QUEUE/ledger commit, git push, and dashboard/sync.sh.
```
