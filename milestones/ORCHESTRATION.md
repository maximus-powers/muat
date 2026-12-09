# MUAT Agentic Faraday–Maxwell Orchestration Protocol

Inspired by Ryan Xu's (`ry-xu/mag-research`), Terence Tao & Kevin Buzzard's `leanblueprint` / `LeanArchitect`, and cross-family adversarial verification—engineered for **Behavior-Organized Latent Spaces, Machine-Verified Lean 4 Proofs, and Anti-Echo-Chamber Empirical Discovery**.

Use the [reviewed roadmap](ROADMAP.md) for milestone order, claim scope, robustness locks, and go/no-go decisions. The [first witness contracts](WITNESS_CONTRACTS.md) specify single-subject behavioral geometry, pre-tuning feasibility prediction, targeted native editing, and preservation. The [model-zoo ladder](MODEL_ZOOS.md) defines how claims are challenged across populations, while [optional horizons](APPLICATION_GATES.md) (`H0`–`H5`, including [scale extrapolation](SCALE_EXTRAPOLATION.md)) sit behind a strict one-way firewall. Max authorizes kickoff and promotion releases.

## 1. Four-Tier Cross-Family Agent Hierarchy (No Model Monoculture)

| Tier | Model | Responsibilities | Escalation & Anti-Echo Rule |
|---|---|---|---|
| **Master Orchestrator & Theorist** | `gemini-4-carbon` | Owns global mathematical synthesis, stateless hub-and-spoke wave dispatch, crash-only Git/Modal state updates, and refuter escalation when leaf provers stall. | Triggered after 2 decomposition failures or whenever Astra's blind back-translation or falsifier flags a structural mismatch. |
| **Cross-Family Sounding Board & Independent Verifier** | `gpt-6.2-astra` | 1. **Standing Sounding Board on Snags:** Consulted by Carbon whenever a proof deadlocks, an empirical diagnostic looks ambiguous, or an adaptive fallback fork triggers—working out root causes before spending compute.<br>2. **Blind Spec Verifier (Track A):** Reads comment-stripped Lean statement types without prose, translates literal meaning back to English, and diffs against the paper claim and witness.<br>3. **Independent Baseline & Claim Auditor (Track B):** Audits matched-access baselines, cost ledgers, and promotion gates so Carbon never grades its own homework. | Carbon retains 100% of project orchestration and execution dispatch; Astra acts strictly as independent verifier and adversarial sounding board at spec locks, snags, and milestone sign-offs. |
| **Core Formalizers, Speedup Engineer & Live Guide** | `gemini-4-neon` | 1. **Lemma Decomposers & Formalizers:** Maintain `paper/main.tex` working drafts and `Proofs/*.lean` modules.<br>2. **Speedup & CI Engineer:** Maintains cached Modal `.olean` volumes, `<1s` falsifiers, and deterministic `ci_verify.py`.<br>3. **High-Altitude & Live Math Guide:** Audits Curiosity Cards / [candidates](CANDIDATES.md) and staffs Max's live companion thread. | Hard 15-minute timebox on heavy Mathlib typeclass boilerplate (prefer finite algebraic functional pairings over `MeasureTheory` bloat). |
| **Wide Parallel Leaf Waves (4–10×)** | `gemini-4-hydrogen` | 1. **By-Hand Small-Network Algebra:** Exact closed-form rational witnesses and failure-boundary counterexamples.<br>2. **Atomic Leaf Provers:** Closing ≤40-line Lean leaf lemmas with targeted Mathlib imports. | **Hard cap of 6 compiler-feedback turns per leaf**; after 2 failed waves, stop tactic search and escalate to Neon decomposition + sub-lemma falsification. |

## 2. The 6-Lock + 3-Valve Faraday–Maxwell Research Engine

1. **Co-Evolving Two-Track Flywheel (`≤$3/cycle` Metered Discovery Cap):**
   - **Track A (Maxwell — Lean 4 Proof DAG)** and **Track B (Faraday — Development Diagnostics on `Zoo-0`/`Zoo-1`, capped at `≤$3/cycle` all-in on Modal CPU or short micro-GPU bursts, zero sealed `M6` data)** exchange typed Conjecture Cards and Impossibility Bounds after Max authorizes kickoff.
2. **Pre-Lean Red-Team Falsifier (`<1s` on Modal):**
   - Before spending Lean tactic compute on any conjecture, a fast SymPy/Z3/numerical falsifier actively searches for hypothesis-satisfying counterexamples. Broken conjectures are immediately logged in [OBSTRUCTIONS.md](OBSTRUCTIONS.md) and harvested as sharpness/impossibility theorems.
3. **Frozen `Spec/` vs. `Proofs/` Split & Blind Cross-Family Back-Translation:**
   - Theorem signatures, definitions, metrics, and trust assumptions are hashed separately from proof search. Prover workers are forbidden by CI diff-check from modifying frozen specifications; altering a statement requires a versioned Spec Amendment with its falsifier replay and cross-family back-translation sign-off.
4. **Deterministic Zero-Trust CI (Sole Writer of Verified Status in `project_state.json`):**
   - No LLM hand-edits verified badges. A theorem earns verified status only when deterministic Modal CI confirms: (i) clean `lake build`, (ii) `0 sorry` in its dependency cone, (iii) `#print axioms` $\subseteq \{\texttt{propext}, \texttt{Classical.choice}, \texttt{Quot.sound}\}$ (rejecting custom `axiom`s, `sorryAx`, and `native_decide`), (iv) non-tautological conclusion (rejecting `: True`), (v) compiling concrete simultaneous witness, and (vi) recorded blind back-translation review.
5. **3-Tier Anti-Thrash Proof-Search Ladder:**
   - *Tier 1 (`Hydrogen`, ≤6 turns)* $\to$ *Tier 2 (`Neon` sub-lemma split + `<1s` falsifier on each sub-lemma)* $\to$ *Tier 3 (`Carbon + Astra` Prover-to-Refuter flip: construct counterexample and trigger the [roadmap fallback table](ROADMAP.md#if-a-gate-fails-or-stays-inconclusive))*.
6. **Empirical Anti-Echo-Chamber Separation & 4-Role Probe Isolation:**
   - Separate **MUAT Builder**, **Cross-Family Baseline Challenger**, and **Sealed Evaluator**. Enforce strict 4-role probe separation (`P_enc` coordinate anchors, `P_opt` optimization queries, `P_val` dev step-control probes, and `P_audit_sealed` untouched confirmation bank on fresh lineages).
7. **Three Evolutionary Discovery Valves (Preventing Premature Pruning & Context Rot):**
   - **80% Promotion / 20% Protected Incubation Barbell:** Inside authorized Track B cycles, up to 20% incubates nascent mechanisms in [CANDIDATES.md](CANDIDATES.md) (zero claims allowed, zero sealed data, max 1 unlocked [Horizon `H0`–`H5`](APPLICATION_GATES.md) after Sprint 0 + M1 stabilize).
   - **Typed Obstruction Memory ([OBSTRUCTIONS.md](OBSTRUCTIONS.md)):** Tag every negative result as `[HARD-IMPOSSIBILITY]` (scale-independent mathematical wall $\to$ formalize in Lean), `[SCALE-REGIME-FAIL]` (finite-size toy capacity limit $\to$ quarantine for Transformer-rung re-test), or `[INCONCLUSIVE]` (failed multistart/timeout $\to$ feasibility remains open).
   - **Crash-Only Stateless Hub-and-Spoke Dispatch, Astra Sounding-Board Checkpoints & Curiosity Cards:** Carbon runs all orchestration and worker waves statelessly off idempotent Git and persistent Modal Volumes (`/cache/lean-mathlib`, `/cache/muat-zoos`, `muat-mission-control`), consulting Astra as an independent sounding board at four natural checkpoints: **(a) pre-wave spec lock**, **(b) any 2-strike proof or empirical snag**, **(c) reproducible $>3\sigma$ Curiosity Cards**, and **(d) milestone promotion sign-off**.

## 3. Mandatory End-of-Wave Checkpoint & Zero-Loss Account Switching

To ensure that switching LLM accounts, sessions, or machines mid-project loses **zero committed progress** and keeps the live Mission Control web app replayable from repository truth, **every wave terminates** with this revision-stamped sequence:

1. **Deterministic Verification (`S0-03` Target):** Run `ci_verify.py` on Modal (sole writer of verified badges in [`project_state.json`](project_state.json) once deployed in Sprint 0).
2. **Revision-Stamped Handoff State:** Overwrite [`HANDOFF.md`](HANDOFF.md) (`<100` lines: active branch, reviewed/verified commit SHA, wave ID, next ready tasks, pending Astra/Max gates, and 1-line cold-start prompt), update task statuses/attempt counters in [`QUEUE.json`](QUEUE.json), and append one record (with `wave_id`, `commit_sha`, metered `modal_usd`, and `sealed_split_looks`) to [`ledger.jsonl`](ledger.jsonl).
3. **Git Commit & Push:** Commit and push to `origin` so Git is the single canonical source of truth.
4. **Replayable Web App Sync:** Run `bash dashboard/sync.sh` to upload `milestones/` and `dashboard/ui.html` to Modal Volume `muat-mission-control` (note: `sync.sh` performs two sequential uploads replayable from Git; `S0-03` adds generation/SHA matching before the UI labels a wave verified-synced).
5. **Cold-Start Resume From Any Account:** Any fresh session resumes in `<30s` by reading `HANDOFF.md`, `QUEUE.json`, `ORCHESTRATION.md`, and the tail of `ledger.jsonl` from Git.
