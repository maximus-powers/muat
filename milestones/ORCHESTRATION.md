# MUAT Agentic Pure-Math Orchestration Protocol

Inspired by Ryan Xu's (`ry-xu/mag-research`) autonomous scientific discovery engine, adapted for **Pure Math, Data Theory, and Machine-Verified Lean 4 Proofs**.

## 1. Three-Tier Agent Hierarchy

| Tier | Model | Responsibilities | Escalation Rule |
|---|---|---|---|
| **Orchestrator & Last Line of Defense** | `gemini-4-carbon` | Owns global architecture, dispatches parallel waves, updates `milestones/` & Modal Mission Control volume, and personally steps in on hard mathematical roadblocks. | Triggered automatically if `Neon` or `Hydrogen` fail twice on a proof/falsifier or when the Adversarial Referee flags a structural flaw. |
| **Core Workhorses, Referee & User Guide** | `gemini-4-neon` | 1. **Milestone Formalizers:** Maintain `paper/main.tex` scratchpads and `lean/*.lean` proofs.<br>2. **Speedup Engineer:** Keeps falsifiers `<0.1s` and incremental Lean checks `<2s` on Modal.<br>3. **Adversarial Math Referee:** Interrogates every definition against vacuity and smuggled assumptions.<br>4. **User's Live Companion Thread:** Top-level T3 Code thread Max chats with directly. | Escalates non-trivial deadlocks or suspected false conjectures to `Carbon`. |
| **Wide Parallel Fan-Outs (10x)** | `gemini-4-hydrogen` | 1. **10× By-Hand Toy Algebra Forensics:** Exact closed-form 2–6 neuron ReLU & 1-head Attention algebra on failure cases.<br>2. **10× Minimal-Prior Orthogonal Theory:** Exploring unified operators without autoencoder/Re-Basin priors.<br>3. **10× Parallel Tactic Search:** Closing leaf Lean `sorry` goals. | Distilled by `Neon` / `Carbon` and filtered by `0.05s` Modal falsifiers. |

## 2. Six Non-Negotiable Ryan Xu Scientific Rules

1. **100× Iteration Speedup First:** Never iterate on 20-minute cold Mathlib builds. Keep a persistent Modal Volume (`/cache/lean-mathlib`) + fast `0.05s` SymPy/Z3/NumPy falsifiers so bad conjectures die in milliseconds.
2. **Interrogate Every Claim (3 Anti-Cheating Locks):**
   - **No Smuggled Conclusions:** Postulates must describe intrinsic properties of networks/functions, never assume the existence of the target decoder.
   - **Mandatory Non-Vacuity Witness:** Every main theorem must compile alongside a concrete `example` network in Lean 4 proving all hypotheses hold simultaneously.
   - **Explicit Quantitative Bounds:** State explicit formulas for probe size $M$, subspace rank $K$, error $\varepsilon$, and FLOP complexity—never hide exponential blowups inside bare `∃`.
3. **Mine Toy Data By Hand When Stuck:** Solve exact 3–6 neuron networks analytically on failure boundaries to expose the true algebraic synthesis operator.
4. **Question Multi-Phase Splits With Minimal Priors:** Test whether probing, coordinate embedding, wire alignment, and weight decoding unify into a cleaner single operator.
5. **Leave-One-Postulate-Out Sharpness Ablations:** Every postulate $P_i$ in a theorem must have a verified counterexample when $P_i$ is dropped; otherwise delete $P_i$ and simplify the theorem.
6. **Live Transparency in `paper/main.tex` + Mission Control:** Keep each milestone's `paper/main.tex` structured as a clean, readable academic outline reflecting exact current proof progress, and sync `/home/agent/projects/muat/milestones` to Modal Volume `muat-mission-control` after every wave.
