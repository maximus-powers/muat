# MUAT Agentic Pure-Math Orchestration Protocol

Inspired by Ryan Xu's (`ry-xu/mag-research`) autonomous scientific discovery engine, adapted for **Pure Math, Data Theory, and Machine-Verified Lean 4 Proofs**.

Use the [reviewed roadmap](ROADMAP.md) for milestone order, claim scope, and go/no-go decisions. The [first witness contracts](WITNESS_CONTRACTS.md) specify single-subject behavior geometry, targeted native editing and preservation. The [model-zoo ladder](MODEL_ZOOS.md) defines how these claims are challenged on new populations. Max authorizes kickoff.

## 1. Three-Tier Agent Hierarchy

| Tier | Model | Responsibilities | Escalation Rule |
|---|---|---|---|
| **Orchestrator & Last Line of Defense** | `gemini-4-carbon` | Owns global architecture, dispatches parallel waves, updates `milestones/` & Modal Mission Control volume, and personally steps in on hard mathematical roadblocks. | Triggered automatically if `Neon` or `Hydrogen` fail twice on a proof/falsifier or when the Adversarial Referee flags a structural flaw. |
| **Core Workhorses, Referee & User Guide** | `gemini-4-neon` | 1. **Milestone Formalizers:** Maintain `paper/main.tex` scratchpads and `lean/*.lean` proofs.<br>2. **Speedup Engineer:** Keeps falsifiers `<0.1s` and incremental Lean checks `<2s` on Modal.<br>3. **Adversarial Math Referee:** Interrogates every definition against vacuity and smuggled assumptions.<br>4. **User's Live Companion Thread:** Top-level T3 Code thread Max chats with directly. | Escalates non-trivial deadlocks or suspected false conjectures to `Carbon`. |
| **Wide Parallel Fan-Outs (10x)** | `gemini-4-hydrogen` | 1. **10× By-Hand Toy Algebra Forensics:** Exact closed-form 2–6 neuron ReLU & 1-head Attention algebra on failure cases.<br>2. **10× Minimal-Prior Orthogonal Theory:** Exploring unified operators without autoencoder/Re-Basin priors.<br>3. **10× Parallel Tactic Search:** Closing leaf Lean `sorry` goals. | Distilled by `Neon` / `Carbon` and filtered by `0.05s` Modal falsifiers. |

## 2. Six Non-Negotiable Ryan Xu Scientific Rules

1. **Measure iteration time.** Establish a reproducible pinned build and replay the exact counterexamples first. Cache Mathlib and expand parallel work where the measured delay warrants it.
2. **Interrogate Every Claim (3 Anti-Cheating Locks):**
   - **No Smuggled Conclusions:** Postulates must describe intrinsic properties of networks/functions, never assume the existence of the target decoder.
   - **Mandatory Non-Vacuity Witness:** Every main theorem must compile alongside a concrete `example` network in Lean 4 proving all hypotheses hold simultaneously.
   - **Explicit Quantitative Bounds:** State explicit formulas for probe size $M$, subspace rank $K$, error $\varepsilon$, and FLOP complexity—never hide exponential blowups inside bare `∃`.
3. **Mine Toy Data By Hand When Stuck:** Solve exact 3–6 neuron networks analytically on failure boundaries to expose the true algebraic synthesis operator.
4. **Question Multi-Phase Splits With Minimal Priors:** Test whether probing, coordinate embedding, wire alignment, and weight decoding unify into a cleaner single operator.
5. **Test necessity claims.** Name the conclusion and keep the other assumptions in force when dropping a postulate. Record a countermodel, a proof that the assumption can be removed, or an open necessity question.
6. **Live Transparency in `paper/main.tex` + Mission Control:** Keep each milestone's `paper/main.tex` structured as a clean, readable academic outline reflecting exact current proof progress, and sync `/home/agent/projects/muat/milestones` to Modal Volume `muat-mission-control` after every wave.

## Independent review and feedback

Carbon owns the mathematical proposal. Astra is the standing cross-family statement reviewer and baseline challenger when Gemini workers author a claim. If Astra authors it, assign independent review to the other model family. Keep the sealed evaluator independent of both builder and baseline tuner. Record the reviewer, statement version and release decision with each promotion.

After kickoff, hash the theorem statements **and their definitions, hypotheses, metrics and imports** separately from proof search. A reviewer from a different model family reads the Lean types without prose, restates the claim, and then compares it with the paper and witness. A change in meaning requires a versioned amendment with its reason. A solver timeout is inconclusive. A finite search that passes supplies test evidence. Reserve “proved” for a kernel-checked result with the reviewed trust assumptions. At a stalled lemma, decompose it once, then ask an independent reviewer to refute it or find a smaller diagnostic before adding workers.

For empirical comparisons, separate the method builder, a reviewer tasked with strengthening the baseline, and the holder of the sealed evaluator. Freeze the evaluator and its data independently of a candidate implementation. Record every look, failure, data and compute allowance, and compare with a simple positive control that should win. Derive verified status from replayable outputs at a commit plus the independent statement review. Keep a short record per obstruction with claim version, minimal replay, scope, reason to stop and evidence that would reopen it. A theorem-level impossibility, a failure at one scale, and an invalid run have different scopes.
