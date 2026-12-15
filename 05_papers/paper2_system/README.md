# What Can a Model Fingerprint Reconstruct?

[Working draft](main.pdf) · [LaTeX](main.tex) · [Bibliography](references.bib) · [Evidence replay](evidence.py)

A generated classifier can identify the right task while disagreeing with its teacher. The sharper test holds the task fixed and exchanges two teachers. The completed Pythia-70M experiment finds strong domain transfer. Both recorded KL swap intervals include zero, leaving individual identity unresolved.

Paper 1, [From Observations to Weights: A Meta Universal Approximation Theorem](https://github.com/maximus-powers/muat/blob/01af34c8daac80251c586d98ab74377e76d3f3ce/05_papers/paper1_muat/main.pdf), supplies the hypotheses and bounds. The manuscript applies them as diagnostics. Neither a passing check nor a fitted score proves a theorem.

## Audit the evidence

Run these commands here with Python 3.12 and a TeX Live installation including Biber, BibLaTeX, TeX Gyre and colortbl. The paper tests require pytest. The table replay uses the standard library, requires no network access and runs without the model weights.

```sh
python evidence.py --check
python -m pytest -q
pdflatex -halt-on-error main.tex
biber main
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error main.tex
```

The [study snapshot](https://github.com/maximus-powers/muat/tree/67373813687162cdf47bb66082cb030e88fca9cc) contains the evidence inputs. The script hashes bytes before decoding, checks the scorecard input inventory, enumerates all 40,320 assignments and all 35 fixed binary panels, and checks the identity between standardized profile scores and row cosine. Run `python evidence.py` to regenerate [the tables](evidence.tex). The check mode never writes them. The original reports supply protocol details and the retrieval split by word exposure that the aggregate JSON omits.

The vision study's [specialist scoring](../../03_weight_decoding/E_empirical_large_experiments/yoneda_decode/vision_specialists.py#L145-L164) and [output scoring](../../03_weight_decoding/E_empirical_large_experiments/yoneda_decode/training.py#L208-L240) use the same ordered tasks and test images. No paired prediction file enters the analysis.

- [Yoneda.decode](../../03_weight_decoding/E_empirical_large_experiments/yoneda_decode/README.md) and [frozen summary](../../03_weight_decoding/E_empirical_large_experiments/yoneda_decode/yoneda_decode_summary.json)
- [Yoneda atlas](../../02_behavioral_fingerprinting/E_empirical_large_experiments/yoneda_atlas/README.md) and [frozen summary](../../spaces/atlas_xray/yoneda_atlas_summary.json)
- [Yoneda.graft](../../03_weight_decoding/E_empirical_large_experiments/yoneda_graft/README.md) and [frozen summary](../../spaces/modality_transplant/yoneda_graft_summary.json)
- [AlphaEdit extension](../../04_weight_editing/D_reproduced_medium_experiments/alphaedit/muat/README.md) and [frozen summary](../../spaces/surgical_editor/yoneda_edit_summary.json)

The original vision run replaced a technical attempt after a floating-point permutation check. Its [execution history](../../03_weight_decoding/E_empirical_large_experiments/yoneda_decode/README.md#provenance-execution-receipts-and-prior-attempt-disclosure) records both attempts. The study uses one task draw and one optimizer schedule. The probes are unlabeled at inference, with labels used for stratification. The five-block control changes the loss as well as the gradient path.

## Follow the newer experiments

- [Readiness and offline replay](../../tooling/prescale_readiness/) reproduce the scorecards and paired comparisons. From the repository root run `python -m tooling.prescale_readiness replay --verify` with the project packages installed.
- [Unseen families](../../02_behavioral_fingerprinting/E_empirical_large_experiments/probe_multichannel_joint_v2/README.md) and [relative profiles](../../02_behavioral_fingerprinting/E_empirical_large_experiments/probe_relative_normalization_v3/README.md) use the same reserved families. The later comparison is exploratory. It separates loss level from profile shape.
- [Regeneration and memory](../../03_weight_decoding/E_empirical_large_experiments/from_scratch_bakeoff/README.md) and [trunk and readout](../../03_weight_decoding/E_empirical_large_experiments/from_scratch_hillclimb_v2/README.md) distinguish tensor parity, a synthetic resource pilot and accuracy on new tasks.
- [Continuation probes](../../03_weight_decoding/C_controlled_small_experiments/transformer_lora_conic_multitoken_v3/README.md), [probe refinement](../../03_weight_decoding/C_controlled_small_experiments/transformer_lora_secant_kl_v4/README.md) and [410M composition](../../03_weight_decoding/C_controlled_small_experiments/transformer_lora_scale_gate_410m_v5/README.md) report answer loss and exact completion separately. The 160-step symbolic baseline is a different study. Its teachers scored 25.13%, Base 26.43% and chance 25%.
- [Single-pass fidelity](../../tooling/prescale_readiness/consistent_fidelity_report.md) reports full distribution, hidden-state and sibling comparisons. The [historical routing study](../../04_weight_editing/C_controlled_small_experiments/causal_subject_routing_v3/README.md) and the single-pass rerun have different scoring details. The [larger editing study](../../04_weight_editing/C_controlled_small_experiments/scale_gate_paraphrase_v5/README.md) discloses panel reuse, prior source exposure and the missing separate approval of the frozen digest.

### What the single-pass comparison measures

On templated Pythia-70M validation sequences, 0/4 weak single-block teachers passed after 24 steps (mean relative NLL gain -59.0%). All 24/24 four-block specialists passed (+86.1%) after a fixed 160 steps. We did not test asymptotic convergence. The 128 evaluation sequences use fresh IDs in shared formats, 32 per domain.

Mean forward KL was 4.623 for CrossDomainProbeControl versus 0.0430 for its matched ClosedFormProbeRidge and 0.0413 for SameDomainSiblingProbeControl. For ProbeKLRefined the continuous KL swap advantage was -0.0014 [-0.0046, +0.0015] across all 3,203 tokens and -0.0331 [-0.0736, +0.0029] on the 258 teacher-disagreement tokens D (8.05%). The discrete matched advantage on D was +2.13 percentage points. Brackets give the recorded 95% sequence-bootstrap intervals. Offline replay verifies the summary digest and aggregate invariants. The aggregate records cannot reproduce those intervals.

The 32-edit preservation test reused 64 [evaluation anchors](../../04_weight_editing/C_controlled_small_experiments/multiblock_editing_and_merging/panels.py), comprising 48 English sentences and 16 code snippets. The late hard-nullspace configuration used 32 tokens and zero cutoff. The capped early to middle configuration used soft Tikhonov damping, six contexts and 11,520 tokens. Route, solver, context, and covariance changed together.

## Read across the experiments

The [fingerprinting](../../02_behavioral_fingerprinting/A_related_works/README.md), [weight decoding](../../03_weight_decoding/A_related_works/README.md) and [editing](../../04_weight_editing/A_related_works/README.md) guides organize antecedents by access, output and controls. The paper treats these comparisons as prior work. A citation does not imply a matched reproduction.

Four related studies use different outcomes. Keep their results separate from the eight-task matrix.

- [ProbeX on Model-J](../../02_behavioral_fingerprinting/D_reproduced_medium_experiments/probex/README.md) tests cross-architecture class membership and sensitivity to precision.
- [SANE](../../03_weight_decoding/D_reproduced_medium_experiments/sane/README.md) separates response conditioning from the auxiliary loss in two CIFAR zoos.
- [Text-to-LoRA](../../03_weight_decoding/D_reproduced_medium_experiments/text_to_lora/README.md) separates the released checkpoint from local conditioning and reconstruction trials.
- [Dense Qwen fine-tunes](../../03_weight_decoding/E_empirical_large_experiments/llm_weight_decoding/README.md) hold out checkpoint lineages. No candidate qualified for the generalist test, so the reserved 640-item panel remains unscored.

## Completed checks and proposed study

The [trajectory protocol](trajectories.md) separates the completed binary enumeration and fixed-prefix Pythia-70M sibling experiment from the proposed 1B to 3B comparison. The latter will compare prescribed and subject-generated histories under matched costs. No results on that larger pool are claimed.
