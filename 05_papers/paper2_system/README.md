# What Can a Model Fingerprint Reconstruct?

[Working draft](main.pdf) · [LaTeX](main.tex) · [Bibliography](references.bib) · [Evidence replay](evidence.py)

This paper asks whether a hypernetwork carries information about a particular subject model beyond the task and label order. It reports existing runs, a new analysis of the eight-task assignment matrix and a proposed within-task test. The latter has no measurements yet.

## Audit the evidence

Run these commands here with Python 3.12 and a TeX Live installation including Biber, BibLaTeX and TeX Gyre. Only the tests require pytest. The table replay uses the standard library, requires no network access and runs without the model weights.

```sh
python evidence.py --check
python -m pytest -q
pdflatex -halt-on-error main.tex
biber main
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error main.tex
```

The [snapshot](https://github.com/maximus-powers/muat/tree/2c05e3600b75feb0025a95968caeb8270dedbd30) contains all four inputs. The script checks their SHA-256 digests, reconstructs integer counts, checks all 40,320 assignments and writes [the tables](evidence.tex) when run without `--check`. The vision study's [specialist scoring](../../03_weight_decoding/E_empirical_large_experiments/yoneda_decode/vision_specialists.py#L145-L164) and [output scoring](../../03_weight_decoding/E_empirical_large_experiments/yoneda_decode/training.py#L208-L240) use the same ordered tasks and test images. No paired prediction file enters the analysis.

| Study | Protocol and full results | Frozen input |
| --- | --- | --- |
| Vision and language synthesis | [Yoneda.decode](../../03_weight_decoding/E_empirical_large_experiments/yoneda_decode/README.md) | [Summary](../../03_weight_decoding/E_empirical_large_experiments/yoneda_decode/yoneda_decode_summary.json) |
| Family-held-out prediction | [Yoneda atlas](../../02_behavioral_fingerprinting/E_empirical_large_experiments/yoneda_atlas/README.md) | [Summary](../../spaces/atlas_xray/yoneda_atlas_summary.json) |
| Representation transfer | [Yoneda.graft](../../03_weight_decoding/E_empirical_large_experiments/yoneda_graft/README.md) | [Summary](../../spaces/modality_transplant/yoneda_graft_summary.json) |
| Sequential editing | [AlphaEdit extension](../../04_weight_editing/D_reproduced_medium_experiments/alphaedit/muat/README.md) | [Summary](../../spaces/surgical_editor/yoneda_edit_summary.json) |

The original vision run replaced a technical attempt after a floating-point permutation check. Its [execution history](../../03_weight_decoding/E_empirical_large_experiments/yoneda_decode/README.md#provenance-execution-receipts-and-prior-attempt-disclosure) records both attempts. The study uses one task draw and one optimizer schedule. The probes are unlabeled at inference, with labels used for stratification. The five-block control changes the loss as well as the gradient path.

## Read across the experiments

The [fingerprinting](../../02_behavioral_fingerprinting/A_related_works/README.md), [weight decoding](../../03_weight_decoding/A_related_works/README.md) and [editing](../../04_weight_editing/A_related_works/README.md) guides organize antecedents by access, output and controls. The paper treats these comparisons as prior work. A citation does not imply a matched reproduction.

Four related studies use different outcomes. Keep their results separate from the eight-task matrix.

- [ProbeX on Model-J](../../02_behavioral_fingerprinting/D_reproduced_medium_experiments/probex/README.md) tests cross-architecture class membership and sensitivity to precision.
- [SANE](../../03_weight_decoding/D_reproduced_medium_experiments/sane/README.md) separates response conditioning from the auxiliary loss in two CIFAR zoos.
- [Text-to-LoRA](../../03_weight_decoding/D_reproduced_medium_experiments/text_to_lora/README.md) separates the released checkpoint from local conditioning and reconstruction trials.
- [Dense Qwen fine-tunes](../../03_weight_decoding/E_empirical_large_experiments/llm_weight_decoding/README.md) hold out checkpoint lineages. No candidate qualified for the generalist test, so the reserved 640-item panel remains unscored.

## Trajectory probes

[Proposed comparison](trajectories.md) of fixed texts, subject rollouts and shared training paths. The existing Pythia scores use fixed choices. No new model results are implied by the protocol.

## Before submission

Retain paired subject and output predictions on fresh tasks, vary label order independently, repeat across seeds and compare a shared emulator, a frozen-feature readout and a hypernetwork under equal query budgets. The proof of the counting bounds uses only the recorded marginals. It cannot identify which of those baselines would win.
