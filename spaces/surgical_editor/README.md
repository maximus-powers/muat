---
title: Yoneda Surgical Weight Editor & Nullspace Monitor
sdk: gradio
app_file: app.py
---

# Yoneda Surgical Weight Editor & Nullspace Monitor

This local viewer bundles the validated measured summary
[`yoneda_edit_summary.json`](yoneda_edit_summary.json) (`55,764` bytes,
SHA-256 `ee1680b7c10576a16eeefe67ff9fee11c1a35740c15c6f88bf6aa3ef119bb5bb`) from the [3,000-edit sequential GPT-2 XL study](../../04_weight_decoding/D_reproduced_medium_experiments/alphaedit/muat/README.md).
If `yoneda_edit_summary.json` is absent, `app.py` falls back to the clearly
bannered [`sample_edit_data.json`](sample_edit_data.json); invalid measured
files fail closed. Partial receipts show only observed checkpoints
(`AlphaEdit-StaticAnchor` through `1,000` edits; `Origin`, `AlphaEdit`,
`AlphaEdit-CascadeCov`, `AlphaEdit-SpectralCascade` and
`Yoneda-AdaptiveCascade` through `3,000` edits), and arms with an inherited
uninstrumented `1..10` timing prefix (`AlphaEdit`, `AlphaEdit-CascadeCov`) are
excluded from cumulative 30-batch refresh cost curves.

Run `python -m pip install -r requirements.txt` and `python app.py` in a
separate environment. Run `python -m unittest discover -s tests` for
the dependency-free boundary checks. No deployment is required.

The first three tabs show quality and retention, adaptive refresh decisions,
and inverse errors. Only encoded drift since the last build drives refresh.
Clean distance and the raw 64-probe heuristic are diagnostic. KeySketch
checks WoodburyGramAccumulator on a 64-coordinate block of the first
edited layer (GPT-2 XL layer 13). The full projected solver is outside
this parity check.

The last tab downloads a
native GPT-2 or GPT-2 Medium safetensors model on demand. Each request
uses a fresh model. Inputs are limited to 256 characters per field.
The demonstration targets one token with a rank-one update in the last
MLP, holding one anchor key fixed. It provides no guarantee about other
prompts and contributes no evidence to the 3,000-edit study.
