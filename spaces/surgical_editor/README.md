---
title: Yoneda Surgical Weight Editor & Nullspace Monitor
sdk: gradio
app_file: app.py
---

# Yoneda Surgical Weight Editor & Nullspace Monitor

This local preview includes **illustrative sample data only**. Copy a
validated `yoneda_edit_summary.json` from the sequential study beside
`app.py` to view measured aggregates. Invalid measured files fail closed.
Partial receipts show only observed checkpoints. A missing historical
timing prefix excludes that arm from cumulative cost comparisons.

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
