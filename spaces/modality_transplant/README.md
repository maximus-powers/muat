---
title: Yoneda Modality Transplant & Graft Geometry Explorer
sdk: gradio
sdk_version: 5.49.1
app_file: app.py
---

# Yoneda Modality Transplant & Graft Geometry Explorer

This local Space is staged for review. Launch `python app.py` in an
environment with the dependencies from `requirements.txt`. No model,
dataset, token or GPU is required.

The viewer checks its own directory for `yoneda_graft_summary.json`.
Without it, every chart and answer is illustrative. The bundled sample
has `sample: true` and the app displays **Illustrative sample only. No
measured results loaded.** A measured report must declare `sample: false`.

- Compare eight arms by teacher-forced label accuracy. The mean-latent
  control uses eight prefix tokens. Prompt-only decoding uses none, so
  its retrieval bars are omitted. The command table separates words
  present in calibration from the two absent words, left and off.
- Select the spectral graft or ridge and an anchor count to compare
  normalized spectra and means on the same four folds.
  The identity metric is meaningful only for Tier 1.
- Inspect matched greedy answers and their references. Treat generated
  answers as model outputs that can be incorrect.
- Paste numeric data into the local SVD inspector. It reports a descriptive
  ridge fit on the submitted anchors, independent of the trained model.
  There is no upload, URL fetch, model loader or code input.

Use a JSON object such as `{"A":[[1],[2]],"B":[[3,4],[5,6]]}` or CSV with
consecutive columns starting at zero.

```csv
A0,B0,B1
1,3,4
2,5,6
```

The limit is 256 KiB of UTF-8 text, 2–256 paired rows, 1–128 columns per
matrix and finite numbers of absolute value at most one million. Computation
runs in the local application process. Keep private data out of shared demos.
