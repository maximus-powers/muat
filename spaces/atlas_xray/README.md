---
title: Yoneda Behavioral Atlas & Model X-Ray
sdk: gradio
app_file: app.py
---

# Yoneda Behavioral Atlas & Model X-Ray

This directory stages a local Gradio app. Install `requirements.txt` and the
workspace's `behavioral-fingerprinting` package at version 0.2.0 in the same
environment. For a standalone staging directory, include the trusted
`behavioral_fingerprinting` source package alongside `app.py`. Run
`python app.py`. No hosting, publication or access token is required to
explore the sample.

Replace the illustrative fallback by placing a trusted
`yoneda_atlas_summary.json` from the study next to the app and restarting.
Live and uploaded comparisons require a measured atlas. The map uses two
PCA coordinates for display. Neighbor searches use the full embedding.
A diagnostic upload instead compares all 512 byte losses. Proximity alone
does not identify model ancestry, distillation, safety behavior or damage.

The live path anonymously inspects immutable public revisions, native
architecture metadata and HTTP range reads of every SafeTensors header.
It limits the sum of tensor elements and checks the native model shape on
the meta device before loading. It rejects remote model code and pickle
weights. Keep the instance free of server-side Hub credentials. Only
operator-generated summary files belong on disk.

For larger models, install Transformers, Accelerate, the workspace package
and sufficient local memory. Run the following command locally and upload
only the resulting `response.json`.

```sh
python -m behavioral_fingerprinting.scoring Qwen/Qwen2.5-7B-Instruct
```

The validator accepts at most 65,536 bytes with exactly `bank` and
`byte_nll`. The bank version is `yoneda_rosetta_v1`. Each of 128 rows holds
four finite nonnegative losses in canonical order. No model files are
accepted from the upload control.
