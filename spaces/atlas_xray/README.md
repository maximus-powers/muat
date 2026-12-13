---
title: Yoneda Behavioral Atlas & Model X-Ray
sdk: gradio
app_file: app.py
---

# Yoneda Behavioral Atlas & Model X-Ray

The staged Gradio app loads the bundled
[measured atlas](yoneda_atlas_summary.json) by default. It covers 131
conditions across language models, vision, text and audio. The map uses
a fit to all completed conditions. See the [study report](../../02_behavioral_fingerprinting/E_empirical_large_experiments/yoneda_atlas/)
for the separate family-held-out evaluation and its limitations.

Install `requirements.txt` and the workspace's `behavioral-fingerprinting`
package at version 0.2.0 in the same environment. For standalone staging,
include the trusted `behavioral_fingerprinting` source alongside `app.py`.
Run `python app.py` locally. Exploring the atlas requires no publication
or access token.

If the measured summary is absent, the app loads the illustrative
`sample_atlas_data.json` fallback and disables live and uploaded comparisons.

The map uses two PCA coordinates for display. Neighbor searches use the
full embedding. The viewer maps language models to their leave-one-family-out
native architecture fold from `metrics.out_of_fold` (grouping SmolLM2 with
Llama and displaying the stored `roster_group` separately), whereas the
all-model downstream viewer fit uses the stored roster groups as auxiliary
labels.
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
