# behavioral-fingerprinting

Build fingerprints from concept logits or select input probes on training responses. See `concepts.concept_fingerprint` and `descriptors.Descriptor`.

Install with `python -m pip install -e .` from this directory. Run `python -m pytest -q tests`. Run `python ../C_controlled_small_experiments/output_permutation.py` for the reference condition. Pass `--config configs/output_permutation_per_class.json` to change only `per_class`.
