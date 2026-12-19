# Track 5: Vector-Quantized Codebook Weight Synthesis (Category A)

## Objective

Synthesize causal Transformer weights from compact discrete sub-vector codebooks
and assignment indices learned or decoded from scratch on disjoint corpora,
testing rate-distortion limits of discrete weight representations.

## Constraints

- Category A anti-cheat applies: zero donor Transformer tensor hash matches and
  `< 0.85` normalized top-32 singular-value cosine against all donor Transformer
  layers.
- `compile_provenance.json` must set `vq_codebook_used: true`,
  `codebook_num_entries >= 2`, and verified
  `relative_quantization_distortion_l2 > 1e-3`.

## Receipts

Immutable evaluation receipts are written to `receipts/round_<NNN>_<run_id>.json`
by `verifier/verify_from_scratch_external.py`.
