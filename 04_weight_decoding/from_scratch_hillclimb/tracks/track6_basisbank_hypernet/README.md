# Track 6: BasisBank Hypernetwork Synthesis (Category A)

## Objective

Generate full causal Transformer weight tensors directly from compact
`BasisBank` hypernetwork parameters `phi` conditioned on layer coordinates and
disjoint behavioral targets, without referencing donor Transformer weights.

## Constraints

- Category A anti-cheat applies: zero donor Transformer tensor hash matches and
  `< 0.85` normalized top-32 singular-value cosine against donor Transformer
  layers unless deterministic fresh generator provenance is verified.
- `compile_provenance.json` must record `generator_family: "basisbank_hypernet"`,
  the 64-character SHA-256 digest `hypernet_phi_sha256`, and
  `fresh_kl_sequences_disjoint: true`.

## Receipts

Immutable evaluation receipts are written to `receipts/round_<NNN>_<run_id>.json`
by `verifier/verify_from_scratch_external.py`.
