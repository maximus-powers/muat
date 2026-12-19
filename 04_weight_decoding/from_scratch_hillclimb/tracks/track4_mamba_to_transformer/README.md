# Track 4: Mamba SSM to Causal Transformer Compilation (Category A)

## Objective

Compile a standard Hugging Face causal Transformer (`AutoModelForCausalLM`)
strictly from non-Transformer Mamba selective state-space model parameters
(`/private/tmp/muat-fs-hillclimb/donors_mamba/state-spaces--mamba-130m-hf/`) and
disjoint synthetic probe dynamics, using zero pretrained Transformer weights.

## Constraints

- Category A anti-cheat applies: zero tensor hash matches and `< 0.85`
  bulk-subtracted normalized top-32 singular-value cosine against all donor
  Transformer layers.
- `compile_provenance.json` must record `source_family: "mamba_ssm"` and list
  only Mamba SSM checkpoints under `mamba_sources`.

## Receipts

Immutable evaluation receipts are written to `receipts/round_<NNN>_<run_id>.json`
by `verifier/verify_from_scratch_external.py`.
