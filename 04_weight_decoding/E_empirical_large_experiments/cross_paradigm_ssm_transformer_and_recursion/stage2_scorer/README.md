# Sealed evaluation

Only a separate human-authorized Stage 2 may invoke the scorer with its
authorization flag. Use the module entry point from the parent directory.
The read-only development command is `python3 score_frozen.py`.

Preflight verifies both checksum lists, the manifest, local tensors, model
pins, split commitment, scorer binding and absence of a prior claim. The
scorer creates a durable exclusive claim before rendering any reserved key.
A failed attempt consumes the claim. Never remove or retry it. The binding
records the absolute claim path. Outcomes stay in the local study directory.

The two one-sided primary contrasts use the Mamba 370M student and the
Qwen Coder target. A is digit accuracy of the first compiled model minus
original accuracy. B is single-solve forward KL minus active generation
three forward KL. Both B arms use 3,072 fitted branches and rank three
per matrix. Positive differences favor the proposed method. B accuracy,
other teachers, controls and the transformer student are descriptive.

Every compiled model must pass the cumulative 1.0100 anchor ratio gate.
For each contrast, form paired item differences. Draw 64 items with replacement
within each of four domains, independently across domains. Use 10,000 replicates
and seed 81731. The one-sided percentile lower bound at 0.025 / 2 must exceed
zero for a positive result. No validation-based substitutions are allowed.
