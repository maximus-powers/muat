# The Behavioral Fingerprint — Extended 75-Page Draft (`v1`)

This directory preserves the 75-page extended draft of *The Behavioral Fingerprint: A Meta Universal Approximation Theorem* (37 formal statements, 39 proofs, Appendices A–D, and 118 references), including `Proposed-abstract.tex` and the five Lean 4.28 supplements in `proofs/`.

For the consolidated core-arc manuscript, see [`../behavioral-fingerprint-v2/`](../behavioral-fingerprint-v2/). The specialized multi-block Grassmannian rate-distortion, equivariant algebraic-topology and computability, and metric-entropy storage and runtime-schedule extensions are organized into standalone companion drafts in:

- [`../subspace-code-pooling/`](../subspace-code-pooling/)
- [`../topological-selection-barriers/`](../topological-selection-barriers/)
- [`../noisy-storage-and-probing/`](../noisy-storage-and-probing/)

## Build and check

```sh
bash build.sh
sha256sum -c SHA256SUMS
python3 examples.py
```
