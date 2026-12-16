# Sealed evaluation

Running the scorer without arguments performs a read-only preflight. Nothing in
development requires a release. The binding fixes the manifest, scoring program,
claim path, readout, controls and primary comparisons. The same local tensors
and pinned tokenizer cache are required.

A separate human release decision must precede use of the approved manifest
argument. Its value must match the reviewed SHA-256. The scorer exclusively
creates the permanent claim before rendering any question. Failure consumes the
claim. Never remove it or retry inference.

After authorization, the first invocation with the approved digest saves the
one-pass predictions, a receipt and a blind question sheet under local state.
This includes both receivers' pure scale targets, the native scale controls,
unfiltered self-distillation and matched LoRA RFT. Inference never imports
the fit verifier, selects weights or consults an answer key.

For reporting, an independent reader receives only the question sheet. The
reference key is a JSON object mapping each of the 64 decimal orbit IDs to an
integer answer from 0 to 3. With the same approval digest and a reference key,
the scorer verifies the frozen sources, claim and prediction receipt, then
writes a single report with the key digest. This step cannot render items,
repeat inference or overwrite a prior report. No execution feedback is allowed
on the test panel.
