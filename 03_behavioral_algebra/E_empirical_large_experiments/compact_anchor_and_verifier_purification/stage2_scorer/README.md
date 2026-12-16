# Sealed evaluation

Run the module without arguments for a read-only preflight. The binding fixes the
manifest, scorer, claim path and three primary comparisons. The same local
safetensors and pinned tokenizer cache are required. A separate human release
decision must precede use of the approved manifest argument. Its value must match
the reviewed manifest SHA-256. Exclusive creation of the persistent claim precedes
prompt generation. A failed evaluation consumes the claim. Never delete or retry it.

The released scorer streams each checkpoint once, applies frozen readouts and
routes from prompt text, then evaluates complete orbits. It writes the report
only under local state. There is no fitting, scale selection or verifier routing
on evaluation inputs. Execution supplies reference labels only after prediction.
