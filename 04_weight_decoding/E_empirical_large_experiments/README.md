# Large decoding studies

The [from-scratch comparison](from_scratch_bakeoff/) and its [follow-up](from_scratch_hillclimb_v2/) measure reconstruction on unseen tasks. The [language model study](llm_weight_decoding/) tests transfer between checkpoints. [Yoneda decoding](yoneda_decode/) and [grafting](yoneda_graft/) compare two ways to turn a shared code into a working model.

[Zero-gradient circuit synthesis and seams](zero_gradient_circuit_synthesis_and_seams/) tests scrambled-gauge multi-donor compilation, cross-species `Mamba`-to-`Llama` trajectory compilation, physical packed `6`-bit Fisher-RVQ bitstream resynthesis, and `16.25x`-compressed `BasisBank` hypernetwork generation on unmodified `lm_eval == 0.4.13`.

## AlphaEdit confirmation

The large run shares the reproduction’s implementation, splits and package dependencies.

- [PROTOCOL.md](../D_reproduced_medium_experiments/alphaedit/PROTOCOL.md)
- [muat/README.md](../D_reproduced_medium_experiments/alphaedit/muat/README.md)
- [muat/sequential_runner.py](sequential_edits.py)

See the confirmation command and resource settings in the [study protocol](../D_reproduced_medium_experiments/alphaedit/PROTOCOL.md). The driver imports the sequential runner through the original module path so vendored imports and the compute approval gate remain effective.
