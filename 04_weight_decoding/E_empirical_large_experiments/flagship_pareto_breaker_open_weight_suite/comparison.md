# Checkpoint comparison

All checkpoints are ordinary BF16 Transformers exports. GB uses decimal
bytes including model metadata and tokenizer files. Active GFLOPs/token
counts two operations per active parameter, excludes untied input
embeddings and context attention, and includes the output projection.
It is an arithmetic estimate. Kernel overhead and executing zero experts
can change actual cost.

| Size | Arm | GB | Weight shards | Parameters (B) | Active GFLOPs/token | Selection or construction |
|---|---|---:|---:|---:|---:|---|
| 3B | Stock | 6.183 | 2 | 3.085939 | 6.171877 | Unmodified receiver |
| 3B | MoE* | 15.923 | 4 | 7.955747 | 11.041907 | One of two experts plus shared trunk |
| 3B | TIES* | 6.806 | 2 | 3.085939 | 6.171877 | Upstream TIES |
| 3B | A | 6.183 | 2 | 3.085939 | 6.171877 | 1 accepted sweep, 8 trials, max edit 0.00463867 |
| 3B | B1 | 6.410 | 2 | 3.199185 | 6.398370 | 8 accepted sweeps, 11 trials, max edit 0.0177002 |
| 3B | C PEER | 13.680 | 3 | 6.832833 | 6.417908 | 18/36 sparse layers, 100% boilerplate skip |
| 3B | C shrinkage | 13.680 | 3 | 6.832833 | 6.417908 | 18/36 sparse layers, 100% boilerplate skip |
| 7B | Stock | 15.243 | 4 | 7.615617 | 14.141238 | Unmodified receiver |
| 7B | MoE* | 38.056 | 8 | 19.022327 | 25.548250 | One of two experts plus shared trunk |
| 7B | TIES* | 15.243 | 4 | 7.615617 | 14.141238 | Upstream TIES |
| 7B | A | 15.243 | 4 | 7.615617 | 14.141238 | 6 accepted sweeps, 25 trials, max edit 0.0253906 |
| 7B | B1 | 15.551 | 4 | 7.769757 | 14.449520 | 7 accepted sweeps, 42 trials, max edit 0.015625 |
| 7B | C PEER | 25.445 | 6 | 12.715555 | 14.476113 | 14/28 sparse layers, 100% boilerplate skip |
| 7B | C shrinkage | 25.445 | 6 | 12.715555 | 14.476113 | 14/28 sparse layers, 100% boilerplate skip |
| 32B | Stock | 65.539 | 17 | 32.763876 | 63.970617 | Unmodified receiver |
| 32B | MoE* | 174.258 | 37 | 87.123039 | 118.330763 | One of two experts plus shared trunk |
| 32B | TIES* | 65.539 | 14 | 32.763876 | 63.970617 | Upstream TIES |
| 32B | A | 65.539 | 14 | 32.763876 | 63.970617 | 2 accepted sweeps, 17 trials, max edit 0.00842285 |
| 32B | C PEER | 98.851 | 21 | 49.416738 | 65.064086 | 32/64 sparse layers, 100% boilerplate skip |

The 161 upstream shards cover the wider cache, including 23 stock shards.
The six compiled controls add 69 shards. The ten MUAT exports add 65.
For TIES* at 3B the file stores input and output weights separately, while
the configuration ties them. Count the shared matrix once. For MoE*,
subtract the inactive expert's three matrices per layer. For Track C,
use the mean number of real experts selected on the fit inputs and include
the shared branch and router. This convention does not measure latency.

A edits the final MLP down projection. The adaptive controller tries up
to eight sweeps with steps 1, 0.7, 0.5, 0.25, 0.12, 0.06 and 0.03.
B1 selects channels nonuniformly, then serializes a uniform physical
Qwen2 intermediate_size in every layer. The 512 clones per layer raise
width from 11,008 to 11,520 at 3B and from 18,944 to 19,456 at 7B.
There are no additional blocks.

C uses half the receiver layers for sparse circuits with 256 real experts
of width 128, eight null experts and top-eight routing. The zero gate
on the shared branch halves a doubled down projection. The number of
active specialists can range from zero to eight. The stored calibration
histograms concentrate at the endpoints. A null route need not save
kernel time. The first 3B shrinkage export stopped at a diagnostic
equality assertion. The replay matched the recorded statistics.

TIES* and MoE* are Unscreened External-Hub Same-Shape Reference Controls.
Upstream mergekit 0.1.5 used the reasoning and DRA pair at 3B, Math and
SFT at 7B, and Coder and R1-Distill at 32B. The upstream MoE compiler
warned about possible expert underuse in layers 0-3 and 35 at 3B, 0-3
at 7B and 0-6 at 32B. Revisions and eligibility are in
[the audit](mergekit_audit.json). No comparison attributes performance
differences to the compiler alone.
