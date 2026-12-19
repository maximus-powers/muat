# Study 48 protocol

## Question and units

Can the weight-decoding 1.1.0 product-key kernels lower inference cost
at fixed hardware and preserve numerical and generation behavior?
The development data describe randomly initialized synthetic models.
They measure systems behavior. They provide no evidence of language
quality or a theorem about learned weights.

The source map covers the 115 Python files below the three distribution
source roots in commit `759a208a08e502a9473e563265b8e640ea4248f8`.
Its SHA-256 is computed over the sorted compact JSON file map with
no trailing newline. The other canonical JSON records end with one LF.
The development volume is `muat-study48-ultra-circuit-engine-vol`.
Its root `SHA256SUMS` lists the selected raw records, exact executed
worker sources and distributions. The repository copy is `raw.sha256`.
The compressed evidence contains the records and sources verbatim
after canonical JSON encoding. The scorer checks their digests and
compares the shared scripts by syntax tree, allowing type-checking
comments. The original worker and layout scripts are preserved in the
fixed development archive. Confirmation uses the versions in this
directory and checks their hashes against each worker record. The
wheels and source archive were built from isolated copies of the
package inputs. Their Python contents were compared to the map.

## Single-layer test

Take the Cartesian product of two activation and expert dtypes (FP32
and BF16), three square banks (64, 128 and 256 per side), ranks 32, 64
and 128, k in {0, 2, 4, 8, 16}, five target sink fractions (0, .5, .788,
.818 and 1), six row counts (1, 8, 32, 128, 512, 2048) and three GPU
classes. Width 128 fits the largest real bank and uncompacted gather on
an L4. Batch means token rows, independent of sequence order. The full
layout separately exercises width 3584. Each worker owns one positive k
and the k=2 worker also covers k=0.

For n rows the first round(n times fraction) rows have a positive
sentinel in coordinate zero. All others have a negative sentinel.
The router ignores this coordinate for real experts. Sixteen sink keys
use it alone. Record actual skipped slots. Small n can map several
targets to one realized fraction. At k=0 all residuals are zero and
there are no routed slots. Parity compares each residual to the package
reference selector followed by the uncompacted PyTorch operator.
Check selected indices and probabilities separately. Reject missing
cells, invalid samples and nonfinite data. Report failed comparisons.

The product router searches two sub-key lists then the candidate pairs.
For fixed k its projection width is O(sqrt(E)). The full grouped operator
also builds E+1 CSR offsets and sorts slots. No sublinear complexity is
claimed for the entire forward pass. The eager path calls the public
API. The Inductor full graph uses the same registered custom operators
after scalar and shape checks outside the graph. The public wrapper's
`math.isfinite` check failed Dynamo tracing on Torch 2.9.0.
At k=0 the compiled path returns zeros directly. CUDA graph capture uses
the eager fused call and fixed buffers. Inputs change after capture.

PEER uses the same router and computes dummy slots even for sinks.
The unfolded Qwen2Moe-style control materializes all pair sums as
linear router weights and runs softmax over every expert and sink,
top-k without renormalization and uncompacted SwiGLU. This algebraic
control preserves the shared highway in the full model. It does not
load a pretrained Qwen checkpoint. The paired router-only measurements
exclude the expert bank call. The dense projection has E rows versus
2 sqrt(E) for the product keys, excluding the same sink rows. At E of
4096, 16384 and 65536 this is a 32, 64 and 128 fold difference in
router storage. Both routers are resident during these timings.

## Resident decoders

Each BF16 model has untied 32,768-token embeddings, RMS normalization,
128-wide rotary attention heads, grouped KV heads, causal attention
and gated SwiGLU. All weights are resident concurrently within a model.
Every model on one hardware class uses the same sequential partition
count, with explicit host staging between partitions. This includes
the cost of idle cards. These paired costs do not optimize deployment
size for smaller models.

| Model | Width | Layers | KV heads | Shared intermediate | Parameters |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense 7B | 4096 | 32 | 8 | 13696 | 6,996,365,312 |
| Dense 14B | 5120 | 40 | 8 | 18144 | 14,000,215,040 |
| Dense 32B | 6144 | 64 | 8 | 22016 | 32,011,720,704 |
| Dense 70B | 8192 | 80 | 8 | 29184 | 69,995,864,064 |
| Ultra-Circuit | 3584 | 80 | 4 | 12800 | 69,985,259,008 |

The 40 even layers apply only the dense highway after attention.
The 40 odd layers add 4096 rank-32 experts each, k=8 and eight sinks.
The two 64-row keys per sparse layer total 18,350,080 parameters.
The corresponding unfolded matrices total 587,202,560. The FP32 bus
carries two 64-vectors through dense layers and updates at sparse
layers with momentum .25. The unfolded control uses a 4096-vector.
Active parameters count the non-bank weights plus 344,064 per selected
real expert. They include the full embedding inventory by convention.

A request has one 128-token prompt. Prefill writes every KV cache and
computes last-position logits. Decode takes its first greedy completion
and writes the next cache entry. Replay the same step at fixed context.
Collect all layer assignment counts outside the timed pass. Compare
greedy IDs and max absolute logits with the same stack's PEER and
unfolded substitutions. Random GPU initialization can differ across
devices. Pair observations within hardware and worker.

## Serving audit

Install the companion wheels, build and import the source distribution,
then force-install the wheels. The entry point in `vllm.general_plugins`
is selected through the plugin allowlist. The runtime loads it, and
the audit checks both the package status and the live model registry.
The vLLM 0.13.0 loader could not import Attention from the locations
expected by this adapter. Version 0.16.0 exposes the required class.

The single-device adapter uses a two-layer BF16 PrintedModel checkpoint
with width 256, four query heads, two KV heads, one 4096-expert layer,
rank 32 and k=8. Greedily generate eight tokens without EOS termination.
Compare the entire sequence to PrintedModel recomputation on the same
checkpoint. Count concrete CUDA graphs in the model runner for decode
sizes 1, 2 and 4. Prefix caching is disabled. A development diagnostic
replaces the compilation configuration with `enforce_eager=True` and
checks checkpoint identity before comparing sequences. The serving
timing includes prompt handling and all eight outputs. This small
adapter audit does not estimate 70B vLLM throughput.

## Timing and decision rules

There is at least one warmup per measurement. Retain eleven samples.
Single-layer timings use successive CUDA events on one stream.
Full-stack timings use synchronized wall time across all devices.
Serving timings use synchronized wall time for a complete request.
Use the median and nearest-rank p95 (the maximum at eleven samples).
Report the median of paired latency ratios across nonzero-k cells.
Rows sharing a bank or captured graph are correlated. No independent
replicate inference or confidence intervals are claimed.

Peak memory is the PyTorch allocated high-water mark, summed across
devices for the stack. It excludes the CUDA driver and non-PyTorch
allocations. Active bytes are a weight-read estimate with shared dense
matrices amortized across the batch, one input embedding row per token
and per-slot expert reads. Include dummy reads for PEER and unfolded
controls. Exclude caching, activation reads, allocator traffic and
scratch space. No hardware DRAM or SRAM counters were collected.

Use [Modal GPU list prices](https://modal.com/pricing) observed on
2026-12-19. Per-second rates are USD 0.000206 for L4, 0.000553 for
L40S and 0.000747 for A100 80 GB. Divide the per-second rate times
device count times one million by median tokens per second. This
excludes CPU, host RAM, queues, setup, idle time between requests and
discounts. Prefill uses input tokens. Only decode and generation costs
use output tokens.

The single-layer gate requires errors below 1e-5 FP32 and 5e-3 BF16
for all fused modes and product probabilities, exact product IDs and
zero all-sink and empty residual error. Full-stack logit drift is
reported separately. Require exact greedy token agreement between
stack substitutions and between the captured plugin and reference,
plus at least one concrete graph. For the registered cost comparison
require Ultra-Circuit decode cost at most 1.25 times dense 14B and at
most a quarter of dense 70B on each class. The 25 percent tolerance is
a study convention. Development results are descriptive. Apply these
rules unchanged on the single-use panel.

## Independent confirmation

The manifest fixes seeds 48001 and 48991, disjoint batch sets, different
prompts and context lengths 128 and 193. Stage 2 uses batches 3, 17, 96,
384 and 1024. It retains all methods and hardware, with no development
diagnostic reruns. There are 18 jobs and up to 15 concurrent requests.
The workspace quota can reduce actual overlap. The public seed fixes
the workload. Sealing governs execution and access to results.

Only after independent review and explicit human authorization may
an operator provide the scoped authorization to `confirmation.py`
through `MUAT_CONFIRMATION`. The value in `custody.py` is a public
scope identifier. Operational access controls must establish human
consent. The initial single-use launch at commit
`8340a31dbea00afb3713ea9f47b294de952f05ad` (`ap-bX1opvcmCrAa2qdOwiz9Nx`,
`fc-01MA69RDQEHWAEDQA1RF0YYBYE`) permanently preserved
`muat-study48-stage2-prod-vol` at `1/1/1/0/0`: all six full-stack and
serving workers returned inline, whereas all twelve network-blocked
kernel workers (`1.18` to `2.40` MB uncompressed JSON) exceeded Modal's
inline return limit and failed external blob-storage DNS lookup. The
transport-only replacement confirmation retains all 115 package
sources, distributions, worker scripts, seeds, batch sizes,
workloads, metrics and decision rules unchanged, writes worker outputs
to `muat-study48-stage2-transport-v2` verified against inline SHA-256
and byte-length receipts, requires distinct authorization suffix `_v2`,
binds independent read-only volume
`muat-study48-independent-audit-v2:/referee.json` (`binding`, `scope`,
`status` equal to `independent-pass`), reserves
`muat-study48-stage2-once-v2`, and writes to an empty
`muat-study48-stage2-recovery-vol` provisioned only after approval.

Each confirmation record gives the panel, base seed and a SHA-256
digest of the job and measured workload. The layout records give the
input lengths for prefill and decode on each model in that order.
Scoring requires 193 prompt tokens, one decode step and seed 48991.
Serving records use the seven-token prompt and eight generated tokens.
Kernel records identify the ordered grid for their shard.

The coordinator checks the three wheels and source archive on the
read-only mount against the distribution digests and package source
map before reserving the panel. Each worker checks the digests again.
A conditional dictionary insertion reserves the scope across launches.
Only the coordinator mounts production storage. It commits claim,
reservation, run, outputs and commitment in that order and checks each
readback. Interruption spends the claim. No automatic retry or result
selection is permitted. The only offline additions are
`heldout.json.gz` and `heldout.sha256`. Compare their
digest to the production commitment independently. A bare checksum
cannot establish provenance. Synthetic exports are accepted only as
the exact offline fixture and carry no scientific conclusion.
