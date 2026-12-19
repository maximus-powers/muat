# Study 48. Product-key routing and Ultra-Circuit inference

Does a 70B-parameter stack with about 13.7B active parameters decode at
the cost of a dense 14B model? We compared resident BF16 stacks,
isolated the routing and expert kernels, and loaded the wheel in vLLM.
These are synthetic systems measurements. See the [measurements](RESULTS.md)
for all seven stacks, phases and hardware classes, the
[protocol](PROTOCOL.md) for the workload and decision rules and the
[scoreboard](scoreboard.json) for unrounded values.

## Interpretation

No hardware class met the proposed cost target. With 13.705B to
13.708B active parameters per decode step, Ultra-Circuit cost 1.43
times dense 14B on L4, 1.55 times on L40S and 2.85 times on A100.
Dense 70B cost 3.20, 2.94 and 1.31 times Ultra-Circuit, respectively.
The fused stack improved prefill throughput over PEER on every class,
but PEER decoded slightly faster. All full-stack controls agreed on
both greedy tokens. Their BF16 logits differed by up to 0.05078125,
above the single-layer tolerance.

The twelve single-layer jobs overlapped for a peak of nine workers
under a shared ten-GPU quota. They ran over 351 seconds from the
earliest start to the last finish. Queuing extended the full study
beyond the target interval. For full stacks the first direct
device-transfer attempt failed on L40S. The measured comparison used
host transfers on every class, with every weight resident on a GPU.

The single-layer sweep contains 8,100 cells, each with seven methods
and eleven timed samples. Across eager, compiled and graph execution,
the largest absolute residual error was 2.24e-8 in FP32 and 3.06e-5
in BF16. Every all-sink and k=0 residual was exactly zero. The product
router matched all reference indices. The linear projection disagreed
on 95 slots. Its unfolded FP32 residual error reached 4.86e-4.

At 4096 experts the linear router was faster on all three GPU classes.
At 65536 the product router was 1.67 to 2.96 times faster by median
paired latency ratio. The eager compacted layer was slightly slower
than eager PEER on all three classes. Graph replay was faster, with
both kernel behavior and host launch overhead contributing to that
comparison. Results at width 128 do not predict the end-to-end ranking.

The graph-serving test found the plugin and three captured graphs per
GPU class. All eight greedy IDs matched the reference on L40S and A100.
On L4, BF16 greedy generation first differed at token 4. The reference
emitted 158 and vLLM emitted 70. Disabling graph capture on that checkpoint
produced the same eight vLLM IDs, so capture alone does not explain the
discrepancy. Eager and captured vLLM also agreed on both other devices.
The small checkpoint tests adapter behavior.
The stack comparison uses the package layers directly with cached
attention. A fixed seed does not guarantee identical CUDA random
tensors across hardware classes.

## Replay

Use Python 3.13 in this directory. The standard-library scorer checks
the full manifest, source map, workload coverage, raw hashes, numerical
controls and recomputed scoreboard without a Git checkout or network.

```sh
sha256sum --check SHA256SUMS
python3 -S score_frozen.py --verify
python3 -S score_frozen.py --scoreboard
python3 -S score_frozen.py --layers
python3 -S report.py
```

The layer command emits one JSON line per method and cell. Its key is
dtype, side length, rank, k and row count. Skip targets are in parts
per thousand. The reported rate counts rows. Per-million costs in
these rows cover one layer or one router call only.

The [development archive](development.json.gz) includes the measured
worker scripts and all timing samples. To reproduce the freeze in a
clean copy, supply `freeze.py` with a directory containing `dist/`,
`development/` and `SHA256SUMS` from the development volume. The
[volume inventory](raw.sha256) checks the downloaded subset.
[Runtime identities](runtime.json) record the exact wheels, archives,
images and dependency versions. Each worker runs `worker.py` with
arguments for the panel, GPU class, job and output path. Only the
development panel is open for exploratory execution.

For the study tests install Modal 1.7.0, pytest, mypy and Ruff 0.14.9.
CUDA dependencies stay in the worker images.

```sh
pytest -q
mypy --strict .
ruff check .
ruff format --check .
```

## Confirmation status

The initial launch at `8340a31dbea00afb3713ea9f47b294de952f05ad`
(`ap-bX1opvcmCrAa2qdOwiz9Nx`, `fc-01MA69RDQEHWAEDQA1RF0YYBYE`) consumed
its claim at `1/1/1/0/0` on `muat-study48-stage2-prod-vol` when the
twelve network-blocked kernel payloads exceeded Modal's inline return
threshold and could not resolve external blob-storage DNS. That volume
remains preserved untouched. The transport-only replacement launch binds
`muat-study48-independent-audit-v2:/referee.json` and an empty
`muat-study48-stage2-recovery-vol` (`0/0/0/0/0`) under authorization
suffix `_v2`, with all package sources, batch sizes,
workloads, seeds, metrics and thresholds unchanged. The local
synthetic export test does not contact Modal.
