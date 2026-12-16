# Cross-architecture manifold transfer

Can a model trained on two Transformer families predict a third family's adaptation from behavior alone? Across three development folds the learned forecast lost to the best simple control, and reconstruction increased divergence from the three-seed mean. The final model fits all three open families. The selective state-space test remains sealed.

## Development results

Each row evaluates 18 specialists on the same 144 validation items in 12 generator families. Smaller forward KL in nats is better. Gain subtracts the learned KL from the smallest control KL.

| Excluded family | Unchanged mid | Temperature | Secant | Forecast | Forecast gain | Single seed | Reconstruction | Denoising gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SmolLM2 | .000949 | .141405 | .000754 | .001655 | -.000901 | .000041 | .000236 | -.000195 |
| Pythia | .007524 | .024593 | .018264 | .009989 | -.002466 | .001676 | .002964 | -.001287 |
| Qwen2.5 | .012205 | .370545 | .040071 | .012458 | -.000253 | .003170 | .003619 | -.000449 |

Consensus across the excluded family's specialists scored 58 versus 69 correct for its best single donor on SmolLM2, 33 versus 43 on Pythia and 80 versus 81 on Qwen2.5. The two training families supplied the mean calibration weight per specialization and seed. This diagnostic differs from the reserved comparison across all architectures.

[Family vectors and panel indices](results/development.json) | [Bank hashes](results/bank.json) | [Durability proof](results/durability.json) | [Analysis plan](PLAN.md)

## Design

The earlier [single-family experiment](../generalist_manifold_denoising_and_fusion/) motivated the comparison. This experiment changes the architecture mix, adaptation budget, answer strings and tasks. Its direct baselines share every adaptation and capture with the learned predictor.

The [model records](models.json) bind native safetensors revisions. Development uses Llama with SwiGLU, parallel-residual GPT-NeoX and Qwen2 with grouped-query attention and biased projections. Only metadata was required for the two reserved Mamba sizes. The three open tokenizers have different hashes. Native subwords never cross the observation interface. Each score sums teacher-forced log probabilities over the complete continuation including its leading space, divides by the UTF-8 byte count and uses the same four strings across models. The tokenizer must exactly round-trip both spans without a boundary merge. The four-way softmax is a restricted content distribution.

Python expressions and SQLite queries execute directly. Other tasks use integer arithmetic, clinical register data, Boolean pairs and word completion from untemplated [Project Gutenberg](https://www.gutenberg.org/) passages. Clinical records are synthetic administrative data. No clinical expertise is measured. One distinct book supplies each prose family. The raw [source hashes](books.json) fix the texts. Every split uses disjoint generator indices and independent random streams per domain and form. Both prompt variants are checked for exact collisions. Equal byte counts and balanced answer positions give the fixed first-tie length rule 25%. Shared operations and pretraining exposure can still induce dependence.

| Split | Forms per domain | Items per form | Total |
| --- | ---: | ---: | ---: |
| Donor adaptation | 2 | 48 | 576 |
| Probe | 2 | 8 | 96 |
| Fit | 2 | 12 | 144 |
| Validation | 2 | 12 | 144 |
| Reserved | 8 | 12 | 576 |

Each seed starts from the same base. AdamW updates the final block alone for 20 steps at 0.0001 with gradient clipping at one, batches of 12 and BF16 autocast. Seeds 101, 211 and 307 select training batches. Captures after updates 4, 12 and 20 use FP32 inference and FP64 span accumulation. Each trajectory stores three behavioral snapshots and a late block on the private volume. Model sizes, family identifiers, update counts and tokenizer features never enter the predictor.

Each fold selects 24 of 96 probe items by log determinant on fit donors only. At each observation the global vector contains centered probe scores and the change in mean negative log probability per byte of the correct probe spans. Its first change is zero. The package TrajectoryDenoiser learns from these vectors and centered local scores on fit items for 500 minibatches of 48 with noise 0.025 and AdamW at 0.004. Prediction sees exactly two observations. The fixed training recipe also fits the final model. The temperature control minimizes four-way middle-checkpoint probe cross entropy for each donor. This objective can yield overconfident predictions of the later distribution.

## Verification and reproduction

Run from this directory. A copy of the study alone suffices for the first two commands. The second uses invented numeric vectors in memory and never writes scoring files.

```sh
python -S score_frozen.py
python -S synthetic_replay.py
ruff check .
ruff format --check .
mypy --strict .
pytest -q
```

The development environment used Python 3.12, PyTorch 2.8.0, Transformers 4.57.3, safetensors 0.8.0 and Modal 1.7.0. Install the repository distributions behavioral-fingerprinting 0.6.0, behavioral-algebra 0.4.0 and weight-decoding 0.8.0. Package source hashes in the manifest bind the two imported libraries. The algebra distribution's module version constant still says 0.3.0.

For an independent reproduction use an isolated copy of the volume and checkout so frozen objects remain intact. Keep the pinned revisions. Run `python sources.py` to validate raw books, `python launch.py` on an authenticated Modal driver for the L40S map, then `python study.py` on a mounted L40S after reloading the volume. The two CPU helpers in the scorer implement `proof()` inside an app context. Save its JSON in results/durability.json before running `python freeze.py`. The manifest binds the study sources and development records. The separate [binding](stage2_scorer/scorer_binding.json) binds that manifest and the scorer. GPU refits can vary. Offline replay uses frozen vectors.

The [mounted scorer](stage2_scorer/evaluate_heldout.py) requires the exact binding digest and explicit human authorization. It has no development mode. A future authorized run commits four files on the volume. Only after retrieving those files can `python -S score_frozen.py replay --verify` verify a real score. The script checks numerical replay and file consistency. It cannot independently authenticate the human who supplied an authorization string.
