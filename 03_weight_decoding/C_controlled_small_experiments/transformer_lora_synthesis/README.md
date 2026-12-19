# Synthesizing Pythia adapters from unlabeled responses

The **conditional prefix** had the lowest mean loss, 2.17539 nats per
answer byte, compared with 2.51971 for the base. It improved byte NLL
on two of four domains. The primary SVD synthesis comparison was negative.
Its loss exceeded the base by **4.48718 nats per byte** and exceeded raw
factor regression on all four domains. Shuffling changed its mean loss
by less than 0.00001. Five distinct operator digests appeared across eight
held-out adapters. The study found no useful assignment effect for this
operator bank. The gauge witness gave identical outputs under the change
of coordinates and a maximum absolute error of 30 at the factor midpoint.

Validation selected step 64 for raw MSE and step 32 for both SVD and
prefix. The second table reports byte NLL. Lower is better.

| Method | Nats per byte | Token accuracy |
| --- | ---: | ---: |
| BaseModel-ZeroLoRA | 2.51971 | 37.24% |
| WeightMSE-UnalignedLoRA | 2.93964 | 34.41% |
| SVDCanonical-OperatorBasis-LoRA | 7.00689 | 28.78% |
| ConditionalPrefix-Emulator | 2.17539 | 40.07% |
| Constant-MeanProbe | 6.78575 | 11.07% |
| Shuffled-Probe | 7.00689 | 28.78% |

| Held-out domain | Base | Raw MSE | SVD basis | Prefix | Mean | Shuffled |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| csv_transform | 2.4842 | 3.0763 | 10.0252 | 2.6427 | 10.3495 | 10.0252 |
| key_value_lookup | 2.0400 | 2.9032 | 6.9959 | 1.7867 | 7.0142 | 6.9959 |
| logic_modus_ponens | 2.0156 | 2.5948 | 6.4296 | 2.0166 | 5.1878 | 6.4296 |
| unit_conversion | 3.5390 | 3.1843 | 4.5768 | 2.2556 | 4.5914 | 4.5768 |

## What the decoder sees

Each adapter supplies next-token probabilities for the same 64 unlabeled
prompts. The signature stacks log probability changes at the frozen base
model's top 32 tokens on each prompt. Only training signatures determine
normalization. Functional training compares full vocabulary distributions
on all 64 prompts. No held-out factor, task description or answer enters
synthesis. Each held-out adapter is discarded after observation.

The [domain generator](domains.py) defines 24 task variants and 28 fits.
JSON schema, SQL selection, Python typing and symbolic algebra each supply
four training variants and a fifth validation variant. Modus ponens, CSV
transformation, key lookup and unit conversion are held out as entire domains.
Each has two independent initializations on the same 48 fit rows. The 32
evaluation rows per variant use another template and number range. The
probe, fit, validation and test prompts are disjoint. Two seeds on one
domain count as one unit.

The [frozen base](transformer.py) is EleutherAI/pythia-70m at
`a39f36b100fe8a5377810d56c3f4789b9c53ac42`, the revision in the
[weight-decoding protocol](../../E_empirical_large_experiments/yoneda_decode/protocol.py).
Only the final GPT-NeoX block receives rank-eight updates to Q, V and
the MLP output projection. K remains unchanged. Each adapter takes 24
AdamW steps at 0.003 in batches of eight. The scale is 16/8.

For a consistent factorization convention, let A map into the rank
space and B map out. Every invertible R leaves the effective operator
unchanged because (B R)(R inverse A) = B A. For R = -I, the arithmetic
midpoints of the two A factors and of the two B factors are both zero.
The original operator can be nonzero. The [executable witness](../../weight-decoding/src/weight_decoding/lora_synthesis.py)
checks the output discrepancy on a fixed input. This construction alone
does not predict how raw regression will perform.

## Comparison

- **Zero LoRA** uses the frozen base unchanged.
- **Raw MSE** predicts mixtures of unaligned training factors with a squared
  error loss on the concatenated A and B coordinates, then multiplies them.
- **SVD basis** takes a thin SVD of each scaled training operator through
  small QR factors in host float64. Recombining singular triplets removes
  sign choices. A softmax predictor mixes 16 such operators per block with
  common coefficients. The mixture can have rank above eight. Only the 16
  training adapters enter the bank.
- **Prefix** predicts four soft input embeddings. Both the prefix and SVD
  decoders minimize functional probe KL. All three predictors take 96 AdamW
  updates at 0.001. Selection minimizes mean validation byte NLL at steps
  32, 64 and 96 with earlier ties preferred.
- **Mean and shuffled** run the SVD decoder on the average training
  signature and the next held-out domain at the same seed, respectively.

The [manifest](frozen_v2_manifest.json) binds model files, prompt hashes,
seeds, input and output hashes, code and selection rules before scoring.
The [results](study_summary.json) show both seeds and their domain means.
NLL uses natural logarithms per UTF-8 answer byte, including the leading
space. Token accuracy is exact next-token argmax under teacher forcing.
Neither metric measures whole-answer generation. The primary comparison
is SVD minus the base in domain-mean byte NLL. Four small synthetic domains
give limited evidence about general transfer.

## Replay

From the repository root, use the [same private environment](../../E_empirical_large_experiments/from_scratch_hillclimb_v2/README.md#replay)
in a separate copy without the generated manifest or summary. Run
`python 03_weight_decoding/C_controlled_small_experiments/transformer_lora_synthesis/bridge.py`.
The runner checks aggregate disk headroom, verifies the SafeTensors digest,
disables remote code, locks Metal and removes the private download directory
on exit. It uses no hosted inference or training service.
