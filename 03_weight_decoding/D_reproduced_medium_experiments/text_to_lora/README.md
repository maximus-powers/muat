# Text-to-LoRA experiments

The released Text-to-LoRA checkpoint improved OpenBookQA accuracy by **20.00
percentage points** over the base model. In a separate reconstruction trial,
**all five conditioning media failed** the transfer gate on unseen task
families. The static generalist experiment yielded **development scores only**.
In the [0.2.0 functional SFT study](#functional-sft-medium-swap-020), all four
trained media reduced answer NLL, but the decision arm failed the family
specificity test. OpenBookQA stayed closed for that study.

This directory vendors [SakanaAI/text-to-lora](https://github.com/SakanaAI/text-to-lora/tree/8ba77493eb8c732bac41c22ca76117dcacfcf2a4)
at `8ba77493eb8c732bac41c22ca76117dcacfcf2a4` with its [Apache-2.0 license](LICENSE).
[Upstream provenance](UPSTREAM_ORIGIN.md) records the retained files and
[patch](muat.patch). The [changelog](CHANGELOG.md) summarizes the runs.

## Empirical Results

### Official Text-to-LoRA checkpoint on OpenBookQA

`eval-published` at `10b67a8f3772c19f8c02cb2260459819cf05ab4a` scored all
500 OpenBookQA items. The primary score averages three evaluation descriptions.
Only this benchmark ran, so the ten-task `AVG` is suppressed.

| Mistral-7B-Instruct-v0.2 condition | Accuracy |
|---|---:|
| Base, adapter disabled | 54.40% |
| Released Text-to-LoRA, `eval_descs` | **74.40%** |
| Released Text-to-LoRA, `other_train_descs` | 72.60% |
| Released Text-to-LoRA, `random_descs` | 71.00% |

The [upstream README](https://github.com/SakanaAI/text-to-lora/blob/8ba77493eb8c732bac41c22ca76117dcacfcf2a4/README.md#L166-L191) reports
75.07% for the released model. Our primary result was 0.67 percentage points
lower. The upstream authors report variation across vLLM runs at a fixed seed.

**Checkpoint and runtime.** The loader checked the SHA-256 of
`trained_t2l/mistral_7b_t2l/hypermod.pt` at Hugging Face revision
`6e571eda2188b216f027263cd28c99c0fdcf2fa3` against
`0d9a0862b1dc203b8edfb996b9c8bb8eefee99ddf37f0f7397f4d01a45868c4f`
and loaded the state dict strictly. The text encoder was
`Alibaba-NLP/gte-large-en-v1.5@104333d6af6f97649377c2afbde10a7704870c7b`.
Hugging Face backbone construction used SDPA with `transformers==4.46.2`.
Scoring used the unmodified `vllm==0.5.4` path with `full_eval=True` and
`use_icl=False`.

Two implementation details affect reproduction.

- **Head ordering.** The upstream loader derives module indices from a set,
  so hash order can swap the heads. The release serializes `heads.*` as
  `[v_proj, q_proj]`, while `AB_offset.*` and `args.yaml` use
  `[q_proj, v_proj]`. The [loader](muat/released_checkpoint.py) binds
  `module_to_int` from `heads.*` to `{"v_proj": 0, "q_proj": 1}`. Auxiliary
  tensors are keyed by module name.
- **Adapter scale.** The release specifies `r=8`, `alpha=16`, `use_rslora=True`.
  vLLM 0.5.4 ignores that flag and applies `alpha / r = 16 / 8 = 2.0`.
  Modern PEFT honors it and applies `alpha / sqrt(r) = 16 / sqrt(8) ≈ 5.657`.
  The separate HF/PEFT port emulates the vLLM scale.

### Adapted Lots-of-LoRAs reconstruction on unseen families

**All five media failed the dev gate (5/5), including `gte`.** The runner
exported adapters from benchmark descriptions before gating. The opening rule
required `muat_probes` to pass. **Zero downstream benchmark items were opened
or scored** (`benchmarks_opened: false`). The OpenBookQA evaluation above ran
independently with the released checkpoint.

`train-recon` at `10b67a8f3772c19f8c02cb2260459819cf05ab4a` used public
Lots-of-LoRAs adapters (`r=16`, `alpha=32`, `[q_proj, k_proj, v_proj]`).
Sakana's 479/11 split shares three Super-NaturalInstructions (SNI) families
between training and validation (`mmmlu`, `mnli`, `qasc`). The
[family-disjoint split](splits/lots_of_loras_490.json) excluded 19 of the
490 tasks and allocated 402 training tasks across 145 families, 28 dev tasks
across 18 unseen families and 41 held-out tasks across 18 families. Train/dev
family overlap was zero.

The trial varied the conditioning input while holding the reconstruction
objective fixed. It compared GTE embeddings, passive backbone states and
active probe contrasts against task-shuffled and constant embeddings.
Each medium used 151,786,528 trainable parameters, 16 descriptions per task,
seed 42 and 200 epochs of `factor_l1`. The FLOP audit matched the active
`muat_probes` and `passive_backbone` schedules at 55,280 backbone passes and
2,581,228 tokens each. The table reports dev means across 28 tasks.

| Medium | `mean_diag` | `mean_offdiag` | Task margin | 18-group $p$ | Diversity | Action error (`pred`) | Teacher KL |
|---|---:|---:|---:|---:|---:|---:|---:|
| `gte` | 0.0558 | 0.0565 | -0.0007 | 0.5147 | 0.5338 | 1.0104 | 6.7356 |
| `passive_backbone` | 0.0547 | 0.0510 | 0.0037 | 0.4993 | 0.5681 | 1.0014 | 7.0694 |
| `muat_probes` | 0.0477 | 0.0559 | -0.0082 | 0.5897 | 0.5318 | 1.0080 | 7.0268 |
| `shuffled` | 0.0438 | 0.0522 | -0.0084 | 0.7356 | 0.5911 | 1.0124 | 6.9856 |
| `constant` | 0.0845 | 0.0845 | 0.0000 | 0.4618 | 0.0000 | 0.9935 | 6.6090 |

For $M_{ij}=\cos(\widehat{\Delta W}_i,\Delta W_j)$, the specificity margin
averages each task's matched cosine minus its mean mismatched cosine.
It equals the diagonal mean $\bar{M}_{ii}$ minus the off-diagonal mean
before rounding. The one-sided permutation test samples 2,000 bijections of
18 source families, allowing fixed points. It averages target columns within
each assigned family and sums over source tasks. This weights multi-task
families differently from the task margin. Diversity is one minus the mean
pairwise cosine between distinct tasks' predicted updates.

The [gate](muat/eval.py) required a diagonal mean above 0.05, an off-diagonal
mean below 0.95, a margin of at least 0.02, $p < 0.01$, diversity of at least
0.02 and lower normalized action error than both references. No medium met
the margin or significance threshold.

Normalized action error is the squared Frobenius error divided by the squared
target-update norm. The zero update (`origin`) scored **1.0000** and the
arithmetic mean of training updates (`train_mean`) scored **1.0093**.
The L1-trained `constant` network learned one shared prediction (error
**0.9935**, zero diversity). It is a separate control from `train_mean`.
Answer-only teacher KL fell from **10.9500** for `origin` to **6.6090–7.0694**
across media. Even the constant control achieved that reduction, so lower KL
alone does not establish task-specific transfer.

The factorization is non-identifiable under $GL(r)$ because
$(BR)(R^{-1}A)=BA$ for any invertible $R$. This could contribute to the
failure, but `factor_l1` alone cannot isolate its effect. Sakana also tested
full $\Delta W=BA$ reconstruction and found no zero-shot advantage over
factor regression in [Appendix K of arXiv:2506.06105, §A11](https://arxiv.org/html/2506.06105v2#A11).
[Figure 3](https://arxiv.org/pdf/2506.06105#page=5) measures compression on
training tasks. The zero-shot gains in [Table 2](https://arxiv.org/pdf/2506.06105#page=6)
used end-to-end supervised fine-tuning (SFT).

The SHA-256 of `dev_gate_receipts.json` is
`d7aca0728a3cd238eee7193ad5e485de03e514a26861b8eb71fda867b55b10d8`.
`train_recon_summary.json` records the same digest and no benchmark scores.

### Static Qwen2.5-1.5B-Instruct generalist

**Development-only diagnostic.** Gate 0 failed (`gate0.passed = false`).
`train-generalist` ran at `10b67a8f3772c19f8c02cb2260459819cf05ab4a`.
The experiment used 56 bank members across eight packs of four source
families, plus four independent probe sources. Gate 0 required every member
to retain at least 90% of its original answer-NLL gain after covariance
protection. Only 55 of 56 passed. All members remained in the bank.

A ridge decoder mapped specialists' probe responses to a single combination
of weight updates. The target used the probe coordinates of the best dev
specialist for each pillar. The runner selected one of six decoder settings
on dev and froze the resulting weights after an FP32 addition and BF16 cast.

Each score averages $\exp(-\mathrm{NLL})$ over dev examples within each pillar,
then weights the four pillars equally. NLL is mean answer-token negative log
likelihood. Higher is better. Selection used only dev scores.
The decoder comparison holds ridge at 0.1 and scale at 1.0, the settings
selected on dev. Probe controls use the same refinement budget. The two
merge methods shown use the dev-selected density 0.5 and multiplier 1.0.

| Method | KL refinement steps on `fit` | Dev macro |
|---|---:|---:|
| `origin` | — | 0.3952 |
| `behavioral_decoder` | 0 | 0.4202 |
| `static_hull_sum` | — | 0.4323 |
| `shuffled_probes` | 40 | 0.4386 |
| `behavioral_decoder` (frozen) | 40 | 0.4493 |
| `constant_probes` | 40 | 0.4572 |
| `dare_ties` | — | 0.4869 |
| `knots` | — | 0.4982 |
| `mt_lora` | — | **0.5590** |

After 40 steps of post-decode KL refinement on `fit` data, constant probes
outscored the behavioral decoder (0.4572 vs 0.4493). Refinement appears to
have overridden the initial probe code. The gain over the unrefined decoder
cannot be attributed to task-specific probe information. A cleaner test
would decode directly into weight space without refinement.

**Panel exposure and interruption.** Selection finished with the panel sealed.
The initial worker then unsealed 788 confirmatory items, including 434 with
verified scorers (87 coding, 96 general knowledge, 93 knowledge work and
instruction following, 158 science and math). A client disconnect interrupted
generation before any confirmatory scores were persisted or returned.
The panel counts as opened.

The resume check at `213b5f661675d9dd8ba357e8bd0113e1d96ce0bb` verified the
four pinned artifacts below, all 788/788 ordered item IDs and stems, and the
comparator training ledgers. The original specialist factors were unavailable.
Retraining the GPU LoRA factors failed the frozen candidate's exact BF16
tensor check on the first edited matrix (`warn_only=True` deterministic mode;
mismatch magnitude and cause unmeasured).
The resume stopped before generation, with **zero arms generated or scored**
on that attempt. We make **no confirmatory claims**. Future runs should save
and hash every specialist's factors before unsealing the panel.

| Artifact or replay record | SHA-256 |
|---|---|
| `generalist_dev_receipts.json` | `8cdf3d6e8944d6a9161893f0d95fc3aa4f1255fc828f2a6d877d25882a4f2ea4` |
| Opened-item ledger | `5ac58a14f02db7b7bda53c8fd82ca10e6c5c8acb01939036dc6801abdef41f33` |
| Frozen `model_bf16.pt` | `065d2a38a92108db5eb68812428b38c1f1fc9b9ea020568224d9e6663a3f0029` |
| Frozen `config.json` | `7cbf73d06ebae82aa66c46be28cf66749261ccbf38c90e87c8108d989803d94d` |
| Derived `replayed_item_bindings_sha256` | `c70639b5cde5ce757f9b3c548f3887f7dec9d4ae13eb138c32d874a919cadb8f` |

### Functional SFT medium swap (0.2.0)

**Development stopped before OpenBookQA.** All four restored hypernetworks
reduced answer negative log likelihood (NLL) on 28 development tasks from
18 unseen SNI families. The sole decision arm, `muat_probes_concat`, had the
lowest matched NLL, but its advantage over mismatched families did not meet
the prespecified significance threshold ($p = 0.1259$). The **five evaluated
arms** include the unadapted base. The 74.40% OpenBookQA score above belongs
to the separate 0.1.0 released-checkpoint reproduction.

#### Does matching the family help?

Each family receives equal weight on both axes of the answer NLL matrix.
Matched NLL averages its diagonal. Off-family NLL averages the remaining
cells. The margin is off-family minus matched NLL, so positive values favor
matching. Hits count random family assignments with NLL at least as low as
the matched diagonal in 10,000 permutations (seed 42, fixed points allowed).

| Arm | Matched NLL | Off-family NLL | Margin | Hits | One-sided $p$ | Mean cosine | Min norm | Trainable parameters |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `muat_probes_concat` | 1.184528 | 1.225297 | +0.040769 | 1,258 | 0.125887 | 0.714616 | 17.676155 | 55,424,000 |
| `gte` | 1.185442 | 1.200246 | +0.014804 | 3,453 | 0.345365 | 0.775860 | 18.640517 | 55,424,000 |
| `muat_probes` | 1.197491 | 1.277041 | +0.079549 | 616 | 0.061694 | 0.721998 | 18.067716 | 55,424,000 |
| `passive_backbone_concat` | 1.218730 | 1.249070 | +0.030340 | 2,108 | 0.210879 | 0.705263 | 17.498689 | 55,424,000 |
| `origin` | 11.485731 | 11.485731 | 0.000000 | 10,000 | 1.000000 | — | — | — |

For **`muat_probes_concat`**, matched NLL was **1.184528** versus **1.225297**
off-family. The margin was **+0.040769**, with 1,258 of 10,000 assignments
doing at least as well, giving `p = (1258 + 1) / 10001 = 0.125887`. Its
matched NLL was only **0.000914** lower than `gte` (1.185442). This test
measures family specificity within each medium. It cannot establish
superiority over `gte`.

`origin` is a separate comparison with adapters disabled. Even off-family
pairings retained **99.60%** of the absolute NLL reduction from `origin`
to matched conditioning, calculated as
`(11.485731 - 1.225297) / (11.485731 - 1.184528)`. This is consistent with
shared adaptation, but the cause remains unresolved. Swapping adapters
after training cannot substitute for training `shuffled` and `constant`
to distinguish task conditioning from a shared SNI response format.

#### What changed with functional supervision?

The hypernetworks learned from answer tokens via the vendored
`get_loss_batch` loss in place of `factor_l1` regression on LoRA factors.
Across the four trained media, matched NLL fell from 11.4857 for `origin`
to 1.1845–1.2187. All margins were positive (+0.0148 to +0.0795).
Concatenated behavioral probes scored 1.1845, compared with 1.1854 for `gte`
(`Alibaba-NLP/gte-large-en-v1.5`) and 1.2187 for concatenated passive
hidden states (`passive_backbone_concat`).
Averaging the four suffix contrasts into one vector (`muat_probes`) gave
the largest margin (+0.0795, $p = 0.0617$).

All four passed the adapter diversity checks. Mean pairwise cosine between
effective updates was 0.7053–0.7759 and minimum norms were 17.50–18.64.
The 0.1.0 reconstruction receipt above gives mean cosines of 0.4089–0.4682
for the nonconstant media (one minus diversity) and 1.0000 for `constant`.
The earlier run failed on specificity. These results do not establish that
SFT reversed adapter collapse.

#### Why the comparison stopped

`muat_probes_concat` passed four of five strict necessary checks. It beat
`origin` on matched NLL (`matched_nll_lt_origin`), had a positive margin
(`margin_gt_zero`), and cleared `mean_cosine_lt_0_995` and `min_norm_gt_1e_6`.
It failed `p_value_lt_0_05` ($0.1259 \ge 0.05$). At 2,500 steps, `gte` also
missed this threshold ($p = 0.3454$). The [full seven-arm gate](muat/sft_gate.py)
requires both $p < 0.05$ and `matched_nll < min(origin, constant, shuffled)`
alongside the margin and diversity checks.

`resume-sft` recorded `status = "early_dev_stop_necessary_condition_failed"`,
`completed_seven_arm_comparison = false` and `benchmarks_opened = false`.
**Neither control completed training or was evaluated**
(`unevaluated_controls = ["shuffled", "constant"]`). The original worker
timed out without saving either control. The continuation stopped before
training either control. Their performance
remains unknown. A longer training budget with both controls would help
separate the explanations above. **Zero downstream benchmark items were
opened or scored in 0.2.0**, including OpenBookQA.

#### Adapted SFT protocol

This study used one description for each of 402 training tasks across 145
SNI families disjoint from development. Each medium trained for 2,500 steps,
shorter than Sakana's upstream SFT schedules. Linear warmup occupied 20%
of training, matching the [vendored default](src/hyper_llm_modulator/configs.py).
[Table 11 of the paper](https://arxiv.org/pdf/2506.06105) specifies 10%.
Each hypernetwork had 55,424,000 trainable parameters and generated rank-8
`q_proj` and `v_proj` adapters for all 32 layers of the frozen
`Mistral-7B-Instruct-v0.2`. Training and development used PEFT rsLoRA scaling
of `16 / sqrt(8)`. Sakana's `vllm==0.5.4` downstream path would apply `16 / 8`
only after a gate pass.

#### Training and read-only continuation

1. **Training** ran as `t2l_sft_clean_b7de1c44` (`ap-HDTqWhofKrmHqJ0JkYFOdt`)
   at `b7de1c440a8b9ef3ed837bda3f4fe219f7c630e8` on 1 × A100-80GB.
   The run atomically saved `dataset_revisions.json` at 04:56:38Z, wrote all
   three linear projectors at 05:04:08Z and atomically saved the four
   `hypermod.pt` files below (262,607,546 bytes each). The 10,800 s worker
   timeout at 07:56:22Z left no control checkpoints. Benchmarks stayed closed.
2. **Continuation** ran as `t2l_sft_resume_07eab10a` (`ap-V8ITBsIe6C0gLJUZzcEKjw`)
   at `07eab10a1cef1aea68be5004c6f52c8248b6b3cb` for 800.658 s on
   1 × A100-80GB. With the source read-only, it verified identical dataset
   revisions and reproduced all three projectors exactly
   (`recomputed_max_abs_diff = 0.0` each). It checked `heads.*` ordering against
   `hypermod.module_to_int` and loaded tensors strictly.
   The probe audit counted 3,440 passes. The run scored `origin` and each
   restored medium once across all 28 tasks and saved
   `sft_resumed_prebranch_dev.json` before checking the decision arm.

<details>
<summary>Checkpoint times and SHA-256 digests</summary>

| Medium | Saved (UTC) | `hypermod.pt` SHA-256 |
|---|---|---|
| `gte` | 05:45:32Z | `286817999548ee2bd9cd38ac33e93ae7cde83a0b0cc40b7d65f6305ce8c9b9b4` |
| `muat_probes_concat` | 06:28:22Z | `962c740d37c28251302b8f8e17509a650ffc9f1042efdb0f0c5ac7ba826420ac` |
| `muat_probes` | 07:11:12Z | `c4b47b3fc146f2ac77ade6708795aeecefe67480dfa07956d8759800ea671b78` |
| `passive_backbone_concat` | 07:54:01Z | `19b28e3c43151a1991714903306879343884429488aae8687aa394d0f2ccace8` |

| Medium | `projector.pt` SHA-256 |
|---|---|
| `muat_probes_concat` | `d9dc590987758e49449d213e560ca352914c6375c8dda33d7d00fa0c481bbd26` |
| `muat_probes` | `44b6ca7efa33aab35b815532bfdd944ac040d2a9734fe298c2065eb1aceffb43` |
| `passive_backbone_concat` | `5c3ef8bc534537dfb81ce25eb8891cd88490b7e9d58f0858ccccd0023a4e0b52` |

Continuation outputs are on Modal volume `muat-text-to-lora-runs` under
`/vol/runs/t2l_sft_resume_07eab10a/sft/`.

| File | Bytes | SHA-256 |
|---|---:|---|
| `dataset_revisions.json` | 44,528 | `9867e1e43c60938148e77735fdd658b326e56976792061a708979a84c365d146` |
| `sft_resumed_prebranch_dev.json` | 202,015 | `a60824ff638e5c6b90364d01d54f160af02d86db2902f8f1f1c70a7f1d9784dd` |
| `sft_dev_gate_receipts.json` | 202,592 | `3b002c7ee955313fff28a838b8a982dfafd7cd3209ec2c89ecb8ec33582cd0a7` |
| `train_sft_summary.json` | 202,794 | `41e2be90ad7a61ea0be8dc3b56644bbed7ec5c278c8c4f29c1e8b55032d0f2ac` |

</details>

### Behavioral probes in functional SFT (0.3.0)

**The sole predeclared decision arm, `muat_probes`, failed the family
assignment test** ($p = 0.243876$, required $p < 0.05$). This incomplete
five-arm development comparison covers four trained hypernetworks and the
adapter-disabled base, `origin`. We reused the 0.2.0 development set of 28 tasks
in 18 families unseen during training. These results therefore provide
no independent confirmation.

Modal preempted `passive_backbone` and `constant`. Their last saved steps
were **2,000 / 4,000** and **2,500 / 4,000**, respectively. Both remain
unevaluated. Neither missing result could change the decision arm's
assignment test. The study ended without recovering those runs or
finalizing the seven-arm comparison. Benchmarks stayed closed
(`benchmarks_opened = false`). Zero downstream items were scored in 0.3.0.

#### Adapted SFT recipe

Each hypernetwork had 55,424,000 trainable parameters and a budget of
4,000 steps. At each step, hierarchical sampling drew 8 distinct families
uniformly from 145 training families, then 1 task per family from the
402 training tasks, followed by a description and answer example per task.
Training used `n_descs = 4`, `lr = 1e-4`, `weight_decay = 1e-3`,
`warmup_frac = 0.10` and `equally_weight_sample = True`. With
`use_rslora = False`, training, PEFT and vLLM share the scale
`alpha / r = 16 / 8 = 2.0`.

The released checkpoint's [args.yaml](https://huggingface.co/SakanaAI/text-to-lora/blob/6e571eda2188b216f027263cd28c99c0fdcf2fa3/trained_t2l/mistral_7b_t2l/args.yaml)
specifies `batch_size = 4`, `n_descs_per_ds = 128`, `lr = 2.5e-5`,
`weight_decay = 0.01` and `warmup_frac = 0.2`. Its
[adapter configuration](https://huggingface.co/SakanaAI/text-to-lora/blob/6e571eda2188b216f027263cd28c99c0fdcf2fa3/trained_t2l/mistral_7b_t2l/adapter_config.json)
sets `use_rslora = True`.

Only `descriptions_only` ran. In the optional `support_examples` regime,
[`sft_data.partition`](muat/sft_data.py) reserves the first eligible row
for support. This changes which items remain for scoring, so the two
regimes would not give an item-paired one-shot comparison.

The shared bank used matched backbone input schedules (`matched = true`),
each with 13,088 sequences and 610,448 unpadded tokens in identical ordered
sequence lengths (832 batched backbone calls per schedule at `batch_pairs = 8`).
The training-only projectors for
`muat_probes`, `muat_probes_lastlayer` and `passive_backbone` each retained
rank 1,024. The last-layer ablation drops both intermediate taps (−16 and
−8) and the 64-feature predictive distribution-shift summary per suffix.
Its result cannot isolate the contribution of either change.

#### Does the adapter distinguish its assigned family?

Averaging the 28 × 28 task NLL matrix within families on both axes gives
an 18 × 18 matrix. Matched NLL averages its diagonal. Off-family NLL
averages all other cells. The margin is off-family minus matched NLL,
computed before rounding. Hits count random family bijections with mean
NLL at least as low as the diagonal over 10,000 draws (seed 42, fixed
points allowed). The one-sided assignment test measures specificity
against random pairings. It does not test superiority over another arm.

| Arm | Matched NLL | Off-family NLL | Margin | Hits | One-sided $p$ | Mean cosine | Min norm | Mean training loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `muat_probes` | 1.158930 | 1.181207 | +0.022277 | 2,438 | 0.243876 | 0.910347 | 21.573221 | 2.141786 |
| `gte` | 1.102040 | 1.152887 | +0.050847 | 58 | 0.005899 | 0.887532 | 19.542087 | 2.122067 |
| `muat_probes_lastlayer` | 1.169151 | 1.158262 | -0.010889 | 6,590 | 0.659034 | 0.919121 | 19.598351 | 2.139898 |
| `shuffled` | 1.172125 | 1.129096 | -0.043030 | 9,876 | 0.987601 | 0.883507 | 19.975797 | 2.121953 |
| `origin` | 11.485731 | 11.485731 | 0.000000 | 10,000 | 1.000000 | — | — | — |

For `muat_probes`, the positive margin still gave
$p = (2{,}438 + 1) / 10{,}001 = 0.243876$. The text encoder `gte` passed
**only the assignment-specificity component** with 58 hits in 10,000 draws
($p = (58 + 1) / 10{,}001 = 0.005899$). It was a reference arm and could
not replace the predeclared decision arm.

**All 18 families are primary.** On matched NLL, `muat_probes` and `gte`
each won 9 / 18 families. The mean difference (MUAT − GTE) was **+0.056890**
(1.158930 versus 1.102040), favoring GTE. As a leave-one-family sensitivity
check, omitting `detoxifying_lms` (difference +1.145330) changes the mean
to −0.007136 over the remaining 17 families.

#### Training-bank retrieval and spectrum

A read-only CPU diagnostic examined the retained top 1,024 coordinates
of 1,608 descriptions from 402 training tasks in 145 families. Of these,
74 families contained multiple tasks. The packed file included development
data (`packed_file_contains_dev_bytes = true`), but the diagnostic read
only training keys (`accessed_dev_keys_count = 0`). The initial PCA basis
used all 1,608 training rows. Each fold excluded the query family when
fitting the task-centroid basis and ridge map. These are training-bank
measurements, with no independent test of unseen-family generalization.

For `muat_probes`, a ridge coefficient of 0.001 gives a global bound of
$\sqrt{1001}$ (31.64×) on the ratio of the largest whitening weight to
the smallest. The ratio over retained axes was 22.65×. The first-to-last
RMS ratio of the unwhitened principal scores was 32.43×. Before whitening,
the first 16, first 64 and last 512 coordinates held 46.24%, 67.95% and 6.51% of the
energy, respectively. In the saved whitened representation (`current`),
the corresponding shares were 2.17%, 8.56% and 41.07%.

Leave-one-description-out (LODO) retrieval compares each query with the
mean of the other three description positions for every task. The LODO
cosine margin compares the correct task with the average over other
families. The half-split margin compares matched and mismatched family
centroids built from disjoint description halves. Top-1 accuracy weights
families equally across all 402 candidates or restricts candidates to the
query family for the 74 multi-task families. Between-family energy is the
fraction of centered squared variation attributable to family means.

| Bank | Transform | Between-family energy | LODO margin | Half-split margin | 402-way top-1 | Within-family top-1 |
|---|---|---:|---:|---:|---:|---:|
| `gte` | Reference | 37.80% | 0.2224 | 0.2160 | 70.36% | 84.52% |
| `passive_backbone` | `current` | 12.64% | 0.1465 | 0.2031 | 63.70% | 78.28% |
| `muat_probes` | `current` | 12.62% | 0.1737 | 0.2314 | 70.97% | 82.36% |
| `muat_probes` | `sphere_only` | 13.14% | 0.1771 | 0.2410 | 70.73% | 81.47% |
| `muat_probes` | `unwhitened_sphere` | 31.78% | 0.4387 | 0.5638 | 43.14% | 71.44% |
| `muat_probes` | `centroid_unwhitened_sphere` | 38.51% | 0.4877 | 0.6067 | 37.88% | 67.47% |

Normalizing row lengths alone (`sphere_only`) changed retrieval little.
Undoing whitening before normalization increased both family margins,
yet 402-way retrieval fell from 70.97% to 43.14%. Projecting onto the
task-centroid span before normalization reduced it further to 37.88%.
Within-family retrieval also fell. Stronger family separation came at
the expense of task identification, so the prespecified consistency
check failed and no follow-up SFT run was launched. These measurements
cannot establish that whitening caused the SFT outcome.

#### Checkpoint restart and replay

Both container images already set `PYTHONHASHSEED=0`. On restart, workers
`ap-RD8cUiQsEuFl2O9S4Qnc9o` and `ap-nlVOnv82Sh1ama2st4IvyQ` raised
`Incompatible SFT step checkpoint.` The error combined several checks.
Neither worker logged the restarted container's fresh `module_to_int`
mapping, so the historical cause remains uncertain.

Offline CPU replay checked all six `step_ckpt.pt` files. Each passed
`identity_matches`, `step_in_range`, `losses_len_matches`,
`norms_len_matches`, `saved_order_matches_heads` and
`checkpoint_py_rng_matches_replay`. Only `module_order_matches` failed in
replay. All six records showed the same reversal between
`saved_module_order = {"q_proj": 0, "v_proj": 1}` and
`fresh_module_to_int = {"q_proj": 1, "v_proj": 0}`.

Revision `e4ee4f32` makes [`StepCheckpoint`](muat/sft_steps.py) identify
each failed predicate. The [training code](muat/sft_training.py) now
reads and binds the saved `module_order` before constructing the
hypernetwork and optimizer, preserving head and parameter order before
restoring weights and optimizer state. The interrupted runs were not
resumed with this change.

#### Execution records and SHA-256 digests (0.3.0)

Bank preparation and training used
`0f4de41b8a0df68bf262da0657a7cc8585304b79` under
`/vol/runs/t2l_sft_v03_desc_0f4de41/sft/`. The read-only diagnostic used
`e4ee4f321e1129d781ba3e745f1c1d283d60beee`.

| Modal application | Work |
|---|---|
| `ap-R98qmu2fRW8MGmPuAboINh` | Shared bank and `origin` |
| `ap-Z8wSNnvJeJgPlemVB5oi0J` | `gte`, `muat_probes` |
| `ap-RD8cUiQsEuFl2O9S4Qnc9o` | `muat_probes_lastlayer`, `passive_backbone` |
| `ap-nlVOnv82Sh1ama2st4IvyQ` | `shuffled`, `constant` |
| `ap-7Cs3JjDdL9RYDtDQ1UNvY3` | Training-bank diagnostic and checkpoint replay |

<details>
<summary>Bank, diagnostic and trained-arm digests</summary>

The bank identifier hashes the manifest serialized with
`json.dumps(manifest, sort_keys=True)`. The file digest covers the stored
bytes. All six checkpoint replays shared the same sampling schedule.

| Record | SHA-256 |
|---|---|
| Canonical manifest (`bank_sha256`) | `f5f2f0c773716b9056771d09129d4990f5f403004528cb801c13b81b7ded1092` |
| `bank/conditioning_manifest.json` | `de821b3eb7e8607a78002fc2d626a9ee0712423d5b3003eefab2403355f8b68a` |
| `bank/dataset_revisions.json` | `9867e1e43c60938148e77735fdd658b326e56976792061a708979a84c365d146` |
| `bank/origin_dev.json` | `2e971677bb2bb484db07ddd544d58bd9d850a613c545ff950df766dea7310c6b` |
| Diagnostic stdout JSON (without trailing newline) | `6fdd082e94acf1f77ff0fb4ab2103e27c68ce5c2ce82ac28539d478d892da02e` |
| Normalized JSON (with trailing newline) | `b10e49c15d98c03c260a5a513d019d88ecc69a60b98292d436ee92a84c016b8f` |
| `sampling_schedule_sha256` | `4c3461c2e136821a3fe58fe143d439d977e6f23176bb9acea71d4eedd6fcb257` |

Each completed arm's `arms/<arm>/dev_eval.json` records the SHA-256 of
its corresponding `hypermod.pt` in `hypermod_sha256`.

| Arm | `dev_eval.json` SHA-256 | `hypermod.pt` SHA-256 |
|---|---|---|
| `muat_probes` | `b2bbaf27cd8c4f726fdf5629454ad85f2be1bdce34236b66b4ad66ae2575e0ea` | `37e5de53bb3a3e56a41c651ab2388788770da3c31e48c390339b39a68c6a73ae` |
| `gte` | `c84344fa5bc48013eaa1797347f35cd61ccf6540f49c4d627a0f29c68b04f2fb` | `019ea007ea42e6257fe9a87a8361037a4656bc7c17de09dd933ce1f18e23c398` |
| `muat_probes_lastlayer` | `ddb949beecb6fff53fca8824dd52b1515efe977c1b5dcc45f9a68109b07e9f12` | `0b2693569218395a09370e68273e8caeafe6cfe1782418a91cf27454e7f887e5` |
| `shuffled` | `1c6c98af7bfcba238325afb18454b05db27e396b31207baa48bb12555418f599` | `b18e56e353505a72263716fae0c8e3b3d2a62552ca92b9e0b983020f037cb182` |

</details>

## Usage

Run the commands below from the repository root with an authenticated Modal
CLI. GPU jobs expect a Modal secret named `zeno-hf-token` with Hugging Face
access to the requested models. The runner builds its own
[environments](muat/runner_images.py). Outputs go to `runs/<run_id>/` on the
`muat-text-to-lora-runs` volume. The `cache/` directory holds adapters,
embeddings and streamed rows. When using a shared registry, set `--study-id`
or `MUAT_STUDY_ID` if your registered study differs from `text_to_lora`.

- `eval-published` defaults to Python 3.11, `vllm==0.5.4`,
  `transformers==4.46.2` and `peft==0.15.2`. Use `--eval-limit 0` for full
  splits. The `hf_peft` port retains the upstream prompts and graders and
  supports subsampling with `--eval-limit N`.
- `train-recon` uses the vendored `HyperModulator` and `recon_trainer`
  with fixed 1024-dimensional inputs. Frozen projections add no trainable
  parameters. The available losses are `factor_l1`, `effective_update_identity`
  and `effective_update_fit_cov`. The published split is for replication only.
  `--eval-benchmarks` requires `--medium all`. If the gate opens, the runner
  scores every medium and the adapter-disabled base. If supplied,
  `--official-repro-receipt` gives the volume-relative path for the released
  checkpoint column in the [comparison report](muat/recon_report.py).
- `train-sft` defaults to the [0.3.0 functional protocol](SFT.md) with
  six conditioning media, four training descriptions per task, 4,000 steps
  and resumable independent workers. Development uses the first description.
  Use `--sft-version 0.2.0` for the original 2,500-step comparison.
- `train-generalist` uses the [source registry](splits/multi_domain_sources.json)
  and [prior exposure index](splits/exposed_eval_index.json). It reserves
  prompts disjoint from fit, dev and probes, seals labels during selection
  and records openings in a ledger. A new training run can open its panel
  after freezing one candidate even when diagnostic Gate 0 fails.

```bash
# Inspect every changed line of upstream code
cat experiments/text_to_lora/muat.patch

# CPU preflight runs Ruff (E9,F,I,B,UP,SIM), full pytest with
# -W error::RuntimeWarning and MUAT_REQUIRE_FULL_STACK=1, runner AST check
modal run experiments/text_to_lora/muat/modal_runner.py --mode preflight

# Official released-checkpoint reproduction (vllm==0.5.4, full splits)
modal run experiments/text_to_lora/muat/modal_runner.py \
  --mode eval-published --run-id released_oqa --approve-7b --benchmarks openbookqa
modal run experiments/text_to_lora/muat/modal_runner.py \
  --mode eval-published --run-id released_mistral7b --approve-7b --benchmarks all

# HF/PEFT port of the same evaluation (labelled as a port)
modal run experiments/text_to_lora/muat/modal_runner.py \
  --mode eval-published --run-id released_port --approve-7b --backend hf_peft

# Published split with factor L1 and family-disjoint split with fit covariance
modal run experiments/text_to_lora/muat/modal_runner.py \
  --mode train-recon --medium gte --loss factor_l1 \
  --regime descriptions_only --split-mode published --run-id recon_gte --approve-7b

modal run experiments/text_to_lora/muat/modal_runner.py \
  --mode train-recon --medium muat_probes --loss effective_update_fit_cov \
  --regime descriptions_only --split-mode clean_family_disjoint \
  --run-id recon_muat_fitcov --approve-7b

# Matched roster with the prespecified benchmark gate
modal run experiments/text_to_lora/muat/modal_runner.py \
  --mode train-recon --medium all --loss factor_l1 \
  --split-mode clean_family_disjoint --run-id recon_roster --eval-benchmarks \
  --official-repro-receipt runs/released_mistral7b/eval_published/eval_published_summary.json \
  --approve-7b

# Functional SFT on unseen families
modal run experiments/text_to_lora/muat/modal_runner.py \
  --mode train-sft --run-id functional_sft --approve-7b \
  --sft-version 0.2.0 --sft-steps 2500 --stop-before-benchmarks

# Adapted Qwen2.5-1.5B multi-domain generalist
modal run experiments/text_to_lora/muat/modal_runner.py \
  --mode train-generalist --run-id qwen1p5b_generalist --n-packs 8 --lcb-items 40
```

### Checking the opened Qwen panel

Replay requires the original artifacts and cached family rows. These are
external to this repository. For the CPU check, mount the volume read-only at
`/vol`, use writable scratch for the Hugging Face cache and run the following
from `experiments/text_to_lora/` in the experiment environment. Probe data,
benchmark quarantine texts and LiveCodeBench may require network access.

```python
from muat.generalist_replay import verify_generalist_resume_rehydration

print(verify_generalist_resume_rehydration())
```

The check reconstructs per-item bindings from cached rows and pinned scoring
rules. The original receipt contains aggregate scorer counts. The command
below attempts the subsequent GPU replay with a fresh output ID. It stops
on any frozen tensor mismatch. The recorded attempt failed that check.
If verification succeeds, raw generations go to
`runs/<run_id>/generalist/arm_generations/` before grading.

```bash
modal run --detach experiments/text_to_lora/muat/modal_runner.py \
  --mode resume-generalist --source-run-id qwen15b_generalist_10b67a8f \
  --run-id qwen15b_generalist_completion
```

## Functional SFT protocol (0.2.0)

The clean split contains 402 training tasks from 145 families and 28 dev
tasks from 18 unseen families. The loader reuses dataset revisions in the
source registry and resolves missing dataset commits on first use. It saves
the resulting lock in the volume cache and each run’s `dataset_revisions.json`.
Each task contributes up to 128 distinct training examples or four validation
examples from the first 256 distinct usable rows. `--regime support_examples`
reserves one additional example per task. The split excludes normalized
problem stems and 13-grams shared across support, training and evaluation.
Chat sequences retain up to 512 tokens, reserving space for the response.

`muat_probes_concat` concatenates four normalized final-layer contrasts.
`muat_probes` averages the same four vectors. `passive_backbone_concat` uses
the same sequence lengths and forward counts. All three projections fit
training tasks only. The remaining inputs are GTE, a fixed derangement
within each split and the training mean. The base model runs without adapters.

The [gate](muat/sft_gate.py) averages the 28 × 28 answer NLL matrix over
both family axes. Matched NLL must beat the base, constant and shuffled
controls. The specificity margin must be positive with one-sided p < 0.05
over 10,000 full family permutations. Every effective update norm must exceed
1e-6 and mean pairwise cosine must be below 0.995. Nonfinite losses or
unequal trainable counts invalidate the run.

The runner saves `hypermods/<medium>/hypermod.pt`, frozen projectors,
`sft_dev_gate_receipts.json` and `train_sft_summary.json` under
`runs/<run_id>/sft/`. To request full vLLM scoring, replace
`--stop-before-benchmarks` with `--eval-benchmarks` and supply
`--official-repro-receipt` as a volume-relative path to an exact upstream
evaluation summary. The selected `--gate-medium` defaults to
`muat_probes_concat` and must pass before benchmark scoring begins.

### Continue an interrupted functional SFT run

Use `resume-sft` when the four experimental hypernetworks and three projectors
are complete and neither synthetic control has a checkpoint. Supply a fresh
output ID. The source directory stays read-only. The runner compares dataset
revisions, refits each projector and checks that every tensor differs by at
most 1e-6 before using the saved projection. A missing artifact, invalid
tensor, head-order mismatch or nonfinite score invalidates the run.

```bash
modal run experiments/text_to_lora/muat/modal_runner.py \
  --mode resume-sft --source-run-id t2l_sft_clean_b7de1c44 \
  --run-id t2l_sft_continued --approve-7b --stop-before-benchmarks
```

The runner scores the base and four restored media once, then commits
`sft_resumed_prebranch_dev.json` with the task and family losses, diversity
statistics and checkpoint digests. Only `muat_probes_concat` can authorize
evaluation. It must beat the base on matched NLL and clear the margin,
permutation and diversity thresholds above. A tie fails. If any check fails,
the summary records `early_dev_stop_necessary_condition_failed` and lists
both controls as unevaluated.

Otherwise, the runner trains `shuffled` and `constant` from scratch for
2,500 steps each with seed 42 and reuses the five saved score matrices in
the full gate. To allow OpenBookQA after a pass, replace
`--stop-before-benchmarks` with `--eval-benchmarks --benchmarks openbookqa`
and supply the exact upstream receipt described above. All new artifacts
go under `runs/<run_id>/sft/` on the volume.
