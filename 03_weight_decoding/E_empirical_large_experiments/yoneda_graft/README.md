# Yoneda.graft

Can a single modality-agnostic spectral operator trained solely on paired
text and vision activation matrices (`240` episodes across five text/LLM
and three supervised/multimodal vision sources, excluding all audio models
and `facebook/dinov2-base`) align unseen audio encoders
(`openai/whisper-small`, character-CTC fine-tuned
`facebook/wav2vec2-base-960h`, and AudioSet fine-tuned
`MIT/ast-finetuned-audioset-10-10-0.4593`) and self-supervised vision
(`facebook/dinov2-base`) into a frozen `Qwen/Qwen2.5-3B-Instruct` target
space?

**Empirical summary.** On fresh held-out recordings and images evaluated
after 128-anchor paired calibration:

- **Latent target-label retrieval (`R@1`, `R@5`) transfers to held-out
  encoders on calibration-represented concepts after 128-anchor paired
  calibration.** Audio was absent from meta-training and calibrated on 128
  paired anchors; vision was represented in meta-training while
  `facebook/dinov2-base` was a held-out self-supervised encoder. On held-out
  Speech Commands (`n = 200`), `Yoneda-SpectralGraft` reaches overall
  `R@1 = 0.7850` (`157 / 200`, `R@5 = 0.9200`) for `openai/whisper-small`
  versus `0.1400` permuted, `0.1000` random/mean controls, and `0.7350`
  rank-revealing Procrustes (`0.7850` ridge), and `R@1 = 0.2050` versus
  `0.1450` ridge (`0.0900–0.1000` controls) for
  `MIT/ast-finetuned-audioset-10-10-0.4593`. Descriptively by calibration
  exposure against the same ten candidates, all `157` `Whisper-small` latent
  `R@1` hits come from the eight calibration-present words (`157 / 160 =
  0.9813` vs `0 / 40 = 0.0000` on calibration-absent `left`/`off`; ridge
  likewise scores `157 / 160` and `0 / 40`, `wav2vec2` `111 / 160` and
  `0 / 40`, `AST` `41 / 160` and `0 / 40`). On held-out CIFAR-100
  20-superclass images (`n = 200`), `facebook/dinov2-base` reaches
  descriptive `R@1 = 0.1450` (`R@5 = 0.4000`) versus `0.1550` ridge,
  `0.1600` `NonEquivariant-SVD-MLP`, `0.0900` Procrustes, and
  `0.0500–0.0700` controls.
- **Frozen-LLM soft-prefix forced-choice decoding lifts `DINOv2` vision
  above prompt-only/mean-prefix controls (`0.1600` vs `0.0500`), while
  collapsing to a constant label per spoken task.** The 1,200-step
  WikiText-only soft-prefix inverter gives `facebook/dinov2-base`
  20-way CIFAR-100 teacher-forced label accuracy `0.1600` (`32 / 200`,
  comprising `31` unique correct maxima plus one credited top-score tie on
  row `18` `fish`/`insects`) versus `0.1550` (`31 / 200`) for both ridge and
  `NonEquivariant-SVD-MLP`, `0.1050` Procrustes, `0.0750` permuted, and
  `0.0500` (`10 / 200`) mean-latent and prompt-only controls; these descriptive
  `DINOv2` scores establish lift over the `10 / 200` controls without showing
  that equivariance outperforms linear ridge or the coordinate MLP. On spoken
  tasks, `Yoneda-SpectralGraft`'s forced-choice argmax was constant across
  all three audio encoders (`"balance"` on MINDS-14 -> `0.0714`; `"no"` on
  Speech Commands -> `0.1000` overall, `0.1250` across 160 seen-word clips
  and `0.0000` across 40 `left`/`off` clips), separating latent representation
  alignment from text-only soft-prefix inversion.
- **Across the 4-Tier Geometry Ladder (`k = 96` paired training anchors,
  4-fold cross-validation), closed-form `AnchorBridge-Ridge` leads on
  low-residual same-modality LLM pairs, whereas `Yoneda-SpectralGraft`
  leads on `R@1` across all five cross-paradigm and cross-modal pairs.**
  Ridge achieves higher `R@1` on Tier 1 `Qwen2.5-3B -> Qwen2.5-3B-Instruct`
  (`0.9922` vs `0.9453`) and Tier 2 `Llama-3.2-3B-Instruct ->
  Qwen2.5-3B-Instruct` (`0.8828` vs `0.8203`). `Yoneda-SpectralGraft`
  achieves higher `R@1` on Tier 2 `ViT -> DINOv2` (`0.5312` vs `0.4531`),
  Tier 3 `SigLIP -> Qwen` (`0.3672` vs `0.3203`) and `Whisper -> Qwen`
  (`0.3867` vs `0.3789`), and Tier 4 `DINOv2 -> Qwen` (`0.4297` vs
  `0.4141`) and `wav2vec2 -> Qwen` (`0.2461` vs `0.2188`).

The [bundled viewer summary](../../../spaces/modality_transplant/yoneda_graft_summary.json)
supplies the measured figures, spectra and qualitative examples for the
[staged local explorer](../../../spaces/modality_transplant/).

## Stratified global-bijection pilot (`micro-gate`)

Before meta-training, the initial ridge-shaped spectral kernel was tested
on `openai/whisper-small -> Qwen/Qwen2.5-3B-Instruct` across the 128
paired `(audio, transcript)` support anchors (`4` folds of `32` held-out
anchors: `16` MINDS-14 banking utterances and `16` Speech Commands words
per fold). All 128 Whisper valid frame masks satisfied `0 < frames < 1500`
and orthogonal basis equivariance error was `6.55e-13` (`< 1e-6`).

Permutations (`999` draws plus identity = `1,000`, seed `20260414`)
sampled one global 128-row bijection stratified within the eight
`fold × corpus` blocks, reusing the same transcript reassignment across
every training fold and reassigned test query column. Draw `1` is the
direct-refit shuffled comparator in the pilot and supplies the same
reassignment pattern to the downstream `Permuted-Anchor-Control` arm with
its full-128 fitted operator.

| Subset | Observed cosine | Draw-1 cosine | Cosine hits / 1000 | Cosine p | Observed R@1 | Draw-1 R@1 | R@1 hits / 1000 | R@1 p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Overall (`128` anchors) | 0.9064 | 0.8536 | 1 | 0.0010 | 0.3789 | 0.0391 | 1 | 0.0010 |
| `PolyAI/minds14` (`64` anchors; 16 queries per corpus per fold, 32 candidates pooled across both corpora) | 0.8863 | 0.8621 | 1 | 0.0010 | 0.2656 | 0.0156 | 1 | 0.0010 |
| `speech_commands` (`64` anchors; 16 queries per corpus per fold, 32 candidates pooled across both corpora) | 0.9265 | 0.8452 | 1 | 0.0010 | 0.4922 | 0.0625 | 1 | 0.0010 |

## Downstream transfer on fresh recordings and images

Downstream evaluation holds out fresh test recordings (`140` MINDS-14
banking clips across 14 intents, `200` official test-list Speech Commands
clips across 10 words) and `200` official test-split CIFAR-100 images
across 20 superclasses, evaluated **after** 128-anchor paired calibration
(`128` Whisper support activations reused from `micro-gate`).

- `facebook/wav2vec2-base-960h` (character-CTC ASR fine-tuned) and
  `MIT/ast-finetuned-audioset-10-10-0.4593` (AudioSet fine-tuned) are
  fine-tuned audio encoders; none of the three audio encoders or
  self-supervised `facebook/dinov2-base` appeared in the eight
  `meta_sources` used to fit `Yoneda-SpectralGraft` and
  `NonEquivariant-SVD-MLP`.
- `Mean-Latent-Prefix-Control` feeds the mean target representation
  through the 8-token soft-prefix inverter (`37,771,264` parameters,
  trained for `1,200` steps on `4,000` deduplicated `Salesforce/wikitext`
  sentences with frozen `Qwen/Qwen2.5-3B-Instruct`).
- `Prompt-Only-Frozen-LLM` prepends zero soft tokens (`R@1` and `R@5` are
  omitted because no grafted latent representation exists).

| Source encoder | Task (`n`) | Arm | Forced-choice acc | Latent R@1 | Latent R@5 |
| --- | --- | --- | ---: | ---: | ---: |
| `openai/whisper-small` | `PolyAI/minds14` (`140`) | `Yoneda-SpectralGraft` | 0.0714 | 0.1429 | 0.3929 |
| `openai/whisper-small` | `PolyAI/minds14` (`140`) | `AnchorBridge-Ridge` | 0.0714 | 0.1357 | 0.4143 |
| `openai/whisper-small` | `PolyAI/minds14` (`140`) | `AnchorBridge-Procrustes` | 0.0714 | 0.1429 | 0.4214 |
| `openai/whisper-small` | `PolyAI/minds14` (`140`) | `NonEquivariant-SVD-MLP` | 0.0714 | 0.1357 | 0.4000 |
| `openai/whisper-small` | `PolyAI/minds14` (`140`) | `Permuted-Anchor-Control` | 0.0714 | 0.0571 | 0.3714 |
| `openai/whisper-small` | `PolyAI/minds14` (`140`) | `Random-Orthogonal-Control` | 0.0714 | 0.0714 | 0.3571 |
| `openai/whisper-small` | `PolyAI/minds14` (`140`) | `Mean-Latent-Prefix-Control` | 0.0714 | 0.0714 | 0.3571 |
| `openai/whisper-small` | `PolyAI/minds14` (`140`) | `Prompt-Only-Frozen-LLM` | 0.0714 | — | — |
| `openai/whisper-small` | `speech_commands` (`200`) | `Yoneda-SpectralGraft` | 0.1000 | 0.7850 | 0.9200 |
| `openai/whisper-small` | `speech_commands` (`200`) | `AnchorBridge-Ridge` | 0.1000 | 0.7850 | 0.9250 |
| `openai/whisper-small` | `speech_commands` (`200`) | `AnchorBridge-Procrustes` | 0.1000 | 0.7350 | 0.8900 |
| `openai/whisper-small` | `speech_commands` (`200`) | `NonEquivariant-SVD-MLP` | 0.1000 | 0.7850 | 0.9350 |
| `openai/whisper-small` | `speech_commands` (`200`) | `Permuted-Anchor-Control` | 0.1000 | 0.1400 | 0.6200 |
| `openai/whisper-small` | `speech_commands` (`200`) | `Random-Orthogonal-Control` | 0.1000 | 0.1000 | 0.4850 |
| `openai/whisper-small` | `speech_commands` (`200`) | `Mean-Latent-Prefix-Control` | 0.1000 | 0.1000 | 0.5000 |
| `openai/whisper-small` | `speech_commands` (`200`) | `Prompt-Only-Frozen-LLM` | 0.1000 | — | — |
| `facebook/wav2vec2-base-960h` | `PolyAI/minds14` (`140`) | `Yoneda-SpectralGraft` | 0.0714 | 0.1643 | 0.4000 |
| `facebook/wav2vec2-base-960h` | `PolyAI/minds14` (`140`) | `AnchorBridge-Ridge` | 0.0786 | 0.1714 | 0.3857 |
| `facebook/wav2vec2-base-960h` | `PolyAI/minds14` (`140`) | `AnchorBridge-Procrustes` | 0.0714 | 0.1786 | 0.4286 |
| `facebook/wav2vec2-base-960h` | `PolyAI/minds14` (`140`) | `NonEquivariant-SVD-MLP` | 0.0714 | 0.1643 | 0.4000 |
| `facebook/wav2vec2-base-960h` | `PolyAI/minds14` (`140`) | `Permuted-Anchor-Control` | 0.0714 | 0.0929 | 0.3929 |
| `facebook/wav2vec2-base-960h` | `PolyAI/minds14` (`140`) | `Random-Orthogonal-Control` | 0.0714 | 0.0714 | 0.3214 |
| `facebook/wav2vec2-base-960h` | `PolyAI/minds14` (`140`) | `Mean-Latent-Prefix-Control` | 0.0714 | 0.0714 | 0.3571 |
| `facebook/wav2vec2-base-960h` | `PolyAI/minds14` (`140`) | `Prompt-Only-Frozen-LLM` | 0.0714 | — | — |
| `facebook/wav2vec2-base-960h` | `speech_commands` (`200`) | `Yoneda-SpectralGraft` | 0.1000 | 0.5550 | 0.8200 |
| `facebook/wav2vec2-base-960h` | `speech_commands` (`200`) | `AnchorBridge-Ridge` | 0.1000 | 0.4500 | 0.7950 |
| `facebook/wav2vec2-base-960h` | `speech_commands` (`200`) | `AnchorBridge-Procrustes` | 0.1000 | 0.4500 | 0.7900 |
| `facebook/wav2vec2-base-960h` | `speech_commands` (`200`) | `NonEquivariant-SVD-MLP` | 0.1000 | 0.5600 | 0.8200 |
| `facebook/wav2vec2-base-960h` | `speech_commands` (`200`) | `Permuted-Anchor-Control` | 0.1000 | 0.0650 | 0.4100 |
| `facebook/wav2vec2-base-960h` | `speech_commands` (`200`) | `Random-Orthogonal-Control` | 0.1000 | 0.1000 | 0.5000 |
| `facebook/wav2vec2-base-960h` | `speech_commands` (`200`) | `Mean-Latent-Prefix-Control` | 0.1000 | 0.1000 | 0.5000 |
| `facebook/wav2vec2-base-960h` | `speech_commands` (`200`) | `Prompt-Only-Frozen-LLM` | 0.1000 | — | — |
| `MIT/ast-finetuned-audioset-10-10-0.4593` | `PolyAI/minds14` (`140`) | `Yoneda-SpectralGraft` | 0.0714 | 0.0643 | 0.3500 |
| `MIT/ast-finetuned-audioset-10-10-0.4593` | `PolyAI/minds14` (`140`) | `AnchorBridge-Ridge` | 0.0714 | 0.0786 | 0.3643 |
| `MIT/ast-finetuned-audioset-10-10-0.4593` | `PolyAI/minds14` (`140`) | `AnchorBridge-Procrustes` | 0.0571 | 0.0929 | 0.3786 |
| `MIT/ast-finetuned-audioset-10-10-0.4593` | `PolyAI/minds14` (`140`) | `NonEquivariant-SVD-MLP` | 0.0714 | 0.0643 | 0.3643 |
| `MIT/ast-finetuned-audioset-10-10-0.4593` | `PolyAI/minds14` (`140`) | `Permuted-Anchor-Control` | 0.0714 | 0.0500 | 0.3643 |
| `MIT/ast-finetuned-audioset-10-10-0.4593` | `PolyAI/minds14` (`140`) | `Random-Orthogonal-Control` | 0.0714 | 0.0714 | 0.3571 |
| `MIT/ast-finetuned-audioset-10-10-0.4593` | `PolyAI/minds14` (`140`) | `Mean-Latent-Prefix-Control` | 0.0714 | 0.0714 | 0.3571 |
| `MIT/ast-finetuned-audioset-10-10-0.4593` | `PolyAI/minds14` (`140`) | `Prompt-Only-Frozen-LLM` | 0.0714 | — | — |
| `MIT/ast-finetuned-audioset-10-10-0.4593` | `speech_commands` (`200`) | `Yoneda-SpectralGraft` | 0.1000 | 0.2050 | 0.5600 |
| `MIT/ast-finetuned-audioset-10-10-0.4593` | `speech_commands` (`200`) | `AnchorBridge-Ridge` | 0.1000 | 0.1450 | 0.5450 |
| `MIT/ast-finetuned-audioset-10-10-0.4593` | `speech_commands` (`200`) | `AnchorBridge-Procrustes` | 0.1000 | 0.1600 | 0.5700 |
| `MIT/ast-finetuned-audioset-10-10-0.4593` | `speech_commands` (`200`) | `NonEquivariant-SVD-MLP` | 0.1000 | 0.2100 | 0.5750 |
| `MIT/ast-finetuned-audioset-10-10-0.4593` | `speech_commands` (`200`) | `Permuted-Anchor-Control` | 0.1000 | 0.0900 | 0.5050 |
| `MIT/ast-finetuned-audioset-10-10-0.4593` | `speech_commands` (`200`) | `Random-Orthogonal-Control` | 0.1000 | 0.1000 | 0.4950 |
| `MIT/ast-finetuned-audioset-10-10-0.4593` | `speech_commands` (`200`) | `Mean-Latent-Prefix-Control` | 0.1000 | 0.1000 | 0.5000 |
| `MIT/ast-finetuned-audioset-10-10-0.4593` | `speech_commands` (`200`) | `Prompt-Only-Frozen-LLM` | 0.1000 | — | — |
| `facebook/dinov2-base` | `DINOv2 CIFAR-100` (`200`) | `Yoneda-SpectralGraft` | 0.1600 | 0.1450 | 0.4000 |
| `facebook/dinov2-base` | `DINOv2 CIFAR-100` (`200`) | `AnchorBridge-Ridge` | 0.1550 | 0.1550 | 0.4000 |
| `facebook/dinov2-base` | `DINOv2 CIFAR-100` (`200`) | `AnchorBridge-Procrustes` | 0.1050 | 0.0900 | 0.3350 |
| `facebook/dinov2-base` | `DINOv2 CIFAR-100` (`200`) | `NonEquivariant-SVD-MLP` | 0.1550 | 0.1600 | 0.4100 |
| `facebook/dinov2-base` | `DINOv2 CIFAR-100` (`200`) | `Permuted-Anchor-Control` | 0.0750 | 0.0700 | 0.2600 |
| `facebook/dinov2-base` | `DINOv2 CIFAR-100` (`200`) | `Random-Orthogonal-Control` | 0.0450 | 0.0500 | 0.2500 |
| `facebook/dinov2-base` | `DINOv2 CIFAR-100` (`200`) | `Mean-Latent-Prefix-Control` | 0.0500 | 0.0500 | 0.2500 |
| `facebook/dinov2-base` | `DINOv2 CIFAR-100` (`200`) | `Prompt-Only-Frozen-LLM` | 0.0500 | — | — |

### Speech Commands calibration exposure breakdown (`160` seen vs `40` unseen)

Eight of the ten evaluated Speech Commands words (`down`, `go`, `no`,
`on`, `right`, `stop`, `up`, `yes`; `160` test clips) appear among the
128 calibration anchors; `left` and `off` (`40` test clips) are absent
from calibration support. All clips are scored against the same ten
alphabetical command candidates.

- **Latent retrieval vs forced-choice by calibration exposure (descriptive):**
  The table below separates forced-choice soft-prefix accuracy (`Overall acc`,
  `Seen-word acc`, `Unseen-word acc`) from overall 200-clip latent retrieval
  (`Latent R@1`, `Latent R@5`). Recomputing latent `R@1` by exposure against
  the same ten candidates gives `157 / 160` (`0.9813`) seen-word hits and
  `0 / 40` (`0.0000`) unseen-word (`left`/`off`) hits for both
  `Yoneda-SpectralGraft` and `AnchorBridge-Ridge` on `openai/whisper-small`,
  `111 / 160` (`0.6938`) and `0 / 40` for `Yoneda-SpectralGraft` on
  `facebook/wav2vec2-base-960h`, and `41 / 160` (`0.2563`) and `0 / 40` for
  `Yoneda-SpectralGraft` on `MIT/ast-finetuned-audioset-10-10-0.4593`.
- **Duplicate upstream test recording disclosure:** `held_out.json` contains
  `200` distinct official test-list paths with zero hash overlap against the
  128 Rosetta support recordings, and `199` distinct raw audio SHA-256 digests:
  zero-based rows `2` and `5` (`yes/893705bb_nohash_2.wav` and
  `yes/893705bb_nohash_0.wav`) share raw SHA-256
  `c75d10ba127cde7b6fb50ed9890d530696e8e5a44886559d6a0cfcc9fd7295bf` and
  identical processed bytes. The table preserves the measured `200`-row score
  (`157 / 200 = 0.7850` on `Whisper-small`); unique-content sensitivity is
  `156 / 199` (`0.7839`).

| Source encoder | Arm | Overall acc (`200`) | Seen-word acc (`160`) | Unseen-word acc (`40`, `left`/`off`) | Latent R@1 | Latent R@5 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `openai/whisper-small` | `Yoneda-SpectralGraft` | 0.1000 | 0.1250 | 0.0000 | 0.7850 | 0.9200 |
| `openai/whisper-small` | `AnchorBridge-Ridge` | 0.1000 | 0.1250 | 0.0000 | 0.7850 | 0.9250 |
| `openai/whisper-small` | `AnchorBridge-Procrustes` | 0.1000 | 0.1250 | 0.0000 | 0.7350 | 0.8900 |
| `openai/whisper-small` | `NonEquivariant-SVD-MLP` | 0.1000 | 0.1250 | 0.0000 | 0.7850 | 0.9350 |
| `openai/whisper-small` | `Permuted-Anchor-Control` | 0.1000 | 0.1250 | 0.0000 | 0.1400 | 0.6200 |
| `openai/whisper-small` | `Random-Orthogonal-Control` | 0.1000 | 0.1250 | 0.0000 | 0.1000 | 0.4850 |
| `openai/whisper-small` | `Mean-Latent-Prefix-Control` | 0.1000 | 0.1250 | 0.0000 | 0.1000 | 0.5000 |
| `openai/whisper-small` | `Prompt-Only-Frozen-LLM` | 0.1000 | 0.1250 | 0.0000 | — | — |
| `facebook/wav2vec2-base-960h` | `Yoneda-SpectralGraft` | 0.1000 | 0.1250 | 0.0000 | 0.5550 | 0.8200 |
| `facebook/wav2vec2-base-960h` | `AnchorBridge-Ridge` | 0.1000 | 0.1250 | 0.0000 | 0.4500 | 0.7950 |
| `facebook/wav2vec2-base-960h` | `AnchorBridge-Procrustes` | 0.1000 | 0.1250 | 0.0000 | 0.4500 | 0.7900 |
| `facebook/wav2vec2-base-960h` | `NonEquivariant-SVD-MLP` | 0.1000 | 0.1250 | 0.0000 | 0.5600 | 0.8200 |
| `facebook/wav2vec2-base-960h` | `Permuted-Anchor-Control` | 0.1000 | 0.1250 | 0.0000 | 0.0650 | 0.4100 |
| `facebook/wav2vec2-base-960h` | `Random-Orthogonal-Control` | 0.1000 | 0.1250 | 0.0000 | 0.1000 | 0.5000 |
| `facebook/wav2vec2-base-960h` | `Mean-Latent-Prefix-Control` | 0.1000 | 0.1250 | 0.0000 | 0.1000 | 0.5000 |
| `facebook/wav2vec2-base-960h` | `Prompt-Only-Frozen-LLM` | 0.1000 | 0.1250 | 0.0000 | — | — |
| `MIT/ast-finetuned-audioset-10-10-0.4593` | `Yoneda-SpectralGraft` | 0.1000 | 0.1250 | 0.0000 | 0.2050 | 0.5600 |
| `MIT/ast-finetuned-audioset-10-10-0.4593` | `AnchorBridge-Ridge` | 0.1000 | 0.1250 | 0.0000 | 0.1450 | 0.5450 |
| `MIT/ast-finetuned-audioset-10-10-0.4593` | `AnchorBridge-Procrustes` | 0.1000 | 0.1250 | 0.0000 | 0.1600 | 0.5700 |
| `MIT/ast-finetuned-audioset-10-10-0.4593` | `NonEquivariant-SVD-MLP` | 0.1000 | 0.1250 | 0.0000 | 0.2100 | 0.5750 |
| `MIT/ast-finetuned-audioset-10-10-0.4593` | `Permuted-Anchor-Control` | 0.1000 | 0.1250 | 0.0000 | 0.0900 | 0.5050 |
| `MIT/ast-finetuned-audioset-10-10-0.4593` | `Random-Orthogonal-Control` | 0.1000 | 0.1250 | 0.0000 | 0.1000 | 0.4950 |
| `MIT/ast-finetuned-audioset-10-10-0.4593` | `Mean-Latent-Prefix-Control` | 0.1000 | 0.1250 | 0.0000 | 0.1000 | 0.5000 |
| `MIT/ast-finetuned-audioset-10-10-0.4593` | `Prompt-Only-Frozen-LLM` | 0.1000 | 0.1250 | 0.0000 | — | — |

## Four-tier geometry ladder (`Yoneda-SpectralGraft` vs `AnchorBridge-Ridge`)

Inside each of four disjoint 32-anchor test folds (`96` training anchors
available per fold) and each nested support size `k in {16, 32, 64, 96}`,
`Yoneda-SpectralGraft` was refit from scratch and paired on identical
support rows with leave-one-anchor-out `AnchorBridge-Ridge`. Metrics
below average the four folds. Frobenius departure from identity is
defined only for Tier 1 (`Qwen2.5-3B -> Qwen2.5-3B-Instruct`), where
source and target share an aligned `2048`-dimensional coordinate basis.

| Tier | Source -> Target | `k` | Arm | Cosine | Held-out R@1 | Rel. residual | Eff. rank | Norm ratio | Identity Fro. |
| ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `Qwen/Qwen2.5-3B` -> `Qwen/Qwen2.5-3B-Instruct` | 16 | `AnchorBridge-Ridge` | 0.9839 | 0.5078 | 0.1800 | 14.93 | 0.9859 | 0.9966 |
| 1 | `Qwen/Qwen2.5-3B` -> `Qwen/Qwen2.5-3B-Instruct` | 16 | `Yoneda-SpectralGraft` | 0.9836 | 0.4688 | 0.1815 | 14.79 | 0.9833 | 0.9969 |
| 1 | `Qwen/Qwen2.5-3B` -> `Qwen/Qwen2.5-3B-Instruct` | 32 | `AnchorBridge-Ridge` | 0.9891 | 0.7188 | 0.1481 | 30.62 | 0.9907 | 0.9933 |
| 1 | `Qwen/Qwen2.5-3B` -> `Qwen/Qwen2.5-3B-Instruct` | 32 | `Yoneda-SpectralGraft` | 0.9886 | 0.6953 | 0.1510 | 29.39 | 0.9881 | 0.9941 |
| 1 | `Qwen/Qwen2.5-3B` -> `Qwen/Qwen2.5-3B-Instruct` | 64 | `AnchorBridge-Ridge` | 0.9933 | 0.9297 | 0.1157 | 61.76 | 0.9947 | 0.9869 |
| 1 | `Qwen/Qwen2.5-3B` -> `Qwen/Qwen2.5-3B-Instruct` | 64 | `Yoneda-SpectralGraft` | 0.9925 | 0.8750 | 0.1227 | 54.41 | 0.9913 | 0.9903 |
| 1 | `Qwen/Qwen2.5-3B` -> `Qwen/Qwen2.5-3B-Instruct` | 96 | `AnchorBridge-Ridge` | 0.9954 | 0.9922 | 0.0955 | 92.41 | 0.9955 | 0.9808 |
| 1 | `Qwen/Qwen2.5-3B` -> `Qwen/Qwen2.5-3B-Instruct` | 96 | `Yoneda-SpectralGraft` | 0.9941 | 0.9453 | 0.1082 | 74.93 | 0.9927 | 0.9876 |
| 2 | `google/vit-base-patch16-224` -> `facebook/dinov2-base` | 16 | `AnchorBridge-Ridge` | 0.3655 | 0.1406 | 0.9350 | 14.71 | 0.4672 | — |
| 2 | `google/vit-base-patch16-224` -> `facebook/dinov2-base` | 16 | `Yoneda-SpectralGraft` | 0.3667 | 0.1562 | 0.9351 | 14.65 | 0.4765 | — |
| 2 | `google/vit-base-patch16-224` -> `facebook/dinov2-base` | 32 | `AnchorBridge-Ridge` | 0.4052 | 0.2578 | 0.9147 | 29.99 | 0.4694 | — |
| 2 | `google/vit-base-patch16-224` -> `facebook/dinov2-base` | 32 | `Yoneda-SpectralGraft` | 0.4037 | 0.2656 | 0.9165 | 29.94 | 0.4855 | — |
| 2 | `google/vit-base-patch16-224` -> `facebook/dinov2-base` | 64 | `AnchorBridge-Ridge` | 0.4561 | 0.3906 | 0.8898 | 59.65 | 0.4774 | — |
| 2 | `google/vit-base-patch16-224` -> `facebook/dinov2-base` | 64 | `Yoneda-SpectralGraft` | 0.4535 | 0.4453 | 0.8923 | 60.06 | 0.5176 | — |
| 2 | `google/vit-base-patch16-224` -> `facebook/dinov2-base` | 96 | `AnchorBridge-Ridge` | 0.4925 | 0.4531 | 0.8709 | 87.45 | 0.4681 | — |
| 2 | `google/vit-base-patch16-224` -> `facebook/dinov2-base` | 96 | `Yoneda-SpectralGraft` | 0.4882 | 0.5312 | 0.8741 | 89.13 | 0.5422 | — |
| 2 | `unsloth/Llama-3.2-3B-Instruct` -> `Qwen/Qwen2.5-3B-Instruct` | 16 | `AnchorBridge-Ridge` | 0.9813 | 0.4219 | 0.1933 | 14.36 | 0.9814 | — |
| 2 | `unsloth/Llama-3.2-3B-Instruct` -> `Qwen/Qwen2.5-3B-Instruct` | 16 | `Yoneda-SpectralGraft` | 0.9813 | 0.3906 | 0.1936 | 14.14 | 0.9803 | — |
| 2 | `unsloth/Llama-3.2-3B-Instruct` -> `Qwen/Qwen2.5-3B-Instruct` | 32 | `AnchorBridge-Ridge` | 0.9862 | 0.5547 | 0.1661 | 28.93 | 0.9872 | — |
| 2 | `unsloth/Llama-3.2-3B-Instruct` -> `Qwen/Qwen2.5-3B-Instruct` | 32 | `Yoneda-SpectralGraft` | 0.9861 | 0.5469 | 0.1671 | 28.29 | 0.9852 | — |
| 2 | `unsloth/Llama-3.2-3B-Instruct` -> `Qwen/Qwen2.5-3B-Instruct` | 64 | `AnchorBridge-Ridge` | 0.9906 | 0.7656 | 0.1373 | 56.73 | 0.9920 | — |
| 2 | `unsloth/Llama-3.2-3B-Instruct` -> `Qwen/Qwen2.5-3B-Instruct` | 64 | `Yoneda-SpectralGraft` | 0.9902 | 0.7500 | 0.1399 | 53.30 | 0.9887 | — |
| 2 | `unsloth/Llama-3.2-3B-Instruct` -> `Qwen/Qwen2.5-3B-Instruct` | 96 | `AnchorBridge-Ridge` | 0.9929 | 0.8828 | 0.1191 | 83.38 | 0.9930 | — |
| 2 | `unsloth/Llama-3.2-3B-Instruct` -> `Qwen/Qwen2.5-3B-Instruct` | 96 | `Yoneda-SpectralGraft` | 0.9921 | 0.8203 | 0.1255 | 74.99 | 0.9901 | — |
| 3 | `google/siglip-base-patch16-224` -> `Qwen/Qwen2.5-3B-Instruct` | 16 | `AnchorBridge-Ridge` | 0.9735 | 0.1406 | 0.2298 | 13.74 | 0.9762 | — |
| 3 | `google/siglip-base-patch16-224` -> `Qwen/Qwen2.5-3B-Instruct` | 16 | `Yoneda-SpectralGraft` | 0.9734 | 0.1328 | 0.2304 | 13.38 | 0.9781 | — |
| 3 | `google/siglip-base-patch16-224` -> `Qwen/Qwen2.5-3B-Instruct` | 32 | `AnchorBridge-Ridge` | 0.9755 | 0.1719 | 0.2209 | 25.83 | 0.9764 | — |
| 3 | `google/siglip-base-patch16-224` -> `Qwen/Qwen2.5-3B-Instruct` | 32 | `Yoneda-SpectralGraft` | 0.9752 | 0.1797 | 0.2223 | 25.74 | 0.9801 | — |
| 3 | `google/siglip-base-patch16-224` -> `Qwen/Qwen2.5-3B-Instruct` | 64 | `AnchorBridge-Ridge` | 0.9782 | 0.2578 | 0.2088 | 46.94 | 0.9769 | — |
| 3 | `google/siglip-base-patch16-224` -> `Qwen/Qwen2.5-3B-Instruct` | 64 | `Yoneda-SpectralGraft` | 0.9779 | 0.3047 | 0.2101 | 47.93 | 0.9811 | — |
| 3 | `google/siglip-base-patch16-224` -> `Qwen/Qwen2.5-3B-Instruct` | 96 | `AnchorBridge-Ridge` | 0.9798 | 0.3203 | 0.2013 | 65.93 | 0.9773 | — |
| 3 | `google/siglip-base-patch16-224` -> `Qwen/Qwen2.5-3B-Instruct` | 96 | `Yoneda-SpectralGraft` | 0.9795 | 0.3672 | 0.2025 | 68.55 | 0.9815 | — |
| 3 | `openai/whisper-small` -> `Qwen/Qwen2.5-3B-Instruct` | 16 | `AnchorBridge-Ridge` | 0.8693 | 0.1289 | 0.4991 | 13.57 | 0.8885 | — |
| 3 | `openai/whisper-small` -> `Qwen/Qwen2.5-3B-Instruct` | 16 | `Yoneda-SpectralGraft` | 0.8632 | 0.1484 | 0.5134 | 13.32 | 0.9198 | — |
| 3 | `openai/whisper-small` -> `Qwen/Qwen2.5-3B-Instruct` | 32 | `AnchorBridge-Ridge` | 0.8808 | 0.2109 | 0.4768 | 25.36 | 0.8929 | — |
| 3 | `openai/whisper-small` -> `Qwen/Qwen2.5-3B-Instruct` | 32 | `Yoneda-SpectralGraft` | 0.8758 | 0.2109 | 0.4874 | 25.43 | 0.9153 | — |
| 3 | `openai/whisper-small` -> `Qwen/Qwen2.5-3B-Instruct` | 64 | `AnchorBridge-Ridge` | 0.8993 | 0.3164 | 0.4410 | 47.17 | 0.9036 | — |
| 3 | `openai/whisper-small` -> `Qwen/Qwen2.5-3B-Instruct` | 64 | `Yoneda-SpectralGraft` | 0.8984 | 0.3086 | 0.4433 | 47.41 | 0.9177 | — |
| 3 | `openai/whisper-small` -> `Qwen/Qwen2.5-3B-Instruct` | 96 | `AnchorBridge-Ridge` | 0.9068 | 0.3789 | 0.4250 | 64.19 | 0.9081 | — |
| 3 | `openai/whisper-small` -> `Qwen/Qwen2.5-3B-Instruct` | 96 | `Yoneda-SpectralGraft` | 0.9063 | 0.3867 | 0.4269 | 64.09 | 0.9216 | — |
| 4 | `facebook/dinov2-base` -> `Qwen/Qwen2.5-3B-Instruct` | 16 | `AnchorBridge-Ridge` | 0.9747 | 0.1641 | 0.2247 | 13.79 | 0.9768 | — |
| 4 | `facebook/dinov2-base` -> `Qwen/Qwen2.5-3B-Instruct` | 16 | `Yoneda-SpectralGraft` | 0.9748 | 0.1641 | 0.2244 | 13.49 | 0.9763 | — |
| 4 | `facebook/dinov2-base` -> `Qwen/Qwen2.5-3B-Instruct` | 32 | `AnchorBridge-Ridge` | 0.9773 | 0.2656 | 0.2131 | 26.62 | 0.9787 | — |
| 4 | `facebook/dinov2-base` -> `Qwen/Qwen2.5-3B-Instruct` | 32 | `Yoneda-SpectralGraft` | 0.9774 | 0.2578 | 0.2126 | 26.33 | 0.9784 | — |
| 4 | `facebook/dinov2-base` -> `Qwen/Qwen2.5-3B-Instruct` | 64 | `AnchorBridge-Ridge` | 0.9802 | 0.3750 | 0.1988 | 48.93 | 0.9795 | — |
| 4 | `facebook/dinov2-base` -> `Qwen/Qwen2.5-3B-Instruct` | 64 | `Yoneda-SpectralGraft` | 0.9804 | 0.3906 | 0.1982 | 48.66 | 0.9796 | — |
| 4 | `facebook/dinov2-base` -> `Qwen/Qwen2.5-3B-Instruct` | 96 | `AnchorBridge-Ridge` | 0.9817 | 0.4141 | 0.1914 | 70.04 | 0.9801 | — |
| 4 | `facebook/dinov2-base` -> `Qwen/Qwen2.5-3B-Instruct` | 96 | `Yoneda-SpectralGraft` | 0.9817 | 0.4297 | 0.1916 | 69.54 | 0.9802 | — |
| 4 | `facebook/wav2vec2-base-960h` -> `Qwen/Qwen2.5-3B-Instruct` | 16 | `AnchorBridge-Ridge` | 0.8240 | 0.1016 | 0.5692 | 11.31 | 0.8496 | — |
| 4 | `facebook/wav2vec2-base-960h` -> `Qwen/Qwen2.5-3B-Instruct` | 16 | `Yoneda-SpectralGraft` | 0.7756 | 0.1055 | 0.6744 | 12.24 | 0.9798 | — |
| 4 | `facebook/wav2vec2-base-960h` -> `Qwen/Qwen2.5-3B-Instruct` | 32 | `AnchorBridge-Ridge` | 0.8361 | 0.1719 | 0.5530 | 20.67 | 0.8573 | — |
| 4 | `facebook/wav2vec2-base-960h` -> `Qwen/Qwen2.5-3B-Instruct` | 32 | `Yoneda-SpectralGraft` | 0.8049 | 0.1602 | 0.6187 | 23.83 | 0.9445 | — |
| 4 | `facebook/wav2vec2-base-960h` -> `Qwen/Qwen2.5-3B-Instruct` | 64 | `AnchorBridge-Ridge` | 0.8522 | 0.1953 | 0.5270 | 36.01 | 0.8697 | — |
| 4 | `facebook/wav2vec2-base-960h` -> `Qwen/Qwen2.5-3B-Instruct` | 64 | `Yoneda-SpectralGraft` | 0.8431 | 0.2344 | 0.5517 | 43.15 | 0.9221 | — |
| 4 | `facebook/wav2vec2-base-960h` -> `Qwen/Qwen2.5-3B-Instruct` | 96 | `AnchorBridge-Ridge` | 0.8635 | 0.2188 | 0.5068 | 48.81 | 0.8751 | — |
| 4 | `facebook/wav2vec2-base-960h` -> `Qwen/Qwen2.5-3B-Instruct` | 96 | `Yoneda-SpectralGraft` | 0.8608 | 0.2461 | 0.5156 | 55.98 | 0.9109 | — |

## Protocol, execution and provenance

- **Executed revision:** `d0fd84f85422bc691d31ecfdc2a941135a6fdb78`
- **Unified stamp:** `b6223575835f9caa828db34ea5c4b44ecef0855a9b9d0ea327dff2e4b6de5327`
- **Modal execution record:**
  - `--mode preflight` · `ap-w4RbgszLnUEnvGB9fBACln`
  - `--mode micro-gate --confirm-gpu-approved` · `ap-NISmmOyaKq7yEVCOUOFS1l`
  - `--mode run-graft --confirm-gpu-approved` · `ap-rnDBi3Ol3KsGEnP04zrcUY`
- **Shared atlas digests:** `roster.json` `3636b4ea7c472ab5497626b9fe31a6641902799a8af02c67be5c49e796fc3630`, `rosetta_meta.json` `c0d0a4ad1b0247b2d97679ec789ae4687d6360b8d5b0d81cc0643f9a2a28693c`, support anchors `f55290597fbb9045f70e2e0c5c973210c25922ba96586dfb88f29471327f863f`
- **Soft-prefix inverter corpus:** `Salesforce/wikitext` @ `b08601e04326c79dfdd32d625aee71d232d685c3` (`4000` sentences, `1200` steps, corpus SHA-256 `72553ae80b61f05729a1dbf267d19a60f22051d4e631285b383e08dba61ad6a9`)
- **Meta-training sources (`8`):** `Qwen/Qwen2.5-3B`, `unsloth/Llama-3.2-3B-Instruct`, `BAAI/bge-large-en-v1.5`, `thenlper/gte-large`, `intfloat/e5-large-v2`, `google/vit-base-patch16-224`, `google/siglip-base-patch16-224`, `microsoft/resnet-50`

### Pinned model and dataset revisions

| Repository / dataset | Pinned revision SHA |
| --- | --- |
| `Qwen/Qwen2.5-3B-Instruct` | `aa8e72537993ba99e69dfaafa59ed015b17504d1` |
| `Qwen/Qwen2.5-3B` | `3aab1f1954e9cc14eb9509a215f9e5ca08227a9b` |
| `unsloth/Llama-3.2-3B-Instruct` | `006f5dcd1393c3add266de40994ba96225e9689d` |
| `BAAI/bge-large-en-v1.5` | `d4aa6901d3a41ba39fb536a557fa166f842b0e09` |
| `thenlper/gte-large` | `4bef63f39fcc5e2d6b0aae83089f307af4970164` |
| `intfloat/e5-large-v2` | `f169b11e22de13617baa190a028a32f3493550b6` |
| `google/vit-base-patch16-224` | `3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3` |
| `google/siglip-base-patch16-224` | `7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed` |
| `microsoft/resnet-50` | `34c2154c194f829b11125337b98c8f5f9965ff19` |
| `facebook/dinov2-base` | `f9e44c814b77203eaa57a6bdbbd535f21ede1415` |
| `openai/whisper-small` | `973afd24965f72e36ca33b3055d56a652f456b4d` |
| `facebook/wav2vec2-base-960h` | `22aad52d435eb6dbaf354bdad9b0da84ce7d6156` |
| `MIT/ast-finetuned-audioset-10-10-0.4593` | `f826b80d28226b62986cc218e5cec390b1096902` |
| `uoft-cs/cifar100` | `aadb3af77e9048adbea6b47c21a81e47dd092ae5` |
| `PolyAI/minds14` | `40ce77cb32a384e4d50a568e1ec39ac804019d33` |
| `google/speech_commands` | `57ba463ab37e1e7845e0626539a6f6d0fcfbe64a` |
| `Salesforce/wikitext` | `b08601e04326c79dfdd32d625aee71d232d685c3` |

### SHA-256 receipts (`/vol_yoneda/graft_v1/`)

| JSON receipt | SHA-256 |
| --- | --- |
| `micro_gate.json` | `445e9a885aa5129f0098e9c129390f8a47a11e2223b33b11f19a6aea8eae4865` |
| `held_out.json` | `2a240de7f572caed5c14c8cb24296510ffc12b2e3b25fbb6a5f30c8cc67a02d8` |
| `downstream_checkpoint.json` | `45510683d651aa01d558bd874874b9e8ea6c7937f3c7cbf6f622b0b250bb8084` |
| `metrics.json` | `45099b9c569c17fc385c26243a7c377e055846237c2e4435bdabf491cd56f0ec` |
| `yoneda_graft_summary.json` | `cc69626519e54383e5f08700f7795fe8ff536ada275f8e2e95ac48573f06ece5` |
