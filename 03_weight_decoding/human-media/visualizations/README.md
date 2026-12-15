# Decoder rank and search

![Decoder rank and search](fig9_zoo1_c_suite_decoder_rank_twins_and_search.png)

The archived figure and its [generation script](modal_render_c_suite_figures.py) come from the same milestone study. The script records input data and rendering settings.

### CIFAR-10 warm-start accuracy

![CIFAR-10 warm-start accuracy](sane.png)

[Reported measurements](../../D_reproduced_medium_experiments/sane/README.md) · [Regenerate with Python](sane.py)

### OpenBookQA accuracy (%)

![OpenBookQA accuracy (%)](text_to_lora.png)

[Reported measurements](../../D_reproduced_medium_experiments/text_to_lora/README.md) · [Regenerate with Python](text_to_lora.py)

### Capability error on five held-out checkpoints

![Capability error on five held-out checkpoints](llm_weight_decoding.png)

[Reported measurements](../../E_empirical_large_experiments/llm_weight_decoding/README.md) · [Regenerate with Python](llm_weight_decoding.py)

### Classifier calibration and adapter recovery

![Classifiers beat zero weights on the reused residual panel. Six-step adapters lower disjoint loss but still trail Base on skill pairs.](overnight_decoding_progression.png)

On CIFAR-100, probe ridge alone beat zero weights. The paired comparison
leaves the effect of skip augmentation unresolved. On Pythia-70M, the
finite operator bound fell on both panels. Only unit conversion accounted
for the disjoint gain over Base. No arm produced an exact answer.

[CIFAR-100 results](../../E_empirical_large_experiments/from_scratch_hillclimb_v2/README.md) · [Adapter results](../../C_controlled_small_experiments/transformer_lora_conic_multitoken_v3/README.md) · [SVG](overnight_decoding_progression.svg) · [Regenerate from committed JSON with Python](plot_overnight_decoding_progression.py)
