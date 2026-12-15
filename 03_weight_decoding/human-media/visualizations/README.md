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

![Classifiers beat zero weights on the reused residual panel. At 410M, OwnProbe refinement produced exact answers on only one pair.](overnight_decoding_progression.png)

On CIFAR-100, probe ridge alone beat zero weights. The paired comparison
leaves the effect of skip augmentation unresolved. On Pythia-70M, the
finite operator bound fell on both panels. At cap 1, refining the six-step
adapter weights against probe KL raised disjoint answer loss and lowered
compositional byte NLL to 2.6677, below Base at 2.8152. Two of four pairs
improved over linear. S1+S5 supplied 93.3% of the net improvement.
Compositional token accuracy reached 36.38%, with 0% exact answers.

On Pythia-410M, validation-selected Top4Refined beat Base on byte NLL
for all four pairs. The locked and selected OwnProbe refinements scored
5/256 and 2/256 exact answers, respectively, all on S0+S4. Both teacher
and receiver grew. Exact completion across pairs remains on HOLD.

[CIFAR-100 results](../../E_empirical_large_experiments/from_scratch_hillclimb_v2/README.md) · [Adapter results](../../C_controlled_small_experiments/transformer_lora_conic_multitoken_v3/README.md) · [Probe KL refinement](../../C_controlled_small_experiments/transformer_lora_secant_kl_v4/README.md) · [Scale comparison](../../C_controlled_small_experiments/transformer_lora_scale_gate_410m_v5/README.md) · [SVG](overnight_decoding_progression.svg) · [Regenerate from committed JSON with Python](plot_overnight_decoding_progression.py)
