# M3 · Behavioral Atlas, Representation Alignment & Grokking (`m3_behavioral_atlas`) — Co-Located Related Works

## [Platonic Representation Hypothesis](2024_Huh_Platonic_Representation_Hypothesis.pdf)
- **Title:** *The Platonic Representation Hypothesis*
- **Authors & Venue:** Minyoung Huh et al. (ICML 2024) · arXiv: `2405.07987` · `3.117 MiB`
- **2-Sentence Takeaway:** Huh et al. show empirically that as vision and language models scale in capacity and task competence, their internal kernel geometries converge toward a shared statistical representation of reality regardless of architecture or modality. Stronger models align more closely with one another than weaker models do, suggesting a low-dimensional task-induced behavioral manifold.
- **How It Connects to MUAT:** Provides conceptual grounding for MUAT's cross-architecture Behavioral Atlas (`m3_behavioral_atlas` and `M6-01` `Exp #3`, where `192`-query behavioral coordinates translate policies across `MLP <-> GRU <-> Transformer` at `97.62%` macro accuracy despite completely incompatible weight spaces).

## [Revisiting Model Stitching](2021_Bansal_Revisiting_Model_Stitching_Representations.pdf)
- **Title:** *Revisiting Model Stitching to Compare Neural Representations*
- **Authors & Venue:** Yamini Bansal et al. (NeurIPS 2021) · arXiv: `2106.07682` · `2.766 MiB`
- **2-Sentence Takeaway:** Model stitching connects the bottom layers of one trained network to the top layers of another via a simple learned affine 'stitching' layer, revealing strong functional equivalence across different seeds, widths, and training objectives even when CKA scores differ. Good models learn linearly interchangeable intermediate features up to a low-cost linear bridge.
- **How It Connects to MUAT:** Directly motivates both `m3_behavioral_atlas` (linear/polynomial behavioral charts) and `m7_cross_tree_bridge` (`Wave-5` Theorem `#62`, where $k$ paired anchor activations fit an exact orthogonal Procrustes or ridge stitching bridge between independent training trees).

## [Patchscopes](2024_Ghandeharioun_Patchscopes_Inspecting_Hidden_Representations.pdf)
- **Title:** *Patchscopes: A Unifying Framework for Inspecting Hidden Representations of Language Models*
- **Authors & Venue:** Asma Ghandeharioun et al. (ICML 2024) · arXiv: `2401.06102` · `1.9 MiB`
- **2-Sentence Takeaway:** Patchscopes decodes a hidden activation vector from a source model by patching it into a crafted natural-language inspection prompt inside a target (or larger) language model. This unifies probing, logit lens, and causal intervention into an expressive behavioral readout of what attributes are encoded at any layer and token.
- **How It Connects to MUAT:** Connects hidden-state readouts to external behavioral prompts in `m3_behavioral_atlas`, complementing MUAT's keyed response panels and active Order-1/2 causal knockout sketches (`Core-Inc-1`).

## [Representation Engineering (RepE)](2023_Zou_Representation_Engineering_Top_Down_Transparency.pdf)
- **Title:** *Representation Engineering: A Top-Down Approach to AI Transparency*
- **Authors & Venue:** Andy Zou et al. (arXiv 2023) · arXiv: `2310.01405` · `10.167 MiB`
- **2-Sentence Takeaway:** Representation Engineering takes a population-level, top-down approach to interpretability by extracting linear concept directions (via PCA/contrastive prompt pairs on hidden states) to monitor and steer high-level behaviors like honesty, harmlessness, and truthfulness. Simple linear reading and steering vectors control complex model policies without full fine-tuning.
- **How It Connects to MUAT:** Connects MUAT's legacy `model_zoo/representation_engineering/` module to `m3_behavioral_atlas` and `C1-E` (`0be48da`, continuous dose-response slope `1.0039`), elevating activation steering into calibrated, sibling-preserving closed-form weight updates (`m5_compilation_engine`).

## [Grokking](2022_Power_Grokking_Generalization_Beyond_Overfitting.pdf)
- **Title:** *Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets*
- **Authors & Venue:** Alethea Power et al. (arXiv 2022) · arXiv: `2201.02177` · `1.703 MiB`
- **2-Sentence Takeaway:** Power et al. discover 'grokking' on algorithmic modular-arithmetic tasks: neural networks initially memorize the training table completely while validation accuracy stagnates near chance, then abruptly transition to 100% out-of-distribution generalization after extended optimization with weight decay.
- **How It Connects to MUAT:** Directly explains and predicted our `S1 -> S1-R` teacher breakthrough (`OBS-020` -> `Stage A` `eaf93999...` & `v1.2` `26/26` cold pilot pass `869ad95e...`): doubling raw-token exposure (`4,992` updates) with `wd = 1e-2` transitioned `~34K` Transformers and GRUs from out-of-family mod-3 failure (`49.3%` TF) to `100.0%` (`26/26`) unseen-family rule generalization.
