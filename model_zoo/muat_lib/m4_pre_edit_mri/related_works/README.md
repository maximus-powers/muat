# M4 · Pre-Edit MRI & Causal Subspace Diagnostics (`m4_pre_edit_mri`) — Co-Located Related Works

## [ROME (Causal Tracing & Rank-One Model Editing)](2022_Meng_ROME_Locating_and_Editing_Factual_Associations_GPT.pdf)
- **Title:** *Locating and Editing Factual Associations in GPT*
- **Authors & Venue:** Kevin Meng et al. (NeurIPS 2022) · arXiv: `2202.05262` · `7.88 MiB`
- **2-Sentence Takeaway:** ROME introduces Causal Tracing—corrupting subject tokens and restoring individual hidden states—to localize factual recall to mid-layer MLP down-projection modules acting as linear associative memories. Using this localization, ROME performs a closed-form rank-one key-value weight update that inserts a new fact while minimizing drift on background covariance.
- **How It Connects to MUAT:** Provides the direct causal-localization foundation for `m4_pre_edit_mri` (`run_pre_edit_mri`: measuring target-vs-protected subspace cosines $\cos\theta$, nullspace headroom $d - p$, and residual span rank BEFORE writing weights) and `Core-Inc-1` causal knockout sketches.
