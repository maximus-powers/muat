# Upstream Origin & Vendoring Record

## Upstream Source

- **Repository:** `https://github.com/SakanaAI/text-to-lora`
- **Pinned Commit SHA:** `8ba77493eb8c732bac41c22ca76117dcacfcf2a4`
- **Source Tarball URL:** `https://codeload.github.com/SakanaAI/text-to-lora/tar.gz/8ba77493eb8c732bac41c22ca76117dcacfcf2a4`
- **Tarball SHA-256:** `cecf1b4f28388fc0ab05b08131f4e2694bbf550f4f876f427d30ca5ddb388138`
- **License:** Apache License 2.0, preserved verbatim at `experiments/text_to_lora/LICENSE` (and `src/fishfarm/LICENSE`).
- **Original Upstream README:** Preserved verbatim at `experiments/text_to_lora/UPSTREAM_README.md`.

## Preserved vs. Stripped Upstream Content

### Preserved
- `LICENSE`, `UPSTREAM_README.md`, `setup.py`, `pyproject.toml`, `watcher.py`
- `chat_templates/` (Mistral, Llama, Gemma Jinja templates)
- `configs/` (`hyper_lora_decontam_lol_tasks.yaml`, `lora_gsm8k.yaml`)
- `scripts/` (`train_hyper_recon.py`, `eval_hypermod_checkpoint.py`, `generate_lora.py`, `train_lora_baselines.py`, `run_eval.py`, `train_custom_sft.py`, `eval_hyperdecoders_checkpoint.py`, and upstream `.sh` scripts)
- `src/hyper_llm_modulator/` and `src/fishfarm/`
- `tasks/<benchmark>/metadata.yaml` for all 10 downstream benchmarks (`arc_challenge`, `arc_easy`, `boolq`, `gsm8k`, `hellaswag`, `humaneval`, `mbpp`, `openbookqa`, `piqa`, `winogrande`), preserved verbatim with all 200 descriptions each
- `tasks/lol_*/metadata.yaml` for all 490 active `Lots-of-LoRAs` tasks (`479` train + `11` unseen val in `configs/hyper_lora_decontam_lol_tasks.yaml`), preserving all metadata fields verbatim and retaining the first 48 verbatim upstream descriptions per task to keep the vendored directory strictly `< 8 MiB` of pure text (full 200-description files can be hydrated directly from the pinned `8ba77493` tarball URL above if `--n_descs_per_ds=128` is desired)

### Stripped (Non-Code / Oversized / Unreferenced)
- `.git/`, `.gitignore`, `.pre-commit-config.yaml`, `.python-version`, `uv.lock`
- `assets/` (`.gif` and `.jpg` media binaries)
- `webui/` (Gradio demo UI)
- `tasks/magicoder/` and the 10 omitted `tasks/lol_*` directories not referenced by `configs/hyper_lora_decontam_lol_tasks.yaml`
- Zero binary files (`.safetensors`, `.pt`, `.bin`, `.gif`, `.jpg`, `.png`) are committed

## Exact Upstream Diff (`muat.patch`)

Only two upstream Python files are touched, with a minimal ~25-line additive hook documented verbatim in `experiments/text_to_lora/muat.patch`:

1. `src/hyper_llm_modulator/hyper_modulator.py`:
   - Adds optional `self.task_emb_projector = None`, `set_task_emb_projector(...)` (asserting 0 trainable parameters), and `encode_task_embedding(...)` (delegating directly to `self.task_encoder(...)` when no frozen projector is attached).
2. `src/hyper_llm_modulator/recon_trainer.py`:
   - Calls `hypermod.encode_task_embedding(task_embs)` in `compute_loss`.
   - When `getattr(args, "muat_loss_mode", "factor_l1") != "factor_l1"` in factorized mode, delegates per-module reconstruction loss computation to `muat_dropin.compute_dropin_module_loss(...)`.
   - Honors `skip_eval` and `seal_full_eval` around the end-of-training `eval_hypermod_checkpoint(...)` call.

When MUAT options are left unset (default `muat_loss_mode="factor_l1"`, `task_emb_projector=None`, `skip_eval=False`, `seal_full_eval=False`), upstream training and evaluation behavior is 100% unchanged.

## Running Unmodified Baseline vs. MUAT Drop-In Modes

### Unmodified Upstream Baseline
```bash
cd experiments/text_to_lora
WANDB_MODE=disabled python scripts/train_hyper_recon.py \
  configs/hyper_lora_decontam_lol_tasks.yaml \
  --model_dir=mistralai/Mistral-7B-Instruct-v0.2 \
  --emb_model=Alibaba-NLP/gte-large-en-v1.5 \
  --factorized=True --pred_z_score=True
```

### Released Sakana Checkpoint Evaluation
```bash
cd experiments/text_to_lora
WANDB_MODE=disabled python scripts/eval_hypermod_checkpoint.py \
  --checkpoint_path trained_t2l/mistral_7b_t2l/hypermod.pt --full_eval
```

### MUAT Drop-In Conditioning & Loss Modes (via Modal Runner)
```bash
# Baseline GTE-large embeddings + upstream factorized L1 loss
modal run experiments/text_to_lora/muat/modal_runner.py \
  --mode train-recon --medium gte --loss factor_l1 \
  --regime descriptions_only --approve-7b

# MUAT active probe-suffix contrast embeddings (1024-D frozen orthonormal projection)
modal run experiments/text_to_lora/muat/modal_runner.py \
  --mode train-recon --medium muat_probes --loss factor_l1 \
  --regime descriptions_only --approve-7b

# MUAT fit-only activation-covariance weighted effective-update loss
modal run experiments/text_to_lora/muat/modal_runner.py \
  --mode train-recon --medium muat_probes --loss effective_update_fit_cov \
  --regime descriptions_only --approve-7b
```
