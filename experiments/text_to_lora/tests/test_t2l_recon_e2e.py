"""`run_recon_core` end to end: vendored `create_hypermod` + `recon_trainer.train`.

A tiny Llama gets a PEFT q/k/v slot. Random oracle adapters are written in
the upstream `train_outputs/sft/oracle_lora/<task>/` layout, so
`create_hypermod` computes its z-score statistics from them exactly as it does
for the 479 Lots-of-LoRAs adapters. Every trained medium runs under every
reconstruction loss, followed by the dev gate, the receipts, and a reload of
one generated benchmark LoRA through the evaluation session.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from t2l_tiny import (
    VENDORED_STACK,
    build_model,
    build_tokenizer,
    random_lora_state,
    require,
)

TRAIN_TASKS = ("task_alpha", "task_beta", "task_gamma", "task_delta")
DEV_TASKS = ("task_eps", "task_zeta")
BENCH = "arc_easy"
MODEL_DIR = "tiny/llama"
N_DESCS = 2
RAW_FEATURE_DIM = 48
QKV = ("q_proj", "k_proj", "v_proj")
WORDS = ("answer", "is", "yes", "no", "question")
LOSSES = ("factor_l1", "effective_update_identity", "effective_update_fit_cov")


def _peft_model(tok: Any) -> Any:
    from peft import LoraConfig, get_peft_model

    cfg = LoraConfig(r=2, lora_alpha=4, target_modules=list(QKV), lora_dropout=0.0)
    model = get_peft_model(build_model(tok), cfg)
    for param in model.parameters():
        param.requires_grad_(False)
    return model.eval()


def _write_oracles(work_dir: Path, peft_model: Any) -> dict[str, dict]:
    import yaml
    from safetensors.torch import save_file

    root = work_dir / "train_outputs" / "sft" / "oracle_lora"
    states = {}
    for i, task in enumerate((*TRAIN_TASKS, *DEV_TASKS)):
        sd = random_lora_state(peft_model, seed=100 + i)
        out = root / task
        out.mkdir(parents=True)
        save_file(sd, str(out / "adapter_model.safetensors"))
        meta = {"model_dir": MODEL_DIR, "train_ds_names": [task]}
        (out / "args.yaml").write_text(yaml.safe_dump(meta), encoding="utf-8")
        states[task] = sd
    return states


def _conditioning(media: tuple[str, ...], seed: int) -> dict:
    import torch
    from muat.recon_training import build_conditioning

    gen = torch.Generator().manual_seed(seed)
    keys = (*TRAIN_TASKS, *DEV_TASKS, f"bench::{BENCH}")

    def table(dim: int) -> dict:
        return {k: torch.randn(N_DESCS, dim, generator=gen) for k in keys}

    return build_conditioning(
        media,
        gte=table(1024),
        active=table(RAW_FEATURE_DIM),
        passive=table(RAW_FEATURE_DIM),
        train_ids=list(TRAIN_TASKS),
        seed=seed,
    )


@pytest.mark.parametrize("loss_mode", LOSSES)
def test_recon_core_trains_every_medium(
    tmp_path: Path, monkeypatch, loss_mode: str
) -> None:
    require(*VENDORED_STACK)
    import torch
    from muat.hf_fishfarm_backend import HFPeftSession
    from muat.lol_cache import fit_covariances
    from muat.probes import TRAINED_MEDIA
    from muat.recon_runner import run_recon_core
    from muat.recon_training import ReconConfig

    monkeypatch.setenv("WANDB_MODE", "disabled")
    tok = build_tokenizer(WORDS)
    peft_model = _peft_model(tok)
    work = tmp_path / "work"
    states = _write_oracles(work, peft_model)
    monkeypatch.chdir(work)

    fit_covs = None
    if loss_mode == "effective_update_fit_cov":
        fit_covs = fit_covariances(
            peft_model.get_base_model(),
            tok,
            ["question is yes", "answer is no", "question answer"],
            n_layers=2,
            target_modules=QKV,
            device="cpu",
            max_tokens=32,
        )
    cfg = ReconConfig(
        media=TRAINED_MEDIA,
        loss_mode=loss_mode,
        split_mode="published",
        epochs=2,
        seed=7,
        n_tasks_per_batch=2,
        hypernet_latent_size=16,
        head_in_size=32,
        base_model_dir=MODEL_DIR,
    )
    split = {
        "train": list(TRAIN_TASKS),
        "dev": list(DEV_TASKS),
        "groups": {t: f"group_{i}" for i, t in enumerate((*TRAIN_TASKS, *DEV_TASKS))},
    }
    dev_examples = {
        t: [{"prompt": "question is yes", "answer": "answer is yes"}] for t in DEV_TASKS
    }
    commits: list[int] = []
    run_dir = tmp_path / "run"
    out = run_recon_core(
        cfg,
        peft_model=peft_model,
        tokenizer=tok,
        split=split,
        conditioning=_conditioning(TRAINED_MEDIA, cfg.seed),
        load_oracle=states.__getitem__,
        dev_examples=dev_examples,
        fit_covariances=fit_covs,
        run_dir=run_dir,
        device="cpu",
        benchmark_descs={BENCH: 1},
        on_receipts=lambda: commits.append(1),
    )

    receipts = json.loads(Path(out["receipts_path"]).read_text(encoding="utf-8"))
    assert commits == [1]
    assert receipts["benchmarks_opened"] is False
    assert receipts["loss_mode"] == loss_mode
    assert receipts["media"] == list(TRAINED_MEDIA)
    assert receipts["matched_roster"]["complete"] is True
    assert len(set(out["trainable_params"].values())) == 1
    for medium in TRAINED_MEDIA:
        entry = receipts["gate"]["media"][medium]
        assert set(entry["action_error_mean"]) == {"pred", "origin", "train_mean"}
        assert entry["dev_kl_mean"] >= -1e-6
        assert (run_dir / "hypermods" / medium / "hypermod.pt").is_file()
        (lora_dir,) = out["benchmark_lora_dirs"][medium][BENCH]
        assert (Path(lora_dir) / "adapter_model.safetensors").is_file()

    fresh = build_model(tok)
    ids = torch.tensor([tok("question is yes")["input_ids"]])
    with torch.no_grad():
        base = fresh(input_ids=ids).logits
    session = HFPeftSession(fresh, tok, max_new_tokens=4, max_model_len=64)
    session.activate_lora(out["benchmark_lora_dirs"]["gte"][BENCH][0])
    with torch.no_grad(), session.generation_context():
        adapted = session.model(input_ids=ids).logits
    assert torch.isfinite(adapted).all()
    assert not torch.allclose(adapted, base, atol=1e-6)


def test_recon_core_rejects_fit_cov_without_covariances(tmp_path: Path) -> None:
    require(*VENDORED_STACK)
    from muat.recon_runner import run_recon_core
    from muat.recon_training import ReconConfig

    cfg = ReconConfig(
        media=("gte",),
        loss_mode="effective_update_fit_cov",
        split_mode="published",
        epochs=1,
        seed=0,
    )
    with pytest.raises(ValueError, match="fit-only covariances"):
        run_recon_core(
            cfg,
            peft_model=None,
            tokenizer=None,
            split={"train": [], "dev": [], "groups": {}},
            conditioning={},
            load_oracle=dict().__getitem__,
            dev_examples=None,
            fit_covariances=None,
            run_dir=tmp_path,
            device="cpu",
        )
