"""End-to-end Lots-of-LoRAs reconstruction over the matched conditioning roster.

`run_recon_core` trains the vendored `HyperModulator` once per medium (via
`recon_training.train_one_medium`), generates each dev task's adapter from its
first pre-clipped description, runs the dev gate, and writes the
`descriptions_only` receipts before returning. Benchmark LoRAs are only
written to disk at that point; scoring happens afterwards.

`run_train_recon` is the GPU entry point. It fills the pinned adapter cache,
the conditioning caches (`gte`, frozen-backbone active and passive features),
the fit-only covariance, and the held-out SNI rows, then calls the core. When
benchmarks are requested they open only if `muat_probes` passed its dev gate
(`recon_report.run_gated_benchmarks`); the whole matched roster, the
adapter-disabled origin included, is then scored.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .eval import verify_complete_matched_roster, verify_trainable_param_parity
from .losses import LOSS_EFFECTIVE_UPDATE_FIT_COV
from .probes import (
    MEDIUM_GTE,
    MEDIUM_MUAT_PROBES,
    MEDIUM_ORIGIN,
    MEDIUM_PASSIVE_BACKBONE,
    TRAINED_MEDIA,
)
from .recon_gate import (
    answer_only_dev_kl,
    lora_factors,
    run_dev_gate,
    train_mean_updates,
)
from .recon_report import (
    build_recon_comparison_table,
    load_official_repro_receipt,
    run_gated_benchmarks,
)
from .recon_training import (
    BACKBONE_MEDIA,
    GTE_DERIVED_MEDIA,
    ReconConfig,
    build_conditioning,
    build_trainer_args,
    generate_lora_from_embedding,
    parse_media,
    resolve_split,
    train_one_medium,
)
from .runtime import free_cuda, write_json_atomic

logger = logging.getLogger(__name__)

BENCH_KEY_PREFIX = "bench::"


def lora_scale(peft_model: Any) -> float:
    cfg = peft_model.peft_config["default"]
    scale = float(cfg.lora_alpha) / float(cfg.r)
    if getattr(cfg, "use_rslora", False):
        scale *= float(cfg.r) ** 0.5
    return scale


def _assert_slot_keys(peft_model: Any, sd: Mapping[str, Any], name: str) -> None:
    from peft import get_peft_model_state_dict

    expected = set(get_peft_model_state_dict(peft_model).keys())
    if set(sd.keys()) != expected:
        raise ValueError(f"{name}: LoRA keys do not match the PEFT slot.")


def _save_generated_lora(hypermod: Any, sd: Mapping[str, Any], lora_dir: Path) -> None:
    from hyper_llm_modulator.hyper_modulator import save_lora

    save_lora(dict(sd), hypermod.peft_config, str(lora_dir))
    hypermod.model_config.save_pretrained(str(lora_dir))


def run_recon_core(
    cfg: ReconConfig,
    *,
    peft_model: Any,
    tokenizer: Any,
    split: Mapping[str, Any],
    conditioning: Mapping[str, tuple[dict[str, Any], Any]],
    load_oracle: Callable[[str], Mapping[str, Any]],
    dev_examples: Mapping[str, Sequence[Mapping[str, str]]] | None,
    fit_covariances: Mapping[str, Any] | None,
    run_dir: Path,
    device: str,
    benchmark_descs: Mapping[str, int] | None = None,
    on_receipts: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Train every medium, run the dev gate, persist receipts first.

    `benchmark_descs` maps benchmark name to its number of descriptions; the
    conditioning dicts must then carry `bench::<name>` rows for every medium.
    """
    from hyper_llm_modulator.data import get_recon_train_data

    cfg.validate()
    if cfg.loss_mode == LOSS_EFFECTIVE_UPDATE_FIT_COV and not fit_covariances:
        raise ValueError("effective_update_fit_cov needs fit-only covariances.")
    train_ids, dev_ids = list(split["train"]), list(split["dev"])
    modules = list(cfg.target_modules)
    n_layers = int(peft_model.config.num_hidden_layers)
    layers = list(range(n_layers))
    scale = lora_scale(peft_model)
    first_embs = conditioning[cfg.media[0]][0]
    n_descs = int(first_embs[train_ids[0]].shape[0])
    args = build_trainer_args(
        cfg, train_ids, n_descs=n_descs, fit_covariances=fit_covariances
    )

    train_data = {}
    for task in train_ids:
        train_data[task] = get_recon_train_data(
            load_oracle(task), modules, layers, device
        )
    train_mean = train_mean_updates(train_data, modules, scale=scale)
    dev_oracles = {t: dict(load_oracle(t)) for t in dev_ids}
    targets = {
        t: lora_factors(sd, modules, n_layers, scale=scale, device=device)
        for t, sd in dev_oracles.items()
    }

    param_counts: dict[str, int] = {}
    pred_sds: dict[str, dict[str, Any]] = {}
    pred_factors: dict[str, dict[str, Any]] = {}
    bench_dirs: dict[str, dict[str, list[str]]] = {}
    for medium in cfg.media:
        embs, projector = conditioning[medium]
        hypermod, n_params = train_one_medium(
            medium,
            args=args,
            peft_model=peft_model,
            train_data=train_data,
            embs=embs,
            projector=projector,
            device=device,
            save_dir=run_dir / "hypermods" / medium,
        )
        param_counts[medium] = n_params
        pred_sds[medium] = {
            t: generate_lora_from_embedding(hypermod, embs[t][:1], n_layers)
            for t in dev_ids
        }
        pred_factors[medium] = {
            t: lora_factors(sd, modules, n_layers, scale=scale, device=device)
            for t, sd in pred_sds[medium].items()
        }
        if benchmark_descs:
            bench_dirs[medium] = {}
            gen_root = run_dir / "generated_loras" / medium
            for bench, n_bench in benchmark_descs.items():
                rows = embs[f"{BENCH_KEY_PREFIX}{bench}"]
                dirs = []
                for i in range(n_bench):
                    lora_dir = gen_root / bench / f"lora_{i}"
                    sd = generate_lora_from_embedding(
                        hypermod, rows[i : i + 1], n_layers
                    )
                    _save_generated_lora(hypermod, sd, lora_dir)
                    dirs.append(str(lora_dir))
                bench_dirs[medium][bench] = dirs
        del hypermod
        free_cuda()

    dev_kl = None
    if dev_examples:
        dev_kl = {}
        for t in dev_ids:
            _assert_slot_keys(peft_model, dev_oracles[t], f"oracle {t}")
            students = {m: pred_sds[m][t] for m in cfg.media}
            for m, sd in students.items():
                _assert_slot_keys(peft_model, sd, f"{m} prediction {t}")
            dev_kl[t] = answer_only_dev_kl(
                peft_model,
                tokenizer,
                dev_examples[t],
                teacher_sd=dev_oracles[t],
                student_sds=students,
            )
    gate = run_dev_gate(
        dev_ids=dev_ids,
        source_groups=split["groups"],
        pred_factors=pred_factors,
        target_factors=targets,
        train_mean=train_mean,
        dev_kl=dev_kl,
        seed=cfg.seed,
    )
    roster = {"complete": False, "media": list(cfg.media)}
    if set(cfg.media) >= {MEDIUM_GTE, MEDIUM_PASSIVE_BACKBONE, MEDIUM_MUAT_PROBES}:
        roster = verify_complete_matched_roster(gate["media"])
    receipts = {
        "regime": cfg.regime,
        "split_mode": cfg.split_mode,
        "split_role": split.get("role"),
        "loss_mode": cfg.loss_mode,
        "media": list(cfg.media),
        "seed": cfg.seed,
        "epochs": cfg.epochs,
        "n_train_tasks": len(train_ids),
        "n_dev_tasks": len(dev_ids),
        "n_descs_per_task": n_descs,
        "target_modules": modules,
        "trainable_param_parity": verify_trainable_param_parity(param_counts),
        "matched_roster": roster,
        "gate": gate,
        "gate_passed": {m: gate["media"][m]["gate"]["passed"] for m in cfg.media},
        "benchmarks_opened": False,
    }
    receipt_path = run_dir / cfg.regime / "dev_gate_receipts.json"
    digest = write_json_atomic(receipt_path, receipts)
    if on_receipts is not None:
        on_receipts()
    return {
        "receipts_path": str(receipt_path),
        "receipts_sha256": digest,
        "gate_passed": receipts["gate_passed"],
        "trainable_params": param_counts,
        "benchmark_lora_dirs": bench_dirs,
    }


def default_tap_layers(n_layers: int) -> tuple[int, ...]:
    """Hidden-state taps at half, three-quarter, and full depth."""
    return tuple(sorted({max(1, n_layers // 2), max(1, 3 * n_layers // 4), n_layers}))


def run_train_recon(
    run_dir: Path,
    cache_root: Path,
    *,
    medium: str,
    loss_mode: str,
    regime: str,
    split_mode: str,
    epochs: int,
    seed: int,
    n_descs: int = 16,
    n_dev_examples: int = 4,
    n_cov_tasks: int = 64,
    eval_benchmarks: bool = False,
    descs_per_benchmark: int = 3,
    eval_limit: int = 0,
    batch_size: int = 16,
    official_repro_receipt: Path | None = None,
    device: str = "cuda",
    on_commit: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Cache inputs, train the roster, gate on dev, then apply the opening rule."""
    from .benchmark_eval import benchmark_descriptions, run_benchmark_suite
    from .data import load_lots_of_loras_split
    from .hf_fishfarm_backend import HFPeftSession, load_sakana_vllm_eval
    from .lol_cache import (
        backbone_features,
        clip_descriptions,
        download_lots_of_loras,
        fit_covariances,
        gte_embeddings,
        load_lol_examples,
        load_task_descriptions,
        materialize_oracle_dirs,
        render_user_prompt,
    )
    from .probes import GTE_TEXT_ENCODER_REPO
    from .runtime import (
        chdir_for,
        init_disabled_wandb,
        prefer_sdpa_attention,
        prepare_work_dir,
    )

    vllm_eval = load_sakana_vllm_eval()
    prefer_sdpa_attention()
    init_disabled_wandb()
    cfg = ReconConfig(
        media=parse_media(medium),
        loss_mode=loss_mode,
        split_mode=split_mode,
        epochs=epochs,
        seed=seed,
        regime=regime,
    )
    cfg.validate()
    if eval_benchmarks and set(cfg.media) != set(TRAINED_MEDIA):
        raise ValueError(
            "--eval-benchmarks needs --medium all: the prespecified rule scores "
            "the entire matched roster once muat_probes passes its dev gate."
        )
    split_doc = load_lots_of_loras_split()
    split = resolve_split(split_doc, split_mode)
    all_ids = sorted(set(split["train"]) | set(split["dev"]))
    adapter_dirs = download_lots_of_loras(split_doc, cache_root, task_ids=all_ids)
    meta = split_doc["adapters"]
    ex_cache = cache_root / "lol_examples"
    dev_examples = None
    if n_dev_examples > 0:
        dev_examples = {
            t: load_lol_examples(
                meta[t]["dataset_id"],
                t,
                split="valid",
                n_examples=n_dev_examples,
                cache_dir=ex_cache,
            )
            for t in split["dev"]
        }
    restore = chdir_for(prepare_work_dir(run_dir / "work"))
    try:
        materialize_oracle_dirs(
            Path.cwd(), adapter_dirs, base_model_dir=cfg.base_model_dir
        )
        from hyper_llm_modulator.utils.model_loading import get_model, get_tokenizer
        from peft import PeftConfig, PeftModel, get_peft_config, load_peft_weights
        from transformers import AutoTokenizer

        tokenizer = get_tokenizer(cfg.base_model_dir)
        gte_tok = AutoTokenizer.from_pretrained(GTE_TEXT_ENCODER_REPO)
        texts: dict[str, list[str]] = load_task_descriptions(all_ids, n_descs=n_descs)
        bench_descs: dict[str, list[str]] = {}
        if eval_benchmarks:
            bench_descs = benchmark_descriptions(
                None, per_benchmark=descs_per_benchmark
            )
            texts.update({f"{BENCH_KEY_PREFIX}{b}": d for b, d in bench_descs.items()})
        clipped = clip_descriptions(texts, (gte_tok, tokenizer))
        emb_cache = cache_root / "task_embeddings"
        gte = None
        if any(m in GTE_DERIVED_MEDIA for m in cfg.media):
            gte = gte_embeddings(clipped, emb_cache, device=device)
            free_cuda()
        model = get_model(
            cfg.base_model_dir,
            train=False,
            requires_grad=False,
            use_flash_attn=False,
            model_kwargs={"attn_implementation": "sdpa"},
            device=device,
        )
        n_layers = int(model.config.num_hidden_layers)
        active = passive = flop_audit = None
        if any(m in BACKBONE_MEDIA for m in cfg.media):
            active, passive, flop_audit = backbone_features(
                model,
                tokenizer,
                clipped,
                emb_cache,
                tap_layers=default_tap_layers(n_layers),
                model_id=cfg.base_model_dir,
                device=device,
            )
        covs = None
        if loss_mode == LOSS_EFFECTIVE_UPDATE_FIT_COV:
            fit_texts = []
            for t in sorted(split["train"])[:n_cov_tasks]:
                for ex in load_lol_examples(
                    meta[t]["dataset_id"],
                    t,
                    split="train",
                    n_examples=2,
                    cache_dir=ex_cache,
                ):
                    prompt = render_user_prompt(tokenizer, ex["prompt"])
                    fit_texts.append(f"{prompt} {ex['answer']}")
            covs = fit_covariances(
                model,
                tokenizer,
                fit_texts,
                n_layers=n_layers,
                target_modules=cfg.target_modules,
                device=device,
            )
        conditioning = build_conditioning(
            cfg.media,
            gte=gte,
            active=active,
            passive=passive,
            train_ids=split["train"],
            seed=seed,
        )
        cfg_path = adapter_dirs[all_ids[0]] / "adapter_config.json"
        peft_config = get_peft_config(PeftConfig.from_json_file(str(cfg_path)))
        peft_model = PeftModel(model, peft_config).eval()
        for param in peft_model.parameters():
            param.requires_grad = False
        core = run_recon_core(
            cfg,
            peft_model=peft_model,
            tokenizer=tokenizer,
            split=split,
            conditioning=conditioning,
            load_oracle=lambda t: load_peft_weights(str(adapter_dirs[t])),
            dev_examples=dev_examples,
            fit_covariances=covs,
            run_dir=run_dir,
            device=device,
            benchmark_descs={b: len(d) for b, d in bench_descs.items()} or None,
            on_receipts=on_commit,
        )
        core["flop_audit"] = flop_audit
        core["split_role"] = split["role"]
        session = HFPeftSession(
            peft_model,
            tokenizer,
            model_dir=cfg.base_model_dir,
            batch_size=batch_size,
            eval_limit=eval_limit,
        )

        def score_medium(medium: str) -> dict[str, Any]:
            dirs = None
            if medium != MEDIUM_ORIGIN:
                dirs = core["benchmark_lora_dirs"][medium]
            return run_benchmark_suite(
                vllm_eval,
                session,
                model_dir=cfg.base_model_dir,
                chat_template=tokenizer.chat_template,
                lora_dirs_by_bench=dirs,
            )

        def persist(name: str, payload: Mapping[str, Any]) -> None:
            write_json_atomic(run_dir / "benchmarks" / f"{name}.json", payload)
            if on_commit is not None:
                on_commit()

        gated = run_gated_benchmarks(
            core["gate_passed"],
            requested=eval_benchmarks,
            score_medium=score_medium,
            persist=persist,
        )
    finally:
        restore()
    core.update(gated)
    if gated["benchmarks_opened"]:
        official, label = load_official_repro_receipt(official_repro_receipt)
        core["comparison_table"] = build_recon_comparison_table(
            official_repro=official,
            official_label=label,
            adapted=gated["benchmark_scores"],
            split_role=split["role"],
        )
        core["eval_limit"] = int(eval_limit)
    return core
