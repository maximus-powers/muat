"""Train the functional medium swap and persist the unseen-family decision."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from statistics import fmean
from typing import Any

from .data import load_lots_of_loras_split
from .lol_cache import clip_descriptions, gte_embeddings, load_task_descriptions
from .probes import (
    GTE_TEXT_ENCODER_REPO,
    GTE_TEXT_ENCODER_REVISION,
    MEDIUM_MUAT_PROBES_CONCAT,
    MISTRAL_BACKBONE_REPO,
    SFT_TRAINED_MEDIA,
)
from .recon_runner import _save_generated_lora
from .recon_training import generate_lora_from_embedding, resolve_split
from .runtime import (
    chdir_for,
    free_cuda,
    install_optional_import_stubs,
    prefer_sdpa_attention,
    prepare_work_dir,
    set_deterministic,
    setup_import_paths,
    write_json_atomic,
)
from .sft_conditioning import fit_conditioning, probe_features, shuffle
from .sft_data import encode_response, load_rows, partition
from .sft_gate import sft_gate
from .sft_report import finish_sft
from .sft_resume import (
    prepare_resume,
    restore_conditioning,
    restore_hypermod,
    run_resume_sft_core,
    verify_revisions,
)
from .sft_training import MODULES, dev_scores, train_medium


def run_sft_core(
    run_dir: Path,
    *,
    model: Any,
    split: Mapping,
    examples: Mapping,
    conditioning: Mapping,
    steps: int = 2500,
    seed: int = 42,
    regime: str = "descriptions_only",
    gate_medium: str = MEDIUM_MUAT_PROBES_CONCAT,
    stop_before_benchmarks: bool = False,
    official_repro_receipt: Path | None = None,
    score: Callable | None = None,
    on_commit: Callable | None = None,
    audit: Mapping | None = None,
) -> dict:
    if set(conditioning) != set(SFT_TRAINED_MEDIA) or gate_medium not in conditioning:
        raise ValueError("Expected the full SFT roster and a trained gate medium.")
    train, dev = split["train"], split["dev"]
    groups = [split["groups"][t] for t in dev]
    if set(groups) & {split["groups"][t] for t in train}:
        raise ValueError("Train and dev families overlap.")
    model.requires_grad_(False)
    losses, diversity, training = {}, {}, {}
    losses["origin"], _ = dev_scores(model, dev, examples)
    for medium in SFT_TRAINED_MEDIA:
        embs = conditioning[medium]
        hypermod, training[medium] = train_medium(
            model, train, examples, embs, steps=steps, seed=seed,
            path=run_dir / "hypermods" / medium / "hypermod.pt",
        )
        losses[medium], diversity[medium] = dev_scores(
            model, dev, examples, hypermod, embs
        )
        del hypermod
        free_cuda()
    counts = {m: data["trainable_params"] for m, data in training.items()}
    gate = sft_gate(losses, groups, diversity, counts, seed)
    summary = {
        "mode": "train-sft",
        "version": "0.2.0",
        "regime": regime,
        "seed": seed,
        "sft_steps": steps,
        "gate_medium": gate_medium,
        "gate_passed": gate["gate_passed"],
        "training": training,
        "trainable_params": counts,
        "target_modules": list(MODULES),
        "benchmarks_opened": False,
        "n_train_tasks": len(train),
        "n_train_families": len({split["groups"][t] for t in train}),
        "n_descs": int(conditioning["gte"][train[0]].shape[0]),
        "split_mode": "clean_family_disjoint",
        "n_dev_tasks": len(dev),
        "n_dev_families": len(set(groups)),
    }
    receipt = {
        **summary, **gate, "dev_tasks": dev, "groups": groups, "task_nll": losses,
        "audit": audit, "examples_per_task": {t: len(v) for t, v in examples.items()},
    }
    return finish_sft(
        run_dir, summary, receipt, stop_before_benchmarks=stop_before_benchmarks,
        official_repro_receipt=official_repro_receipt, score=score, on_commit=on_commit,
    )


def _benchmarks(
    model: Any, tokenizers: tuple, projectors: Mapping, constant: Any,
    run_dir: Path, cache: Path, seed: int, benchmarks: str, n_descs: int,
    checkpoint_paths: Mapping[str, Path] | None = None,
) -> dict:
    import torch
    import vllm

    from .benchmark_eval import benchmark_descriptions, parse_benchmarks
    from .hf_fishfarm_backend import load_sakana_vllm_eval, primary_metric

    if vllm.__version__ != "0.5.4":
        raise ValueError("Expected vllm==0.5.4.")
    if checkpoint_paths is None:
        checkpoint_paths = {
            m: run_dir / "hypermods" / m / "hypermod.pt" for m in SFT_TRAINED_MEDIA
        }
    selected = parse_benchmarks(benchmarks)
    # Derange the full description pool even for a single requested benchmark.
    texts = clip_descriptions(
        benchmark_descriptions(None, per_benchmark=n_descs), tokenizers
    )
    with torch.no_grad():
        gte = gte_embeddings(texts, cache, device="cuda")
    raw, _ = probe_features(model, tokenizers[1], {b: texts[b] for b in selected})
    inputs = {
        "gte": gte,
        "shuffled": shuffle(gte, list(gte), seed),
        "constant": {b: constant[:1].expand_as(gte[b]) for b in selected},
        **{
            m: {b: projectors[m](rows) for b, rows in mapping.items()}
            for m, mapping in raw.items()
        },
    }
    dirs = {}
    for medium in SFT_TRAINED_MEDIA:
        hypermod = restore_hypermod(model, seed, checkpoint_paths[medium])
        dirs[medium] = {}
        for bench in selected:
            paths = []
            for i, row in enumerate(inputs[medium][bench]):
                sd = generate_lora_from_embedding(
                    hypermod, row[None], model.config.num_hidden_layers
                )
                dest = run_dir / "generated_loras" / medium / bench / f"lora_{i}"
                _save_generated_lora(hypermod, sd, dest)
                paths.append(str(dest))
            dirs[medium][bench] = paths
        del hypermod
    model.cpu()
    free_cuda()
    engine = load_sakana_vllm_eval()
    scores = {}
    for medium in (*SFT_TRAINED_MEDIA, "origin"):
        scores[medium] = {}
        for bench in selected:
            results = engine.eval(
                MISTRAL_BACKBONE_REPO, dirs.get(medium, {}).get(bench), bench,
                tokenizers[1].chat_template, gpu_memory_utilization=0.6,
                ds_kwargs=None, use_icl=False,
            )
            scores[medium][bench] = fmean(
                primary_metric(r)[1] for r in results.values()
            )
            free_cuda()
        write_json_atomic(run_dir / "benchmarks" / f"{medium}.json", scores[medium])
    return scores


def run_train_sft(
    run_dir: Path, cache_root: Path, *, seed: int, regime: str, sft_steps: int,
    gate_medium: str, stop_before_benchmarks: bool, eval_benchmarks: bool,
    benchmarks: str, descs_per_benchmark: int, official_repro_receipt: Path | None,
    on_commit: Callable, n_descs: int = 1, source_dir: Path | None = None,
) -> dict:
    setup_import_paths()
    install_optional_import_stubs()
    set_deterministic(seed)
    prefer_sdpa_attention()
    import torch
    from hyper_llm_modulator.utils.model_loading import (
        get_model,
        get_peft_config,
        get_tokenizer,
    )
    from transformers import AutoTokenizer

    if regime not in ("descriptions_only", "support_examples"):
        raise ValueError("Invalid SFT conditioning regime.")
    if gate_medium not in SFT_TRAINED_MEDIA or min(sft_steps, n_descs) < 1:
        raise ValueError("Invalid SFT gate medium, step count or description count.")
    doc = load_lots_of_loras_split()
    split = resolve_split(doc, "clean_family_disjoint")
    train, dev = split["train"], split["dev"]
    sizes = [(len(ts), len({split["groups"][t] for t in ts})) for ts in (train, dev)]
    if sizes != [(402, 145), (28, 18)]:
        raise ValueError("Unexpected family-disjoint split.")
    if source_dir is not None:
        if gate_medium != MEDIUM_MUAT_PROBES_CONCAT or benchmarks != "openbookqa":
            raise ValueError("Resume requires the concat gate and OpenBookQA.")
        prepare_resume(run_dir, source_dir)
    restore = chdir_for(prepare_work_dir(run_dir / "work"))
    try:
        rows = load_rows(
            split, doc["adapters"], cache_root / "sft_rows", run_dir,
            read_only_cache=source_dir is not None,
        )
        if source_dir is not None:
            revisions_sha256 = verify_revisions(source_dir, run_dir)
        examples, support = partition(rows, split, support=regime == "support_examples")
        del rows
        tokenizer = get_tokenizer(MISTRAL_BACKBONE_REPO, train=True)
        gte_tok = AutoTokenizer.from_pretrained(
            GTE_TEXT_ENCODER_REPO, revision=GTE_TEXT_ENCODER_REVISION
        )
        tokenizers = (gte_tok, tokenizer)
        encoded = {
            task: [encode_response(tokenizer, r["prompt"], r["answer"]) for r in items]
            for task, items in examples.items()
        }
        texts = load_task_descriptions(train, n_descs=n_descs)
        texts.update(load_task_descriptions(dev, n_descs=1))
        for task, item in support.items():
            demo = f"Input: {item['stem']}\nOutput: {item['answer']}"
            texts[task] = [f"{d}\n\n{demo}" for d in texts[task]]
        clipped = clip_descriptions(texts, tokenizers)
        cache = (run_dir if source_dir is not None else cache_root) / "task_embeddings"
        with torch.no_grad():
            gte = gte_embeddings(
                clipped, cache, device="cuda", read_cache=cache_root / "task_embeddings"
            )
        free_cuda()
        # Cache hits must not change the PEFT weights used to initialize heads.
        set_deterministic(seed)
        config = get_peft_config(
            MISTRAL_BACKBONE_REPO, "lora", target_modules=list(MODULES),
            r=8, lora_alpha=16,
        )
        model = get_model(
            MISTRAL_BACKBONE_REPO, train=False, requires_grad=False,
            peft_config=config, use_flash_attn=False, dtype=torch.bfloat16,
            model_kwargs={"attn_implementation": "sdpa", "use_cache": False},
        )
        model.config.pad_token_id = tokenizer.pad_token_id
        raw, audit = probe_features(model, tokenizer, clipped)
        audit["dataset_revisions"] = str(run_dir / "dataset_revisions.json")
        audit["gte_revision"] = GTE_TEXT_ENCODER_REVISION
        audit["support_tasks"] = len(support)
        if source_dir is None:
            inputs, projectors = fit_conditioning(split, gte, raw, seed)
            for name, projector in projectors.items():
                dest = run_dir / "hypermods" / name
                dest.mkdir(parents=True, exist_ok=True)
                torch.save(projector.state_dict(), dest / "projector.pt")
        else:
            inputs, projectors, provenance = restore_conditioning(
                source_dir, run_dir, split, gte, raw, seed, revisions_sha256
            )

        def score(checkpoint_paths: Mapping[str, Path] | None = None) -> dict:
            return _benchmarks(
                model, tokenizers, projectors, inputs["constant"][train[0]],
                run_dir, cache, seed, benchmarks, descs_per_benchmark,
                checkpoint_paths=checkpoint_paths,
            )

        common = dict(
            model=model, split=split, examples=encoded, conditioning=inputs,
            seed=seed, regime=regime, steps=sft_steps,
            stop_before_benchmarks=stop_before_benchmarks,
            official_repro_receipt=official_repro_receipt,
            score=score if eval_benchmarks else None, on_commit=on_commit, audit=audit,
        )
        if source_dir is not None:
            return run_resume_sft_core(
                run_dir, source_dir, provenance=provenance, **common
            )
        return run_sft_core(run_dir, gate_medium=gate_medium, **common)
    finally:
        restore()
