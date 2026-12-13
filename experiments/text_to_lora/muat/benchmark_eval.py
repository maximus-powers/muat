"""Ten-benchmark scoring through Sakana's evaluator on the HF + PEFT backend.

`run_benchmark_suite` calls the vendored `vllm_eval.eval(...)` once per
benchmark (so dataset splits, prompt templates, prefills, few-shot messages,
and graders are Sakana's), after `install_hf_eval_backend` has rebound the
generation engine. `run_released_checkpoint_eval` reproduces the released
`SakanaAI/text-to-lora` Mistral-7B row: it loads `hypermod.pt` with the
vendored `load_hypermod_checkpoint`, generates one LoRA per benchmark
description with the vendored `gen_and_save_lora`, and scores both the
generated LoRAs and the base model.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any

from .eval import BENCHMARK_ORDER, build_four_column_comparison_table
from .hf_fishfarm_backend import (
    HFPeftSession,
    install_hf_eval_backend,
    load_sakana_vllm_eval,
    primary_metric,
)
from .runtime import (
    EXPERIMENT_ROOT,
    chdir_for,
    free_cuda,
    prefer_sdpa_attention,
    prepare_work_dir,
    write_json_atomic,
)

logger = logging.getLogger(__name__)

N_DETAIL_SAMPLES = 5


def benchmark_descriptions(
    eval_ds_info: Mapping[str, Any] | None,
    *,
    per_benchmark: int,
    benchmarks: Sequence[str] = BENCHMARK_ORDER,
) -> dict[str, list[str]]:
    """Pick the first `per_benchmark` evaluation descriptions per benchmark.

    Uses the checkpoint's own `eval_ds_info` when it carries descriptions and
    falls back to `splits/lots_of_loras_490.json` (same upstream texts).
    """
    from .data import load_lots_of_loras_split

    if per_benchmark < 1:
        raise ValueError("per_benchmark must be >= 1.")
    fallback = load_lots_of_loras_split()["published_split"]["downstream_benchmarks"]
    out: dict[str, list[str]] = {}
    for bench in benchmarks:
        info = (eval_ds_info or {}).get(bench) or {}
        descs = list(info.get("descriptions") or fallback[bench]["descriptions"])
        if not descs:
            raise ValueError(f"No descriptions available for {bench!r}.")
        out[bench] = descs[:per_benchmark]
    return out


def generate_benchmark_loras(
    gen_fn: Callable[[str, str], None],
    descs_by_bench: Mapping[str, Sequence[str]],
    out_root: Path,
) -> dict[str, list[str]]:
    """Call `gen_fn(lora_dir, description)` for every benchmark description."""
    lora_dirs: dict[str, list[str]] = {}
    for bench, descs in descs_by_bench.items():
        lora_dirs[bench] = []
        for i, desc in enumerate(descs):
            lora_dir = out_root / bench / "eval_descs" / f"lora_{i}"
            gen_fn(str(lora_dir), desc)
            lora_dirs[bench].append(str(lora_dir))
    return lora_dirs


def run_benchmark_suite(
    vllm_eval: Any,
    session: HFPeftSession,
    *,
    model_dir: str,
    chat_template: str | None,
    lora_dirs_by_bench: Mapping[str, Sequence[str]] | None,
    benchmarks: Sequence[str] = BENCHMARK_ORDER,
    use_icl: bool = False,
) -> dict[str, Any]:
    """Score each benchmark; LoRA scores are averaged over descriptions."""
    install_hf_eval_backend(vllm_eval, session)
    run_eval = vllm_eval.eval
    details: dict[str, Any] = {}
    scores: dict[str, float] = {}
    for bench in benchmarks:
        lora_dirs = (
            None if lora_dirs_by_bench is None else list(lora_dirs_by_bench[bench])
        )
        results = run_eval(
            model_dir,
            lora_dirs,
            bench,
            chat_template,
            gpu_memory_utilization=0.6,
            ds_kwargs=None,
            use_icl=use_icl,
        )
        per_lora: list[dict[str, Any]] = []
        for key, task_result in results.items():
            metric, value = primary_metric(task_result)
            per_lora.append(
                {
                    "adapter": key,
                    "metric": metric,
                    "score": value,
                    "n_samples": len(task_result.sample_details),
                    "sample_details": _jsonable(
                        task_result.sample_details[:N_DETAIL_SAMPLES]
                    ),
                }
            )
        if not per_lora:
            raise RuntimeError(f"Benchmark {bench!r} returned no results.")
        scores[bench] = math.fsum(p["score"] for p in per_lora) / len(per_lora)
        details[bench] = {"mean": scores[bench], "per_adapter": per_lora}
        logger.info("%s: %.2f", bench, scores[bench])
    scores["avg"] = math.fsum(scores[b] for b in benchmarks) / len(benchmarks)
    return {
        "scores": scores,
        "details": details,
        "eval_limit": session.eval_limit,
        "backend_stats": dict(session.stats),
    }


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (str, int, bool)) or obj is None:
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else str(obj)
    return str(obj)


def run_released_checkpoint_eval(
    ckpt_path: Path,
    run_dir: Path,
    *,
    descs_per_benchmark: int = 3,
    eval_limit: int = 0,
    batch_size: int = 16,
    include_base: bool = True,
    device: str = "cuda",
) -> dict[str, Any]:
    """Generate released-T2L LoRAs per benchmark description and score them."""
    vllm_eval = load_sakana_vllm_eval()
    prefer_sdpa_attention()
    from hyper_llm_modulator.hyper_modulator import load_hypermod_checkpoint
    from hyper_llm_modulator.utils import get_layers
    from hyper_llm_modulator.utils.eval_hypermod import gen_and_save_lora

    restore = chdir_for(prepare_work_dir(run_dir / "work", EXPERIMENT_ROOT))
    try:
        (
            args,
            hypermod,
            model,
            tokenizer,
            emb_model,
            emb_tokenizer,
            fmt_fn,
            pool_fn,
        ) = load_hypermod_checkpoint(str(ckpt_path), device)
        import torch

        layer_indices = torch.tensor(
            range(len(get_layers(model))), dtype=torch.long, device=device
        )
        descs = benchmark_descriptions(
            getattr(args, "eval_ds_info", None), per_benchmark=descs_per_benchmark
        )
        gen_fn = partial(
            _gen_released_lora,
            gen_and_save_lora,
            dict(
                model_dir=args.model_dir,
                device=device,
                layer_indices=layer_indices,
                emb_model=emb_model,
                emb_tokenizer=emb_tokenizer,
                task_desc_format_fn=fmt_fn,
                pooling_fn=pool_fn,
                hypermod=hypermod,
            ),
        )
        lora_dirs = generate_benchmark_loras(gen_fn, descs, run_dir / "generated_loras")
        chat_template = tokenizer.chat_template
        del hypermod, emb_model, emb_tokenizer, gen_fn
        free_cuda()
        model.config.output_hidden_states = False
        session = HFPeftSession(
            model,
            tokenizer,
            model_dir=str(args.model_dir),
            batch_size=batch_size,
            eval_limit=eval_limit,
        )
        t2l = run_benchmark_suite(
            vllm_eval,
            session,
            model_dir=str(args.model_dir),
            chat_template=chat_template,
            lora_dirs_by_bench=lora_dirs,
        )
        write_json_atomic(run_dir / "released_t2l_scores.json", t2l)
        base = None
        if include_base:
            base = run_benchmark_suite(
                vllm_eval,
                session,
                model_dir=str(args.model_dir),
                chat_template=chat_template,
                lora_dirs_by_bench=None,
            )
            write_json_atomic(run_dir / "base_model_scores.json", base)
    finally:
        restore()
    table = build_four_column_comparison_table(upstream_repro=t2l["scores"])
    return {
        "base_model": str(args.model_dir),
        "descriptions": descs,
        "released_t2l": t2l["scores"],
        "base": None if base is None else base["scores"],
        "comparison_table": table,
        "eval_limit": int(eval_limit),
        "descs_per_benchmark": int(descs_per_benchmark),
    }


def _gen_released_lora(
    gen_and_save_lora: Callable[..., None],
    fixed: Mapping[str, Any],
    lora_dir: str,
    task_desc: str,
) -> None:
    gen_and_save_lora(lora_dir=lora_dir, task_desc=task_desc, **fixed)
